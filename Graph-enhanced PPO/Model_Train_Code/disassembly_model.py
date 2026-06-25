import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from problem_set import device

class AddConstant(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
    
    def forward(self, x):
        return x + self.value


class DisassemblyModel(nn.Module):
    def __init__(self, input_dim = 9):
        super().__init__()

        self.encoder = EnhancedEncoder(input_dim)
        self.hypernet = DynamicHyperNet()
        self.decoder = AdaptiveDecoder()
        #确保所有子模块参数被注册
        self.__init__weights()
        self.to(device)

    def __init__weights(self):
        for module in [self.encoder, self.hypernet]:
            if hasattr(module, 'parameters'):
                for param in module.parameters():
                    if param.dim() > 1:
                        nn.init.xavier_uniform_(param)
         
    def forward(self, data, preference):
        # 确保偏好向量是张量
        if not isinstance(preference, torch.Tensor):
            preference = torch.tensor(preference, dtype=torch.float32)
        preference = preference.to(device)
        
        
        # 编码
        node_emb, graph_emb = self.encoder(data)


        # 超网络，生成解码器参数
        params = self.hypernet(preference)

        # 解码
        logits, value = self.decoder(
            node_emb, graph_emb,
            data.mask, params
        )
        
        return logits, value
    

class EnhancedEncoder(nn.Module):

    def __init__(self, input_dim, embedding_dim=128, gat_heads=4, gat_layers=3, dropout_rate=0.1):

        super().__init__()
        
        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, embedding_dim*2),
            nn.LayerNorm(embedding_dim*2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim*2, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )

        self.gat_layers = nn.ModuleList([
            GATConv(embedding_dim,
                    embedding_dim//gat_heads,
                    heads=gat_heads,
                    dropout=0.1,
                    add_self_loops=False)
            for _ in range(gat_layers)
        ])

        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embedding_dim, embedding_dim),
                nn.LayerNorm(embedding_dim)
            )
            for _ in range(gat_layers)
        ])
        
        self.graph_pool = GATConv(embedding_dim, embedding_dim, heads=1, concat=False)

        self.graph_proj = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU()
        )

        self.to(device) 
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = x.to(device)
        edge_index = edge_index.to(device)  
        
        x = self.feature_proj(x)  

        if edge_index.shape[1] == 0:
            graph_emb = x.mean(dim=0)
            graph_emb = self.graph_proj(graph_emb)
            return x, graph_emb
        
        for gat, adapter in zip(self.gat_layers, self.adapters):
            x_residual = x
            x = F.gelu(gat(x, edge_index))
            if x.shape != x_residual.shape:
                x_residual = nn.Linear(x_residual.shape[-1], x.shape[-1])(x_residual)
            x = adapter(x) + x_residual

        if x.shape[0] > 0:
            graph_emb = self.graph_pool(x, edge_index)
            graph_emb = graph_emb.mean(dim=0)
            graph_emb = self.graph_proj(graph_emb)
        else:
            graph_emb = torch.zeros(x.shape[-1], device=x.device)

        return x, graph_emb
    

class DynamicHyperNet(nn.Module):
    def __init__(self, embedding_dim=128, n_heads=4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_heads = n_heads

        #偏好编码器
        self.pref_encoder = nn.Sequential(
            nn.Linear(3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 1024),
            nn.GELU(),
            nn.Linear(1024, 2048)
        )

        #参数生成主干
        self.param_generator = nn.Sequential(
            nn.Linear(2048, 4096),
            nn.GELU(),
            nn.Linear(4096, self._calculate_total_params())
        )
        
        #温度系数生成
        self.temp_net = nn.Sequential(
            nn.Linear(2048, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Softplus(),
            AddConstant(0.1)
        )

    def _calculate_total_params(self):
        '''
        计算需要生成的所有参数维度
        '''
        # 注意力参数（Q/K/V/Out）
        attn_params = 4 * (self.embedding_dim * self.embedding_dim)

        # 去掉LSTM参数

        #策略头参数
        policy_params = self.embedding_dim * 16  #需要改成对应的维度，案例规模+1

        #价值头参数
        value_params = self.embedding_dim * 1

        return attn_params + policy_params + value_params

        
    def forward(self, preference):
        device = preference.device
        
        if preference.dim() == 1:
            preference = preference.unsqueeze(0)

        B = preference.size(0) 
        

        #编码偏好
        h = self.pref_encoder(preference)  #(B, 512)  ->  (1, 512)


        #生成所有参数
        all_params = self.param_generator(h)  #(B, total_params)  
        

        #分块解析参数
        ptr = 0
        params_dict = {}

        #1. 注意力参数
        attn_size = 4 * self.embedding_dim**2
        attn_params = all_params[:, ptr:ptr+attn_size]
        ptr += attn_size

        #分解为Q/K/V/Out矩阵，无偏置
        q_weight = attn_params[:, :self.embedding_dim**2].view(B, self.embedding_dim, self.embedding_dim)
        k_weight = attn_params[:, self.embedding_dim**2:2*self.embedding_dim**2].view(B, self.embedding_dim, self.embedding_dim)
        v_weight = attn_params[:, 2*self.embedding_dim**2:3*self.embedding_dim**2].view(B, self.embedding_dim, self.embedding_dim)
        out_weight = attn_params[:, 3*self.embedding_dim**2:].view(B, self.embedding_dim, self.embedding_dim)

        params_dict.update({
            'q_weight': q_weight,
            'k_weight' : k_weight,
            'v_weight' : v_weight,
            'out_weight' : out_weight
        })

        # 去掉LSTM参数的处理

        #3. 策略头参数
        policy_weight = all_params[:, ptr:ptr+self.embedding_dim*16].view(B, self.embedding_dim, 16)  #需要改成对应的维度，案例规模+1
        ptr += self.embedding_dim*16  #需要改成对应的维度，案例规模+1
        params_dict['policy_weight'] = policy_weight

        #4. 价值头参数
        value_weight = all_params[:, ptr:ptr+self.embedding_dim].view(B, self.embedding_dim, 1)
        params_dict['value_weight'] = value_weight


        for key in params_dict:
            params_dict[key] = params_dict[key].to(device)

        return params_dict



class AdaptiveDecoder(nn.Module):
    def __init__(self, embedding_dim=128, n_heads=4):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.head_dim = embedding_dim // n_heads


    def forward(self, node_emb, graph_emb, mask, hyper_params):
        '''
        node_emb: (B, N, D)节点嵌入
        hyper_params: 包含所有动态参数的字典
        '''
        device = node_emb.device

        if node_emb.dim() == 2:
            node_emb = node_emb.unsqueeze(0)  #[1,23,128]
        
        if graph_emb.dim() == 1:
            graph_emb = graph_emb.unsqueeze(0)  #[1,128]
        
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)  #[1,23]
        
        B, N, D = node_emb.shape  #[1,23,128]

        graph_emb = graph_emb.unsqueeze(1)  #[B, 1, D]

        #确保所有hyper_params都在正确的设备上
        for key in hyper_params:
            if isinstance(hyper_params[key], torch.Tensor):
                hyper_params[key] = hyper_params[key].to(device)    

        #1. 动态多头注意力
        #生成Q/K/V
        q = torch.einsum('bnd,bdd->bnd', graph_emb, hyper_params['q_weight'])
        q = q.view(B, 1, self.n_heads, self.head_dim)
        k = torch.einsum('bnd,bdd->bnd', node_emb, hyper_params['k_weight'])
        k = k.view(B, N, self.n_heads, self.head_dim)
        v = torch.einsum('bnd,bdd->bnd', node_emb, hyper_params['v_weight'])
        v = v.view(B, N, self.n_heads, self.head_dim)

        #注意力计算
        attn = torch.einsum('bnhd, bmhd->bnmh', q, k) / (self.head_dim**0.5)  #[1,1,23,4]
        #掩码处理
        if mask is not None:  #[1, 23]
            #确保掩码形状正确  [1, 1, 23, 1]
            attention_mask = mask.unsqueeze(1).unsqueeze(-1)
            attn = attn.masked_fill(~attention_mask, -1e9)  #[1,1,23,1]
        
        attn = F.softmax(attn, dim=2)
        context = torch.einsum('bnmh, bmhd->bnhd', attn, v)  #[1,1,4,32]
        context = context.reshape(B,1,D) #[1,1,128]

        #输出投影
        #将多个注意力头的结果整合并转换回模型的隐藏层维度
        out = torch.einsum('bnd,bdd->bnd', context, hyper_params['out_weight'])  #[1,1,128]

        # 去掉LSTM操作，直接用注意力的输出
        h = out.squeeze(1)  # [B, D]

        #3. 策略生成
        policy_logits = torch.einsum('bd, bdk->bk', h, hyper_params['policy_weight'])
        policy_logits = policy_logits.masked_fill(~mask.squeeze(1), -1e9)

        #4. 价值估计
        value = torch.einsum('bd,bd->b', h, hyper_params['value_weight'].squeeze(-1))

        return policy_logits, value