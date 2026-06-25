import os
import numpy as np
import random

import torch.backends
import torch.backends.cudnn
seed = 27183
random.seed(seed)
np.random.seed(seed)

import torch
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.distributions import Categorical
import torch.nn.functional as F
from disassembly_env import DisassemblyEnv
from disassembly_model import DisassemblyModel
import sys
from problem_set import device
from utils import generate_preference_vector, calculate_carbonems, calculate_profit, calculate_time, generate_strategic_preference_vector


def train_with_preference(env, model, optimizer, num_episodes, start_episode=0, checkpoint_interval=1000, preference_mode='hybrid', use_strategic=True, checkpoint_dir="checkpoints"):
    '''
    -env: DisassemblyEnv()
    -model: DisassemblyModel()
        --__init__(self, input_dim=9)
        --forward(self, data, preference)
    '''
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.7, patience=100, verbose=True
    )

    writer = SummaryWriter(log_dir='./logs')
    
    rewards_history = []
    initial_temperature = 2.0
    min_temperature = 0.5
    temperature = initial_temperature

    grid_size = 7
    region_visits = {}

    device = next(model.parameters()).device
    
    # 记录训练初始状态
    for name, param in model.named_parameters():
        writer.add_histogram(f'params/{name}', param.data.cpu(), start_episode)
    
    print(f"\n开始训练(从第{start_episode}轮)...")
    print(f"使用设备: {device}")

    # 用于记录损失
    avg_value_loss = 0
    avg_policy_loss = 0
    avg_entropy = 0
    avg_balance_loss = 0
    avg_total_loss = 0
    
    for episode in range(start_episode, num_episodes):
        if use_strategic:
            pref = generate_strategic_preference_vector(region_visits)
        else:
            pref = generate_preference_vector(mode=preference_mode)

        if not isinstance(pref, torch.Tensor):
            pref = torch.tensor(pref, dtype=torch.float32, device=device)
        pref = pref.to(device)
                
        state = env.reset(pref)  #graph.data
        state.x = state.x.to(device)
        state.edge_index = state.edge_index.to(device)
        state.mask = state.mask.to(device)

        episode_reward = 0
        trajectory = []
        random_factor = random.uniform(0.8, 1.2)
        temperature = max(min_temperature,
                          initial_temperature * (1 - episode / (4 * num_episodes)) * random_factor)
        
        epsilon = max(0.1, 0.9*(1-episode/(2 * num_episodes)))

        if episode % 100 == 0:
            epsilon = min(0.95, epsilon + 0.4)
            temperature = min(3.0, temperature * 2)

        
        while True:
            state.x = state.x.to(torch.float32)  #data.x
            with torch.no_grad():   #在推理和评估时，禁用梯度计算
                logits, value = model(state, pref)

                scaled_logits = logits / temperature

                valid_mask = state.mask.clone()
                scaled_logits = scaled_logits.masked_fill(~valid_mask, float('-inf'))
                probs = F.softmax(scaled_logits, dim=-1)

                min_prob = 0.01

                boost_mask = valid_mask & (probs > 0) & (probs < min_prob)

                probs = torch.where(
                    boost_mask,
                    torch.ones_like(probs) * min_prob,
                    probs
                )

                valid_probs_sum = probs[0, valid_mask].sum()
                if valid_probs_sum > 0:
                    probs[0, valid_mask] = probs[0, valid_mask] / valid_probs_sum


                if random.random() < epsilon:
                    valid_indices = torch.where(state.mask)[0]
                    if len(valid_indices) > 0:
                        random_idx = random.randint(0, len(valid_indices) - 1)
                        action = valid_indices[random_idx]
                        action = action.clone().detach().to(device)
                        dist = Categorical(probs)
                        log_prob = dist.log_prob(action)
                else:
                    dist = Categorical(probs)
                    action = dist.sample()
                    log_prob = dist.log_prob(action)
            
            next_state, reward, done = env.step(action.item(), pref)            
            trajectory.append((state, action, reward, value.item(), log_prob.item()))
            
            # 确保 reward 是标量
            if isinstance(reward, torch.Tensor):
                reward = reward.item()
                
            state = next_state
            episode_reward += reward
            
            if done:
                action_sequence = [action.item() for _, action, _, _, _ in trajectory]
                #计算这个解对应的区域
                solution = torch.tensor([
                    env.normalizer.normalize(1.0/(calculate_time(action_sequence) + 1e-6), 'time'),
                    env.normalizer.normalize(calculate_profit(action_sequence), 'profit'),
                    env.normalizer.normalize(calculate_carbonems(action_sequence), 'carbon')       
                ], device=device)
                #确定区域ID
                region_id = tuple([
                    min(grid_size-1, int(v.item() * grid_size))
                    for v in solution
                ])

                region_visits[region_id] = region_visits.get(region_id, 0) + 1
                break
        
        # 更新网络，并获取各种损失值
        losses = update_policy(model, optimizer, trajectory, pref)
        
        # 累计损失值
        avg_policy_loss += losses['policy_loss']
        avg_value_loss += losses['value_loss']
        avg_entropy += losses['entropy']
        avg_balance_loss += losses['balance_loss']
        avg_total_loss += losses['total_loss']

        scheduler.step(episode_reward)
        
        rewards_history.append(episode_reward)

        # 每20轮记录一次平均损失
        if (episode + 1) % 20 == 0:
            # 计算平均损失
            avg_policy_loss /= 20
            avg_value_loss /= 20
            avg_entropy /= 20
            avg_balance_loss /= 20
            avg_total_loss /= 20
            
            # 记录各种损失到TensorBoard
            writer.add_scalar('Loss/Policy', avg_policy_loss, episode)
            writer.add_scalar('Loss/Value', avg_value_loss, episode)
            writer.add_scalar('Loss/Entropy', avg_entropy, episode)
            writer.add_scalar('Loss/Balance', avg_balance_loss, episode)
            writer.add_scalar('Loss/Total', avg_total_loss, episode)
            writer.add_scalar('Performance/Reward', np.mean(rewards_history[-20:]), episode)
            writer.add_scalar('Performance/Temperature', temperature, episode)

            #可视化区域访问热图/100轮
            if (episode + 1) % 100 == 0 and use_strategic:
                region_data = np.zeros((grid_size, grid_size, grid_size))
                for(i, j, k), count in region_visits.items():
                    region_data[i, j, k] = count
                
                total_regions = grid_size ** 3
                visited_regions = len(region_visits)
                coverage = visited_regions / total_regions
                writer.add_scalar('Coverage/RegionPercentage', coverage * 100, episode)
                writer.add_scalar('Coverage/VisitedRegions', visited_regions, episode)
            
            # 重置平均损失
            avg_policy_loss = 0
            avg_value_loss = 0
            avg_entropy = 0
            avg_balance_loss = 0
            avg_total_loss = 0

        # 每100轮记录一次参数和梯度直方图
        if episode % 100 == 0:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    writer.add_histogram(f'grads/{name}', param.grad.cpu(), episode)
                writer.add_histogram(f'params/{name}', param.data.cpu(), episode)
                
                # 记录梯度的范数
                if param.grad is not None:
                    writer.add_scalar(f'grad_norm/{name}', param.grad.norm().item(), episode)

        #定期保存检查点
        if (episode + 1) % checkpoint_interval == 0:
            save_checkpoint(model, optimizer, episode, checkpoint_dir)
        
        print(f"\rEpisode {episode+1}/{num_episodes}, Reward: {episode_reward:.2f}, Temp: {temperature:.2f}", end="")
        sys.stdout.flush()
        
        # 每100轮打印详细信息
        if (episode + 1) % 100 == 0:
            print(f"\nEp {episode+1}: Reward: {np.mean(rewards_history[-100:]):.2f} (avg of last 100)")

    writer.close()

    return rewards_history



def update_policy(model, optimizer, trajectory, preference):
    #解包，结果类型均为tuple
    states, actions, rewards, values, old_log_probs = zip(*trajectory)
    
    # 计算优势时添加目标平衡系数
    advantages = []
    returns = []
    gae = 0
    gamma = 0.99
    lambda_ = 0.95
    
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lambda_ * gae
        returns.insert(0, gae + values[t])
        advantages.insert(0, gae)
    
    advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
    returns = torch.tensor(returns, dtype=torch.float32, device=device)
    old_log_probs = torch.tensor(old_log_probs, device=device)
    
    # 目标平衡的正则化
    def balance_loss(preference):
        # 确保偏好权重与目标方向一致
        min_weight = torch.min(preference)
        sum_weights = torch.sum(preference)
        return torch.relu(0.1 - min_weight) + torch.abs(1 - sum_weights)
    
    # PPO更新
    clip_epsilon = 0.15
    ppo_epochs = 6
    
    # 记录各种损失值
    avg_policy_loss = 0
    avg_value_loss = 0
    avg_entropy = 0
    avg_balance_loss = 0
    avg_total_loss = 0
    
    for _ in range(ppo_epochs):
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_balance_penalty = 0
        total_loss = 0
        batch_size = 0
        
        for state, action, advantage, return_, old_log_prob in zip(
            states, actions, advantages, returns, old_log_probs
        ):
            logits, value = model(state, preference)
            probs = F.softmax(logits, dim=-1)
            dist = Categorical(probs)
            
            # 策略损失
            log_prob = dist.log_prob(action)
            ratio = torch.exp(log_prob - old_log_prob)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1-clip_epsilon, 1+clip_epsilon) * advantage
            policy_loss = -torch.min(surr1, surr2)
            
            # 价值损失
            value_loss = 0.5 * F.huber_loss(value, torch.tensor([return_], dtype=torch.float32, device=device))
            
            # 熵奖励
            entropy_bonus = 0.3 * dist.entropy()

            #添加动作多样性奖励
            action_diversity_bonus = -0.03 * torch.max(probs)
            
            # 目标平衡约束
            balance_penalty = 0.1 * balance_loss(preference)
            
            loss = policy_loss + 0.5 * value_loss - entropy_bonus + balance_penalty - action_diversity_bonus
            
            # 累计各种损失
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_entropy += dist.entropy().item()
            total_balance_penalty += balance_penalty.item()
            total_loss += loss
            batch_size += 1

        # 计算平均损失
        if batch_size > 0:
            avg_policy_loss += total_policy_loss / batch_size
            avg_value_loss += total_value_loss / batch_size
            avg_entropy += total_entropy / batch_size
            avg_balance_loss += total_balance_penalty / batch_size
            avg_total_loss += total_loss.item() / batch_size

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()

    # 返回平均损失供可视化
    return {
        'policy_loss': avg_policy_loss / ppo_epochs,
        'value_loss': avg_value_loss / ppo_epochs,
        'entropy': avg_entropy / ppo_epochs,
        'balance_loss': avg_balance_loss / ppo_epochs,
        'total_loss': avg_total_loss / ppo_epochs
    }

def save_checkpoint(model, optimizer, episode, checkpoint_dir="checkpoints"):

    #创建检查点目录
    os.makedirs(checkpoint_dir, exist_ok=True)

    #使用轮次号来命名检查点文件
    path = os.path.join(checkpoint_dir, f"checkpoint_{episode}.pth")

    torch.save({
        'episode': episode,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    print(f"\nCheckpoint saved at episode {episode}: {path}")

def load_checkpoint(model, optimizer, path="checkpoint.pth"):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    #确保优化器状态也在正确的设备上
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device) 
    start_episode = checkpoint['episode'] + 1
    print(f"Resuming training from episode {start_episode}")
    return start_episode

def main():
    print(f"使用设备: {device}")
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"Memory Usage:")
        print(f"Allocated: {torch.cuda.memory_allocated(0) / 1024**2:.2f}MB")
        print(f"Cached: {torch.cuda.memory_reserved(0) / 1024**2:.2f}MB")
    env = DisassemblyEnv()
    model = DisassemblyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    #新增检查点加载
    start_episode=0
    try:
        start_episode = load_checkpoint(model, optimizer)
        print(f"成功加载检查点，从第{start_episode}轮继续训练")
    except FileNotFoundError:
        print("未找到检查点，从头开始训练")
    
    total_episodes = 2000
    checkpoint_interval = 100

    use_strategic = True
    preference_mode = 'hybrid'

    try:
        rewards = train_with_preference(
            env = env,
            model = model,
            optimizer = optimizer,
            num_episodes = total_episodes,
            start_episode = start_episode,
            checkpoint_interval = checkpoint_interval,
            preference_mode=preference_mode,
            use_strategic=use_strategic
        )

        #最终保存模型
        torch.save(model.state_dict(), 'final_model.pth')
        print("\nFinal model saved to final_model.pth")
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving progress...")
        save_checkpoint(model, optimizer, start_episode + len(rewards))
        sys.exit()
    
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache() 

if __name__ == "__main__":
    main()