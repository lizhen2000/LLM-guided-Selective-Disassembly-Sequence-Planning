# Human-in-the-Loop Dynamic Disassembly Replanning under Uncertainty with Language-Based Preference Alignment
## Graph-enhanced PPO
运行该训练代码的文件组织结构如下：
```python
|--disassembly_env.py   #DRL环境文件
|--disassembly_model.py  #DRL模型文件
|--disassembly_train.py  #DRL训练代码
|--cxxl**.txt   #拓扑结构关系，需要从Benchmark_Cases中获取对应的案例文件
|--pareto_frontier.json  #Pareto解集
|--problem_set.py   #参数，需要从Benchmark_Cases中获取对应的案例文件
|--utils.py   #需要从Benchmark_Cases中获取对应的案例文件
```

## Wake-word_Semantic-parsing
包含论文中Section 5.1的唤醒词测试和语义解析测试数据集。