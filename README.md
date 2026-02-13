# JunQi PPO Training System

基于PPO（Proximal Policy Optimization）的明棋强化学习训练系统，适配8GB显存（RTX 5060）。

## 项目简介

本项目实现了完整的明棋PPO训练流程，包括：
- 轻量级ResNet神经网络（4层，128滤波器，约250K参数）
- MCTS蒙特卡洛树搜索
- 自对弈数据生成
- 梯度累积和混合精度训练
- 自动评估和模型保存
- **Arena对战系统** - 比较两个checkpoint的强度

## 项目结构

```
Bright_JunQi/
├── env/                    # 环境相关模块
│   ├── __init__.py
│   ├── junqi_wrapper.py    # 明棋环境包装器
│   └── state_encoder.py    # 状态编码器
├── models/                 # 神经网络模型
│   ├── __init__.py
│   └── junqi_resnet.py     # ResNet模型
├── mcts/                   # MCTS模块
│   ├── __init__.py
│   ├── mcts_node.py        # MCTS节点
│   └── mcts_engine.py      # MCTS引擎
├── training/               # 训练相关模块
│   ├── __init__.py
│   ├── replay_buffer.py    # 经验回放缓冲区
│   ├── self_play.py        # 自对弈系统
│   ├── trainer.py          # 训练器
│   ├── evaluator.py        # 评估器
│   └── arena.py            # Arena对战系统
├── utils/                  # 工具模块
│   ├── __init__.py
│   ├── config.py           # 配置文件
│   └── logger.py           # 日志工具
├── checkpoints/            # 模型检查点目录
├── logs/                   # 日志目录
├── arena_results/          # Arena对战结果目录
├── train.py                # 主训练脚本
├── eval.py                 # 评估脚本
├── arena.py                # Arena对战脚本
├── test_arena.py           # Arena测试脚本
├── quick_run.py            # 快速验证脚本
├── ARENA_GUIDE.md          # Arena使用指南
└── requirements.txt        # 依赖包
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 快速验证测试

首次运行前，建议先运行快速验证测试，确保所有组件正常工作：

```bash
python quick_run.py
```

该脚本会执行以下测试：
- 模型创建和前向传播
- 状态编码
- 环境交互
- MCTS搜索
- 自对弈游戏
- 训练步骤
- 模型评估
- 模型保存/加载

### 2. 开始训练

验证通过后，运行主训练脚本：

```bash
python train.py
```

训练过程会：
1. 进行自对弈游戏，生成训练数据
2. 使用经验回放缓冲区训练模型
3. 定期评估模型性能
4. 自动保存最佳模型和检查点

### 3. 评估模型

训练完成后，可以使用评估脚本测试模型：

```bash
python eval.py --checkpoint checkpoints/best_model.pth --num_games 100
```

### 4. Arena对战 - 比较两个Checkpoint

使用Arena功能比较两个checkpoint的实力：

```bash
# 基本用法：比较两个checkpoint
python arena.py --model1 checkpoints/best_model.pth --model2 checkpoints/latest_model.pth

# 运行更多对局以获得更好的统计显著性
python arena.py --model1 checkpoints/best_model.pth --model2 checkpoints/latest_model.pth --games 50

# 在CPU上运行
python arena.py --model1 model1.pth --model2 model2.pth --device cpu
```

详细的Arena使用说明请参考 [ARENA_GUIDE.md](ARENA_GUIDE.md)。

#### Arena功能特性

- **自动加载模型**：从checkpoint文件自动加载两个模型
- **公平对战**：两个模型轮流执红先行，确保公平性
- **详细统计**：记录胜、负、平局以及平均回合数
- **结果保存**：将对战结果保存为JSON文件便于分析
- **灵活配置**：支持自定义游戏数量、设备等参数

#### 测试Arena功能

```bash
# 运行Arena测试脚本
python test_arena.py
```

## 配置说明

配置文件位于 `utils/config.py`，主要参数：

### 模型配置
- `NUM_CHANNELS`: 状态通道数（19）
- `NUM_FILTERS`: ResNet滤波器数（128）
- `NUM_RES_BLOCKS`: 残差块数量（4）
- `NUM_ACTIONS`: 动作空间大小（3600）

### 训练配置
- `BATCH_SIZE`: 批次大小（32）
- `LEARNING_RATE`: 学习率（0.01）
- `MOMENTUM`: SGD动量（0.9）
- `WEIGHT_DECAY`: 权重衰减（1e-4）
- `NUM_EPOCHS`: 训练轮数（500）
- `NUM_SIMULATIONS`: MCTS模拟次数（25）

### 系统配置
- `DEVICE`: 运行设备（cuda/cpu）
- `NUM_WORKERS`: 工作进程数（1，单进程版本）
- `USE_MIXED_PRECISION`: 是否使用混合精度（True）
- `MAX_REPLAY_SIZE`: 经验回放缓冲区大小（100000）

## 训练流程

每个训练迭代包含三个阶段：

### Phase 1: 自对弈（Self-Play）
- 使用当前模型进行自对弈游戏
- 使用MCTS生成动作概率
- 记录状态、动作概率和游戏结果

### Phase 2: 训练（Training）
- 从经验回放缓冲区采样
- 使用PPO算法更新模型
- 支持梯度累积和混合精度

### Phase 3: 评估（Evaluation）
- 定期评估模型vs随机策略
- 保存最佳模型
- 记录胜率、平均回合数等指标

## 性能优化

针对8GB显存（RTX 5060）的优化措施：

1. **轻量级模型架构**
   - 4层ResNet，128滤波器
   - 模型大小约5MB
   - 参数量约250K

2. **混合精度训练**
   - 使用FP16加速计算
   - 减少显存占用约50%

3. **梯度累积**
   - 有效批次大小 = BATCH_SIZE × ACCUMULATION_STEPS
   - 在不增加显存的情况下增大批次

4. **经验回放**
   - 限制缓冲区大小
   - 重用历史数据提高样本效率

5. **减少MCTS模拟**
   - 从800次降至25次
   - 平衡质量和速度

## 预期训练时间

- 单次迭代（自对弈+训练）：约2-5分钟
- 完整训练（500轮）：约16-42小时
- 可根据需求调整 `NUM_GAMES_PER_ITER` 和 `NUM_EPOCHS`

## 监控训练

### 查看GPU使用情况
```bash
nvidia-smi
```

### 查看训练日志
```bash
tail -f logs/junqi_training_*.log
```

### 监控模型性能
- 检查点保存在 `checkpoints/` 目录
- 最佳模型保存在 `checkpoints/best_model.pth`
- 评估结果保存在 `evaluation_results.txt`

## 故障排查

### 显存不足错误
- 减小 `BATCH_SIZE`（如改为16）
- 减少 `NUM_SIMULATIONS`（如改为15）

### 导入错误
- 确保 `JunqiEnv.cp310-win_amd64.pyd` 在项目根目录
- 检查Python版本是否匹配（Python 3.10）

### 训练缓慢
- 减少 `NUM_GAMES_PER_ITER`
- 减少 `NUM_SIMULATIONS`
- 确保使用GPU加速

## 技术栈

- **深度学习框架**: PyTorch 2.0+
- **强化学习**: PPO算法
- **搜索算法**: MCTS (Monte Carlo Tree Search)
- **神经网络**: ResNet
- **硬件优化**: 混合精度训练 (FP16)

## 文档

- `SRS.md`: 需求规格说明书
- `API_使用文档.md`: API使用文档
- `代码架构文档.md`: 代码架构说明
- `ARENA_GUIDE.md`: Arena功能使用指南

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，请提交Issue。