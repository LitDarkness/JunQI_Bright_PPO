# 多进程训练使用指南

## 📋 概述

本文档说明如何使用新的多进程训练功能，包括命令行参数、checkpoint恢复和数据持久化。

---

## 🚀 快速开始

### 基本训练命令

```bash
# 使用默认配置训练
python train.py

# 指定worker数量
python train.py --num-workers 4

# 指定设备
python train.py --device cuda
```

### 恢复训练

```bash
# 从最新checkpoint恢复
python train.py --resume

# 从指定checkpoint恢复
python train.py --checkpoint checkpoints/checkpoint_iter_10.pth
```

### 完整示例

```bash
python train.py \
  --num-workers 4 \
  --batch-size 64 \
  --num-simulations 100 \
  --iterations 100 \
  --device cuda \
  --resume
```

---

## 📝 命令行参数

### 训练配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|---------|------|
| `--iterations` | int | config.NUM_EPOCHS | 训练迭代次数 |
| `--batch-size` | int | config.BATCH_SIZE | 批次大小 |
| `--learning-rate` | float | config.LEARNING_RATE | 学习率 |

### MCTS配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|---------|------|
| `--num-simulations` | int | config.NUM_SIMULATIONS | MCTS模拟次数 |

### Self-Play配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|---------|------|
| `--num-workers` | int | config.NUM_WORKERS | Worker进程数 |
| `--num-games` | int | config.NUM_GAMES_PER_ITER | 每迭代游戏数 |

### Checkpoint配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|---------|------|
| `--resume` | flag | False | 从最新checkpoint恢复 |
| `--checkpoint` | str | None | 从指定checkpoint恢复 |

### 其他配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|---------|------|
| `--device` | str | auto | 设备选择 (cuda/cpu) |
| `--log-interval` | int | config.LOG_INTERVAL | 日志间隔 |
| `--save-interval` | int | config.SAVE_INTERVAL | 保存间隔 |

---

## 💾 Checkpoint管理

### Checkpoint结构

每个checkpoint包含：
- `model_state_dict`: 模型权重
- `optimizer_state_dict`: 优化器状态
- `scheduler_state_dict`: 学习率调度器状态
- `iteration`: 当前迭代次数
- `best_win_rate`: 最佳胜率
- `config`: 配置信息

### Checkpoint位置

```
checkpoints/
├── best_model.pth           # 最佳模型
├── latest_model.pth         # 最新模型
├── final_model.pth          # 最终模型
└── checkpoint_iter_*.pth    # 定期保存的checkpoint
```

### 恢复训练

```bash
# 场景1：训练中断后恢复
python train.py --resume

# 场景2：从特定迭代恢复
python train.py --checkpoint checkpoints/checkpoint_iter_50.pth

# 场景3：继续训练最佳模型
python train.py --checkpoint checkpoints/best_model.pth --iterations 200
```

---

## 📊 数据持久化

### 训练数据格式

每次迭代保存为NPZ文件：
```
data/training_data_iter_*.npz
```

文件包含：
- `states`: 状态数组 [N, 19, 12, 5]
- `policies`: 策略数组 [N, 3600]
- `values`: 价值数组 [N]
- `players`: 玩家数组 [N]
- `num_games`: 游戏数量
- `total_turns`: 总回合数
- `wins`: 胜利数
- `losses`: 失败数
- `draws`: 平局数

### 加载训练数据

```python
import numpy as np

# 加载迭代1的数据
data = np.load('data/training_data_iter_1.npz')

states = data['states']
policies = data['policies']
values = data['values']

print(f"加载了 {len(states)} 个样本")
```

### 数据管理

```bash
# 查看数据目录
ls -lh data/

# 清理旧数据
rm data/training_data_iter_*.npz

# 压缩备份数据
tar -czf training_data_backup.tar.gz data/
```

---

## 🧪 测试功能

### 测试多进程

```bash
python test_multiprocessing.py
```

该脚本会：
1. 测试1、2、4个worker的性能
2. 比较单进程和多进程的速度
3. 验证数据一致性

### 测试checkpoint恢复

```bash
# 先运行短训练
python train.py --iterations 5

# 然后恢复
python train.py --resume --iterations 10
```

---

## ⚡ 性能优化

### Worker数量选择

| CPU核心数 | 推荐Worker数 | 原因 |
|-----------|--------------|------|
| 4 | 4 | 完全利用 |
| 8 | 6-8 | 预留系统资源 |
| 16 | 12-14 | 避免过度争抢 |

### 预期加速比（实测数据）

```
1个worker:  1.00x (基准，92.68秒/8游戏)
2个worker:  1.38x (67.24秒/8游戏)
4个worker:  1.44x (64.24秒/8游戏)
```

**注意**：
- 加速比因游戏长度和硬件配置而异
- 单进程 vs 多进程测试：1.60x加速（10游戏：93.29s → 58.42s）
- 由于Python GIL、I/O和模型加载开销，加速比不是线性的
- 推荐使用4个worker获得最佳性价比

### 监控资源使用

```bash
# Windows
tasklist | findstr python
wmic process where "name='python.exe'" get ProcessId,WorkingSetSize

# Linux/Mac
top -p $(pgrep -d',' python)
```

---

## 🔧 故障排查

### 问题1：多进程不起作用

**症状**：CPU利用率仍然很低

**原因**：`--num-workers` 参数未生效

**解决**：
```bash
# 确保指定了worker数量
python train.py --num-workers 4

# 检查config中的默认值
# utils/config.py -> NUM_WORKERS
```

### 问题2：Checkpoint加载失败

**症状**：`Checkpoint not found` 错误

**原因**：路径错误或文件不存在

**解决**：
```bash
# 检查checkpoint是否存在
ls -lh checkpoints/

# 使用绝对路径
python train.py --checkpoint /path/to/checkpoint.pth
```

### 问题3：内存不足

**症状**：`RuntimeError: CUDA out of memory`

**原因**：批大小或worker数量过大

**解决**：
```bash
# 减小批大小
python train.py --batch-size 32

# 减少worker数量
python train.py --num-workers 2
```

---

## 📈 训练监控

### 日志位置

```
logs/junqi_training_YYYYMMDD_HHMMSS.log
```

### 关键指标

- **Phase 1 (Self-Play)**:
  - 游戏数量
  - 总回合数
  - 胜/负/平局统计
  
- **Phase 2 (Training)**:
  - Epoch Loss
  - Value Loss
  - Policy Loss
  
- **Phase 3 (Evaluation)**:
  - Win Rate（vs随机策略）
  - Average Turns

### 可视化训练

```bash
# 实时查看日志
tail -f logs/junqi_training_*.log

# 查看错误信息
grep "ERROR" logs/junqi_training_*.log
```

---

## 🎯 最佳实践

### 1. 分阶段训练

```bash
# 阶段1：快速验证（10迭代）
python train.py --iterations 10 --num-games 25

# 阶段2：正式训练（100迭代）
python train.py --resume --iterations 100

# 阶段3：精调（200迭代）
python train.py --resume --iterations 200 --learning-rate 0.0001
```

### 2. 定期备份

```bash
# 每天备份checkpoint和data
cp -r checkpoints/ checkpoints_backup_$(date +%Y%m%d)/
cp -r data/ data_backup_$(date +%Y%m%d)/
```

### 3. 实验追踪

```bash
# 记录每次实验的配置
echo "Experiment: baseline_v1" >> experiments.log
echo "Date: $(date)" >> experiments.log
echo "Config: --num-workers 4 --num-simulations 100" >> experiments.log
python train.py --num-workers 4 --num-simulations 100
```

---

## 📚 相关文档

- `SRS.md` - 软件需求规格
- `TECHNICAL_DOCUMENTATION.md` - 技术文档
- `HARD_CONSTRAINTS_IMPLEMENTATION.md` - 硬约束实现
- `train.py` - 训练脚本源码

---

## 🆘 获取帮助

```bash
# 查看所有可用参数
python train.py --help
```

如有问题，请查看日志文件或检查配置文件 `utils/config.py`。