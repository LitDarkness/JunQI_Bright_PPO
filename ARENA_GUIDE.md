# Arena 功能使用指南

Arena 功能允许您比较两个 checkpoint 的实力，通过让它们进行对战来确定哪个模型更强。

## 功能特性

- **自动加载模型**：从 checkpoint 文件自动加载两个模型
- **公平对战**：两个模型轮流执红先行，确保公平性
- **详细统计**：记录胜、负、平局以及平均回合数
- **结果保存**：将对战结果保存为 JSON 文件便于分析
- **灵活配置**：支持自定义游戏数量、设备等参数

## 快速开始

### 基本用法

```bash
# 比较两个 checkpoint（默认 20 局）
python arena.py --model1 checkpoints/best_model.pth --model2 checkpoints/latest_model.pth
```

### 完整参数示例

```bash
# 比较两个 checkpoint，进行 50 局比赛，使用 CPU
python arena.py \
    --model1 checkpoints/best_model.pth \
    --model2 checkpoints/latest_model.pth \
    --games 50 \
    --device cpu
```

## 命令行参数

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--model1` | `-m1` | string | 必需 | 第一个模型 checkpoint 的路径 |
| `--model2` | `-m2` | string | 必需 | 第二个模型 checkpoint 的路径 |
| `--games` | `-g` | int | 20 | 对战局数 |
| `--device` | `-d` | string | cuda | 运行设备 (cuda/cpu) |
| `--max-turns` | - | int | 500 | 每局最大回合数 |
| `--no-save` | - | flag | False | 不保存结果到文件 |
| `--results-dir` | - | string | arena_results | 结果保存目录 |

## 使用示例

### 示例 1：比较最新和最佳模型

```bash
python arena.py \
    --model1 checkpoints/best_model.pth \
    --model2 checkpoints/latest_model.pth
```

### 示例 2：比较不同训练阶段的模型

```bash
python arena.py \
    --model1 checkpoints/checkpoint_epoch_50.pth \
    --model2 checkpoints/checkpoint_epoch_100.pth \
    --games 30
```

### 示例 3：快速测试（不保存结果）

```bash
python arena.py \
    --model1 model1.pth \
    --model2 model2.pth \
    --games 10 \
    --no-save
```

### 示例 4：在 CPU 上运行

```bash
python arena.py \
    --model1 checkpoints/model_a.pth \
    --model2 checkpoints/model_b.pth \
    --device cpu
```

## 输出说明

### 控制台输出

运行时会显示以下信息：

```
======================================================================
ARENA: CHECKPOINT BATTLE
======================================================================

Configuration:
  Model 1: checkpoints/best_model.pth
  Model 2: checkpoints/latest_model.pth
  Games: 20
  Device: cuda
  Max Turns: 500
  Save Results: Yes
  Results Dir: arena_results

======================================================================

[对战过程日志...]

======================================================================
BATTLE RESULTS
======================================================================

Model 1: checkpoints/best_model.pth
  Epoch: 100
  Iteration: 500

Model 2: checkpoints/latest_model.pth
  Epoch: 150
  Iteration: 750

============================================================
STATISTICS
============================================================
Total Games: 20

Model 1: 12 wins (60.00%)
  Wins as RED (first): 6
  Wins as BLACK (second): 6

Model 2: 5 wins (25.00%)
  Wins as RED (first): 3
  Wins as BLACK (second): 2

Draws: 3 (15.00%)
Average Turns: 187.5

============================================================
WINNER: Model 1
============================================================

======================================================================
BATTLE SUMMARY
======================================================================

Winner: Model 1

Model 1: 12/20 wins (60.0%)
Model 2: 5/20 wins (25.0%)
Draws: 3/20 (15.0%)

Average Turns: 187.5
======================================================================
```

### 结果文件

结果会保存为 JSON 文件，位于 `arena_results/` 目录下，文件名格式为 `arena_YYYYMMDD_HHMMSS.json`。

结果文件包含：

```json
{
  "stats": {
    "total_games": 20,
    "model1_wins": 12,
    "model2_wins": 5,
    "draws": 3,
    "model1_win_rate": 0.6,
    "model2_win_rate": 0.25,
    "draw_rate": 0.15,
    "avg_turns": 187.5,
    "model1_info": {
      "epoch": 100,
      "iteration": 500,
      "best_win_rate": 0.6,
      "path": "checkpoints/best_model.pth"
    },
    "model2_info": {
      "epoch": 150,
      "iteration": 750,
      "best_win_rate": null,
      "path": "checkpoints/latest_model.pth"
    },
    "model1_wins_as_first": 6,
    "model1_wins_as_second": 6,
    "model2_wins_as_first": 3,
    "model2_wins_as_second": 2,
    "winner": "Model 1"
  },
  "game_history": [
    {
      "game": 1,
      "result": 1,
      "turns": 195,
      "model1_first": true
    },
    ...
  ],
  "model1_path": "checkpoints/best_model.pth",
  "model2_path": "checkpoints/latest_model.pth"
}
```

## 胜负判定规则

- **Model 1 获胜**：胜率 ≥ 55%
- **Model 2 获胜**：胜率 ≥ 55%
- **Model 1 略优**：Model 1 胜率 > Model 2 胜率（但 < 55%）
- **Model 2 略优**：Model 2 胜率 > Model 1 胜率（但 < 55%）
- **平局**：双方胜率相同

## 最佳实践

### 1. 选择合适的游戏数量

- **快速测试**：10-20 局
- **正式评估**：50-100 局
- **高置信度**：100+ 局

### 2. 统计显著性

游戏数量越多，结果越可靠。建议至少 20 局才能获得有意义的比较。

### 3. 轮流先手

Arena 自动确保两个模型轮流执红先行，消除先手优势的影响。

### 4. 结果分析

关注以下指标：

- **胜率**：最直观的强度指标
- **执红/执黑胜率**：检查模型在不同角色下的表现
- **平均回合数**：反映决策的果断性
- **平局率**：高平局率可能表明模型过于保守

## 常见问题

### Q: 如何判断哪个模型更好？

A: 查看输出中的 `WINNER` 字段。如果一个模型的胜率达到 55% 或更高，则认为它明显更强。

### Q: 为什么会有平局？

A: 军棋中平局可能发生在以下情况：
- 双方都无法获胜（如只剩无法移动的棋子）
- 达到最大回合数（默认 500）

### Q: 游戏数量越多越好吗？

A: 不一定。更多的游戏数量会增加统计显著性，但也会消耗更多时间。根据需求选择合适的数量。

### Q: 可以在 CPU 上运行吗？

A: 可以，但速度会慢很多。建议使用 GPU 加速。

### Q: 如何比较训练过程中的模型？

A: 保存不同 epoch 的 checkpoint，然后使用 Arena 比较它们：

```bash
# 训练时保存多个 checkpoint
python train.py --save-interval 10

# 比较 epoch 50 和 epoch 100 的模型
python arena.py \
    --model1 checkpoints/checkpoint_epoch_50.pth \
    --model2 checkpoints/checkpoint_epoch_100.pth
```

## 在代码中使用

除了命令行接口，您也可以在 Python 代码中直接使用 Arena：

```python
from training.arena import Arena

# 创建 Arena
arena = Arena(
    model1_path="checkpoints/model1.pth",
    model2_path="checkpoints/model2.pth",
    device="cuda"
)

# 运行对战
stats = arena.battle(num_games=20)

# 保存结果
arena.save_results("my_results.json")

# 访问统计数据
print(f"Model 1 win rate: {stats['model1_win_rate']:.2%}")
print(f"Winner: {stats['winner']}")
```

## 注意事项

1. **Checkpoint 格式**：确保 checkpoint 文件包含模型权重和配置信息
2. **设备兼容性**：两个模型必须能在同一设备上运行
3. **内存需求**：加载两个模型会占用较多显存，建议使用 8GB+ 显存的 GPU
4. **时间消耗**：每局游戏可能需要几分钟，请根据游戏数量合理安排时间

## 技术细节

### 对战流程

1. 交替选择哪个模型执红先行
2. 使用 MCTS 引擎为每个模型选择动作
3. 每隔一定回合数打印进度
4. 游戏结束时记录结果
5. 计算并显示统计信息

### 统计指标

- **model1_wins_as_first**：Model 1 执红时的胜场
- **model1_wins_as_second**：Model 1 执黑时的胜场
- **model2_wins_as_first**：Model 2 执红时的胜场
- **model2_wins_as_second**：Model 2 执黑时的胜场

这些指标帮助您了解模型在不同角色下的表现差异。