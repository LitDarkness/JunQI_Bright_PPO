# Mixed Arena 使用指南

Mixed Arena 允许您比较 Heuristic Bot 和神经网络 AI 的实力，支持各种组合的对战。

## 功能特性

- **混合对战**：支持 Heuristic vs Neural、Heuristic vs Heuristic、Neural vs Neural
- **灵活配置**：支持不同类型的 Heuristic Bot（平衡型、激进型、保守型、快速型）
- **统一接口**：使用抽象 Player 基类，统一处理不同类型的玩家
- **详细统计**：记录胜、负、平局以及平均回合数
- **结果保存**：将对战结果保存为 JSON 文件便于分析
- **公平对战**：两个玩家轮流执红先行，确保公平性

## 快速开始

### 示例 1：Heuristic Bot vs 神经网络

```bash
# Heuristic Bot (平衡型) vs 训练好的模型
python arena_mixed.py \
    --player1-type heuristic \
    --player2-type neural \
    --player2-model checkpoints/LTY.pth \
    --games 20
```

### 示例 2：神经网络 vs Heuristic Bot

```bash
# 训练好的模型 vs Heuristic Bot
python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/LTY.pth \
    --player2-type heuristic \
    --heuristic2-type aggressive \
    --games 20
```

### 示例 3：两个 Heuristic Bot 对战

```bash
# 平衡型 vs 激进型 Heuristic Bot
python arena_mixed.py \
    --player1-type heuristic \
    --player2-type heuristic \
    --heuristic1-type balanced \
    --heuristic2-type aggressive \
    --games 20
```

### 示例 4：两个神经网络对战（兼容原 Arena）

```bash
# 两个神经网络模型对战
python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/model1.pth \
    --player2-type neural \
    --player2-model checkpoints/model2.pth \
    --games 20
```

## 命令行参数

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--player1-type` | `-p1t` | string | 必需 | 玩家 1 类型 (neural/heuristic) |
| `--player2-type` | `-p2t` | string | 必需 | 玩家 2 类型 (neural/heuristic) |
| `--player1-model` | `-p1m` | string | None | 玩家 1 的模型路径（如果是 neural） |
| `--player2-model` | `-p2m` | string | None | 玩家 2 的模型路径（如果是 neural） |
| `--heuristic1-type` | - | string | balanced | 玩家 1 的 Heuristic Bot 类型 |
| `--heuristic2-type` | - | string | balanced | 玩家 2 的 Heuristic Bot 类型 |
| `--num-simulations` | `-ns` | int | 200 | Heuristic Bot 的 MCTS 模拟次数 |
| `--games` | `-g` | int | 20 | 对战局数 |
| `--device` | `-d` | string | cuda | 运行设备 (cuda/cpu) |
| `--max-turns` | - | int | 500 | 每局最大回合数 |
| `--no-save` | - | flag | False | 不保存结果到文件 |
| `--results-dir` | - | string | arena_mixed_results | 结果保存目录 |

## Heuristic Bot 类型

Mixed Arena 支持多种 Heuristic Bot 类型：

### 1. Balanced（平衡型）
- **特点**：攻守平衡
- **MCTS 参数**：
  - c_puct: 1.5（标准探索）
  - temperature: 1.0（标准随机性）
  - num_simulations: 200（默认）
- **适用场景**：通用对战，测试整体实力

### 2. Aggressive（激进型）
- **特点**：优先进攻
- **MCTS 参数**：
  - c_puct: 1.8（高探索）
  - temperature: 0.8（更确定性，激进）
  - num_simulations: 250（更多模拟）
- **适用场景**：测试攻击策略

### 3. Cautious（保守型）
- **特点**：优先安全
- **MCTS 参数**：
  - c_puct: 1.2（低探索）
  - temperature: 1.2（更随机，避免模式）
  - num_simulations: 150（较少模拟）
- **适用场景**：测试防守策略

### 4. Fast（快速型）
- **特点**：快速决策
- **MCTS 参数**：
  - c_puct: 1.5（标准探索）
  - temperature: 1.0（标准随机性）
  - num_simulations: 50（少模拟）
- **适用场景**：快速测试，快速迭代

## 使用示例

### 测试神经网络是否优于 Heuristic Bot

```bash
# 训练好的模型 vs 平衡型 Heuristic Bot
python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/LTY.pth \
    --player2-type heuristic \
    --games 50 \
    --num-simulations 200
```

**预期结果**：
- 如果神经网络胜率 ≥ 55%，说明训练有效
- 如果胜率 < 50%，说明模型需要改进

### 比较不同 Heuristic Bot 类型

```bash
# 激进型 vs 保守型
python arena_mixed.py \
    --player1-type heuristic \
    --player2-type heuristic \
    --heuristic1-type aggressive \
    --heuristic2-type cautious \
    --games 30
```

**预期结果**：
- 了解不同策略的优势和劣势
- 优化 Heuristic Bot 参数

### 测试训练进展

```bash
# 早期模型 vs 最新模型
python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/checkpoint_epoch_50.pth \
    --player2-type neural \
    --player2-model checkpoints/checkpoint_epoch_100.pth \
    --games 40
```

**预期结果**：
- 验证训练是否提升模型实力
- 评估训练策略效果

## 输出说明

### 控制台输出

运行时会显示以下信息：

```
======================================================================
MIXED ARENA: HEURISTIC VS NEURAL
======================================================================

Configuration:
  Player 1: heuristic (balanced)
  Player 2: neural (checkpoints/LTY.pth)
  Games: 20
  Device: cuda
  Num Simulations: 200
  Max Turns: 500
  Save Results: Yes
  Results Dir: arena_mixed_results

======================================================================

[对战过程日志...]

======================================================================
BATTLE SUMMARY
======================================================================

Winner: Heuristic (balanced) (slight edge)

Player 1 (Heuristic (balanced)): 12/20 wins (60.0%)
Player 2 (Neural (LTY.pth)): 6/20 wins (30.0%)
Draws: 2/20 (10.0%)

Average Turns: 187.5
======================================================================
```

### 结果文件

结果会保存为 JSON 文件，位于 `arena_mixed_results/` 目录下，文件名格式为 `arena_mixed_YYYYMMDD_HHMMSS.json`。

结果文件包含：

```json
{
  "stats": {
    "total_games": 20,
    "player1_wins": 12,
    "player2_wins": 6,
    "draws": 2,
    "player1_win_rate": 0.6,
    "player2_win_rate": 0.3,
    "draw_rate": 0.1,
    "avg_turns": 187.5,
    "player1_name": "Heuristic (balanced)",
    "player2_name": "Neural (LTY.pth)",
    "player1_wins_as_first": 6,
    "player1_wins_as_second": 6,
    "player2_wins_as_first": 3,
    "player2_wins_as_second": 3,
    "winner": "Heuristic (balanced) (slight edge)"
  },
  "game_history": [
    {
      "game": 1,
      "result": 1,
      "turns": 195,
      "player1_first": true
    },
    ...
  ]
}
```

## 胜负判定规则

- **玩家 1 明显优势**：胜率 ≥ 55%
- **玩家 2 明显优势**：胜率 ≥ 55%
- **玩家 1 略优**：玩家 1 胜率 > 玩家 2 胜率（但 < 55%）
- **玩家 2 略优**：玩家 2 胜率 > 玩家 1 胜率（但 < 55%）
- **平局**：双方胜率相同

## 最佳实践

### 1. 选择合适的游戏数量

- **快速测试**：10-20 局
- **正式评估**：50-100 局
- **高置信度**：100+ 局

### 2. 选择 Heuristic Bot 配置

- **测试神经网络**：使用 balanced 型（200 模拟）
- **测试不同策略**：比较 aggressive、balanced、cautious
- **快速迭代**：使用 fast 型（50 模拟）

### 3. 统计显著性

游戏数量越多，结果越可靠。建议至少 20 局才能获得有意义的比较。

### 4. 轮流先手

Arena 自动确保两个玩家轮流执红先行，消除先手优势的影响。

### 5. 结果分析

关注以下指标：

- **胜率**：最直观的强度指标
- **执红/执黑胜率**：检查玩家在不同角色下的表现
- **平均回合数**：反映决策的果断性
- **平局率**：高平局率可能表明策略过于保守

## 常见问题

### Q: 如何判断哪个 AI 更好？

A: 查看输出中的 `WINNER` 字段。如果一个玩家的胜率达到 55% 或更高，则认为它明显更强。

### Q: 为什么会有平局？

A: 军棋中平局可能发生在以下情况：
- 双方都无法获胜（如只剩无法移动的棋子）
- 达到最大回合数（默认 500）
- 双方都有相同实力

### Q: 游戏数量越多越好吗？

A: 不一定。更多的游戏数量会增加统计显著性，但也会消耗更多时间。根据需求选择合适的数量。

### Q: 可以在 CPU 上运行吗？

A: 可以，但速度会慢很多。建议使用 GPU 加速。

### Q: Heuristic Bot 和神经网络哪个更强？

A: 这取决于训练质量和配置：
- **早期训练**：Heuristic Bot 可能更强
- **充分训练**：神经网络应该更强
- **Heuristic Bot 优势**：无需训练，立即可用
- **神经网络优势**：可以通过学习超越规则

### Q: 如何调整 Heuristic Bot 的强度？

A: 通过调整参数：
- **增加模拟次数**（--num-simulations）：更强的搜索
- **选择不同类型**（--heuristic-type）：不同策略
- **调整 MCTS 参数**：修改代码中的 c_puct 和 temperature

### Q: 可以对比训练不同阶段的模型吗？

A: 可以，保存不同 epoch 的 checkpoint，然后使用 Mixed Arena 比较它们：

```bash
# 训练时保存多个 checkpoint
python train.py --save-interval 10

# 比较 epoch 50 和 epoch 100 的模型 vs Heuristic Bot
python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/checkpoint_epoch_50.pth \
    --player2-type heuristic \
    --games 30

python arena_mixed.py \
    --player1-type neural \
    --player1-model checkpoints/checkpoint_epoch_100.pth \
    --player2-type heuristic \
    --games 30
```

## 在代码中使用

除了命令行接口，您也可以在 Python 代码中直接使用 Mixed Arena：

```python
from arena_mixed import NeuralPlayer, HeuristicPlayer, MixedArena

# 创建玩家
player1 = NeuralPlayer("checkpoints/model1.pth", device="cuda")
player2 = HeuristicPlayer(heuristic_type="balanced", num_simulations=200)

# 创建 Arena
arena = MixedArena(player1, player2)

# 运行对战
stats = arena.battle(num_games=20)

# 保存结果
arena.save_results("my_mixed_results.json")

# 访问统计数据
print(f"Player 1 win rate: {stats['player1_win_rate']:.2%}")
print(f"Player 2 win rate: {stats['player2_win_rate']:.2%}")
print(f"Winner: {stats['winner']}")
```

## 注意事项

1. **模型格式**：确保 checkpoint 文件包含模型权重和配置信息
2. **设备兼容性**：两个神经网络必须能在同一设备上运行
3. **内存需求**：加载两个神经网络会占用较多显存，建议使用 8GB+ 显存的 GPU
4. **时间消耗**：每局游戏可能需要几分钟，请根据游戏数量合理安排时间
5. **Heuristic Bot 配置**：不同的 Heuristic Bot 类型有不同的计算复杂度，fast 型最快，aggressive 型最慢

## 技术细节

### 架构设计

Mixed Arena 使用抽象 `Player` 基类：

```python
class Player(ABC):
    @abstractmethod
    def get_action(self, env, state, player, legal_mask):
        pass
    
    @abstractmethod
    def get_name(self):
        pass
```

**实现类**：
- `NeuralPlayer`：包装神经网络 + MCTS
- `HeuristicPlayer`：包装 Heuristic Bot

### 对战流程

1. 交替选择哪个玩家执红先行
2. 根据玩家类型调用相应的 `get_action()`
3. 每隔一定回合数打印进度
4. 游戏结束时记录结果
5. 计算并显示统计信息

### 统计指标

- **player1_wins_as_first**：玩家 1 执红时的胜场
- **player1_wins_as_second**：玩家 1 执黑时的胜场
- **player2_wins_as_first**：玩家 2 执红时的胜场
- **player2_wins_as_second**：玩家 2 执黑时的胜场

这些指标帮助您了解玩家在不同角色下的表现差异。

### 与原 Arena 的区别

| 特性 | arena.py | arena_mixed.py |
|------|-----------|----------------|
| 支持的玩家 | 仅神经网络 | 神经网络 + Heuristic Bot |
| 灵活性 | 固定 | 高（多种 Heuristic Bot 类型） |
| 复杂度 | 低 | 中（需要抽象接口） |
| 扩展性 | 有限 | 高（容易添加新玩家类型） |

## 扩展 Mixed Arena

### 添加新的 Heuristic Bot 类型

在 `heuristic_bot/heuristic_bot.py` 中添加新的创建函数：

```python
def create_custom_bot(num_simulations: int = 200) -> HeuristicBot:
    """Create a custom bot."""
    bot = HeuristicBot(
        num_simulations=num_simulations,
        c_puct=1.5,
        temperature=1.0,
        # 自定义参数
    )
    return bot
```

然后在 `arena_mixed.py` 中添加到选项：

```python
parser.add_argument(
    '--heuristic-type',
    type=str,
    default='balanced',
    choices=['balanced', 'aggressive', 'cautious', 'fast', 'custom'],
    help='Type of heuristic bot'
)
```

### 添加新的玩家类型

实现新的 `Player` 子类：

```python
class CustomPlayer(Player):
    """Custom player implementation."""
    
    def __init__(self, config, logger=None):
        self.config = config
        self.logger = logger
        # 初始化
    
    def get_action(self, env, state, player, legal_mask, turn_count):
        # 实现决策逻辑
        action = self._select_action(...)
        return action, from_pos, to_pos
    
    def get_name(self):
        return "Custom Player"
```

## 总结

Mixed Arena 提供了一个灵活、强大的测试平台，允许您：

1. **验证神经网络训练**：对比训练好的模型和 Heuristic Bot
2. **优化 Heuristic Bot**：测试不同策略和参数
3. **评估训练进展**：对比不同阶段的模型
4. **研究 AI 策略**：比较不同方法的优势

通过合理使用 Mixed Arena，您可以更好地理解和改进您的军棋 AI 系统。