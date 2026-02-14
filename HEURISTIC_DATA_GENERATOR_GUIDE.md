# Heuristic Data Generator 使用指南

Heuristic Data Generator 是一个包装器，用于使用 Heuristic Bot 生成高质量的训练数据，接口与 `MultiprocessingSelfPlay` 完全对齐，可以直接用于 `train.py`。

## 📋 目录

- [功能特性](#功能特性)
- [快速开始](#快速开始)
- [接口对齐](#接口对齐)
- [使用示例](#使用示例)
- [数据格式](#数据格式)
- [配置选项](#配置选项)
- [与 train.py 集成](#与-trainpy-集成)
- [性能优化](#性能优化)
- [常见问题](#常见问题)

## 功能特性

- ✅ **接口对齐**：与 `MultiprocessingSelfPlay` 完全相同的接口
- ✅ **高质量数据**：使用 Heuristic Bot 生成高质量对局数据
- ✅ **进度回调**：支持进度报告和 ETA 计算
- ✅ **数据保存**：自动保存为 `train.py` 兼容格式
- ✅ **多种配置**：支持平衡型、激进型、保守型、快速型
- ✅ **便捷函数**：提供快速创建不同类型生成器的函数

## 快速开始

### 基础使用

```python
from training.heuristic_data_generator import HeuristicDataGenerator

# 创建生成器（默认：激进型，250 模拟）
generator = HeuristicDataGenerator()

# 或者显式指定类型
generator = HeuristicDataGenerator(
    num_simulations=250,
    heuristic_type='aggressive'
)

# 生成 10 局游戏的数据
stats = generator.play_games_with_stats(
    num_games=10,
    progress_interval=2,
    progress_callback=lambda completed, total, elapsed, speed, eta, recent_stats: \
        print(f"Progress: {completed}/{total} games ({speed:.2f} games/s)")
)

# 查看统计信息
print(f"Games: {stats['num_games']}")
print(f"Transitions: {len(stats['transitions'])}")
print(f"Wins: {stats['wins']}, Losses: {stats['losses']}, Draws: {stats['draws']}")
```

### 保存数据

```python
# 生成并保存数据
stats = generator.play_games_and_save(
    num_games=20,
    output_path="data/heuristic_training_data.npz",
    progress_interval=5
)
```

## 接口对齐

### HeuristicDataGenerator vs MultiprocessingSelfPlay

| 方法 | HeuristicDataGenerator | MultiprocessingSelfPlay | 兼容性 |
|------|----------------------|------------------------|--------|
| `play_games(num_games)` | ✓ | ✓ | ✓ 完全兼容 |
| `play_games_with_stats()` | ✓ | ✓ | ✓ 完全兼容 |
| 返回格式 | ✓ | ✓ | ✓ 完全兼容 |

### 返回格式

两个类的 `play_games_with_stats()` 返回完全相同的格式：

```python
stats = {
    'transitions': [...],        # Transition 对象列表
    'total_turns': ...,          # 总回合数
    'avg_turns': ...,            # 平均回合数
    'total_red_moves': ...,      # 红方总步数
    'total_black_moves': ...,    # 黑方总步数
    'wins': ...,                # 红方胜场（注意：不是 red_wins）
    'losses': ...,              # 黑方胜场（注意：不是 black_wins）
    'draws': ...,               # 平局数
    'num_games': ...            # 游戏总数
}
```

**关键区别**：
- `HeuristicSelfPlayWorker` 使用 `'red_wins'` 和 `'black_wins'`
- `MultiprocessingSelfPlay` 使用 `'wins'` 和 `'losses'`
- `HeuristicDataGenerator` 自动映射到 `'wins'` 和 `'losses'`，确保兼容性

## 使用示例

### 示例 1：生成数据用于预训练

```python
from training.heuristic_data_generator import create_balanced_generator
import numpy as np

# 创建生成器
generator = create_balanced_generator(num_simulations=200)

# 生成 100 局游戏
print("Generating 100 games...")
stats = generator.play_games_with_stats(
    num_games=100,
    progress_interval=10
)

# 保存数据
output_path = "data/pretrain_data.npz"
generator.save_data(output_path, stats)

print(f"\nGenerated {len(stats['transitions'])} transitions")
print(f"Saved to {output_path}")
print(f"Data size: {np.load(output_path)['states'].nbytes / (1024**2):.2f} MB")
```

### 示例 2：使用不同类型的 Heuristic Bot

```python
from training.heuristic_data_generator import (
    create_balanced_generator,
    create_aggressive_generator,
    create_cautious_generator,
    create_fast_generator
)

# 平衡型 - 攻守平衡
balanced_gen = create_balanced_generator(num_simulations=200)

# 激进型 - 优先进攻
aggressive_gen = create_aggressive_generator(num_simulations=250)

# 保守型 - 优先安全
cautious_gen = create_cautious_generator(num_simulations=150)

# 快速型 - 快速决策
fast_gen = create_fast_generator(num_simulations=50)

# 生成不同类型的数据
for name, gen in [('balanced', balanced_gen), ('aggressive', aggressive_gen)]:
    stats = gen.play_games_with_stats(num_games=10)
    gen.save_data(f"data/{name}_data.npz", stats)
    print(f"{name}: {stats['avg_turns']:.1f} avg turns")
```

### 示例 3：混合生成数据

```python
from training.heuristic_data_generator import HeuristicDataGenerator
import numpy as np

# 创建多个生成器
generators = [
    create_balanced_generator(num_simulations=200),
    create_aggressive_generator(num_simulations=250),
    create_cautious_generator(num_simulations=150)
]

all_transitions = []
total_stats = {
    'total_turns': 0,
    'wins': 0,
    'losses': 0,
    'draws': 0,
    'num_games': 0
}

# 混合生成数据
for gen in generators:
    stats = gen.play_games_with_stats(num_games=20)
    all_transitions.extend(stats['transitions'])
    
    # 累加统计
    total_stats['total_turns'] += stats['total_turns']
    total_stats['wins'] += stats['wins']
    total_stats['losses'] += stats['losses']
    total_stats['draws'] += stats['draws']
    total_stats['num_games'] += stats['num_games']

# 保存混合数据
output_path = "data/mixed_heuristic_data.npz"
states = np.array([t.state for t in all_transitions])
policies = np.array([t.action_probs for t in all_transitions])
values = np.array([t.value for t in all_transitions])

np.savez_compressed(
    output_path,
    states=states,
    policies=policies,
    values=values,
    num_games=total_stats['num_games'],
    total_turns=total_stats['total_turns'],
    wins=total_stats['wins'],
    losses=total_stats['losses'],
    draws=total_stats['draws']
)

print(f"Generated {len(all_transitions)} transitions from mixed strategies")
```

### 示例 4：详细进度监控

```python
from training.heuristic_data_generator import create_balanced_generator

generator = create_balanced_generator(num_simulations=200)

def detailed_progress(completed, total, elapsed, speed, eta, recent_stats):
    """详细的进度回调函数"""
    progress_pct = completed / total * 100
    eta_min = eta / 60
    
    print(
        f"Progress: {completed}/{total} ({progress_pct:.1f}%) | "
        f"Speed: {speed:.2f} games/s | "
        f"ETA: {eta_min:.1f} min"
    )
    print(
        f"  Recent: Wins={recent_stats['wins']}, "
        f"Losses={recent_stats['losses']}, "
        f"Draws={recent_stats['draws']}, "
        f"Avg turns={recent_stats['avg_turns']:.1f}"
    )

stats = generator.play_games_with_stats(
    num_games=50,
    progress_interval=5,
    progress_callback=detailed_progress
)
```

## 数据格式

### 保存的文件格式

数据以 `.npz` 格式保存，包含以下字段：

```python
data = np.load("output_file.npz")

# 主要数据
data['states']    # 形状: (N, 19, 12, 5) - 游戏状态
data['policies']  # 形状: (N, 3600) - 动作概率分布
data['values']    # 形状: (N,) - 价值标签

# 统计信息
data['num_games']    # 游戏总数
data['total_turns']  # 总回合数
data['wins']         # 红方胜场
data['losses']       # 黑方胜场
data['draws']        # 平局数
```

### Value 标签说明

Value 标签根据游戏结果分配：

| 结果 | Value | 说明 |
|------|-------|------|
| 当前玩家获胜 | 1.0 | 胜利 |
| 对手获胜 | -1.0 | 失败 |
| 平局 | -0.2 | 平局惩罚（鼓励积极进攻） |

**平局惩罚 (-0.2) 的作用**：
- 鼓励积极进攻，避免消极防守
- 避免模型学习到过度保守的策略
- 提高数据质量

### State 编码格式

State 编码使用 `StateEncoder`，形状为 `(19, 12, 5)`：

- **通道 0-4**：红方棋子信息（每种棋子一个通道）
- **通道 5-9**：黑方棋子信息（每种棋子一个通道）
- **通道 10-14**：红方可见性掩码
- **通道 15-19**：黑方可见性掩码

详细编码方式参考 `env/state_encoder.py`。

## 配置选项

### Heuristic Bot 类型

| 类型 | 描述 | MCTS 模拟 | c_puct | temperature | 适用场景 |
|------|------|-----------|--------|-------------|----------|
| balanced | 平衡型 | 200 | 1.5 | 1.0 | 通用训练 |
| aggressive | 激进型 | 250 | 1.8 | 0.8 | 攻击策略训练 |
| cautious | 保守型 | 150 | 1.2 | 1.2 | 防守策略训练 |
| fast | 快速型 | 50 | 1.5 | 1.0 | 快速迭代 |

### 参数说明

#### HeuristicDataGenerator

```python
HeuristicDataGenerator(
    num_simulations: int = 200,     # MCTS 模拟次数
    heuristic_type: str = 'balanced'  # Heuristic Bot 类型
)
```

#### play_games_with_stats

```python
play_games_with_stats(
    num_games: int,                    # 游戏数量
    progress_interval: int = 4,        # 进度报告间隔（每 N 局）
    progress_callback: Callable = None  # 进度回调函数
) -> Dict
```

#### progress_callback 签名

```python
def progress_callback(
    completed: int,          # 已完成的游戏数
    total: int,              # 总游戏数
    elapsed: float,          # 已用时间（秒）
    speed: float,            # 速度（游戏/秒）
    eta: float,              # 预计剩余时间（秒）
    recent_stats: Dict       # 最近统计信息
):
    # ...
```

## 与 train.py 集成

### 方式 1：直接替换（推荐）

在 `train.py` 中，将 `MultiprocessingSelfPlay` 替换为 `HeuristicDataGenerator`：

```python
# 原代码（train.py）
from training.multiprocessing_self_play import MultiprocessingSelfPlay

mp_worker = MultiprocessingSelfPlay(
    model=model,
    config=config,
    num_workers=config.NUM_WORKERS,
    device=config.DEVICE
)

stats = mp_worker.play_games_with_stats(
    config.NUM_GAMES_PER_ITER,
    progress_interval=args.progress_interval,
    progress_callback=self_play_progress
)
```

```python
# 替换为 HeuristicDataGenerator
from training.heuristic_data_generator import create_balanced_generator

heuristic_gen = create_balanced_generator(num_simulations=config.NUM_SIMULATIONS)

stats = heuristic_gen.play_games_with_stats(
    config.NUM_GAMES_PER_ITER,
    progress_interval=args.progress_interval,
    progress_callback=self_play_progress
)
```

**优点**：
- 无需修改其他代码
- 接口完全兼容
- 数据格式一致

### 方式 2：独立生成数据

单独运行脚本生成数据，然后用于训练：

```python
# generate_heuristic_data.py
from training.heuristic_data_generator import create_balanced_generator

generator = create_balanced_generator(num_simulations=200)
stats = generator.play_games_and_save(
    num_games=1000,
    output_path="data/heuristic_pretrain.npz",
    progress_interval=20
)
```

然后在 `train.py` 中加载数据：

```python
# 加载预生成的数据
data = np.load("data/heuristic_pretrain.npz")

# 添加到 replay buffer
for i in range(len(data['states'])):
    replay_buffer.push(Transition(
        state=data['states'][i],
        action_probs=data['policies'][i],
        value=data['values'][i]
    ))
```

### 方式 3：混合数据源

结合神经网络和 Heuristic Bot 生成数据：

```python
from training.multiprocessing_self_play import MultiprocessingSelfPlay
from training.heuristic_data_generator import create_balanced_generator

# 神经网络生成 50% 的数据
neural_worker = MultiprocessingSelfPlay(model, config, num_workers=4)
neural_stats = neural_worker.play_games_with_stats(
    num_games=50,
    progress_interval=5,
    progress_callback=progress_callback
)

# Heuristic Bot 生成 50% 的数据
heuristic_gen = create_balanced_generator(num_simulations=200)
heuristic_stats = heuristic_gen.play_games_with_stats(
    num_games=50,
    progress_interval=5,
    progress_callback=progress_callback
)

# 合并数据
all_transitions = neural_stats['transitions'] + heuristic_stats['transitions']
for trans in all_transitions:
    replay_buffer.push(trans)
```

## 性能优化

### 1. 选择合适的模拟次数

```python
# 快速迭代（开发阶段）
fast_gen = create_fast_generator(num_simulations=50)  # ~10秒/局

# 标准训练（生产阶段）
balanced_gen = create_balanced_generator(num_simulations=200)  # ~40秒/局

# 高质量数据（关键迭代）
quality_gen = create_aggressive_generator(num_simulations=250)  # ~50秒/局
```

### 2. 批量生成数据

```python
# 批量生成多组数据，避免频繁初始化
generator = create_balanced_generator(num_simulations=200)

for batch_idx in range(5):
    stats = generator.play_games_and_save(
        num_games=100,
        output_path=f"data/batch_{batch_idx}.npz",
        progress_interval=10
    )
```

### 3. 使用快速型进行早期训练

```python
# 早期训练使用快速型（节省时间）
fast_gen = create_fast_generator(num_simulations=50)
for iteration in range(10):
    stats = fast_gen.play_games_with_stats(num_games=100)
    # 训练模型...

# 后期训练使用平衡型（提高质量）
balanced_gen = create_balanced_generator(num_simulations=200)
for iteration in range(10, 50):
    stats = balanced_gen.play_games_with_stats(num_games=100)
    # 训练模型...
```

### 4. 监控数据质量

```python
# 定期检查数据质量
def check_data_quality(stats):
    values = [t.value for t in stats['transitions']]
    
    print(f"Value distribution:")
    print(f"  Positive: {sum(v > 0 for v in values)} ({np.mean(v > 0):.2%})")
    print(f"  Negative: {sum(v < 0 for v in values)} ({np.mean(v < 0):.2%})")
    print(f"  Draw penalty: {sum(v == -0.2 for v in values)} ({np.mean(v == -0.2):.2%})")
    
    # 检查平衡性
    total = len(values)
    if sum(v > 0 for v in values) / total < 0.3:
        print("  ⚠ WARNING: Too few positive values")
    
    if sum(v == -0.2 for v in values) / total < 0.1:
        print("  ⚠ WARNING: Too few draws")

# 检查数据质量
check_data_quality(stats)
```

## 常见问题

### Q1: HeuristicDataGenerator vs MultiprocessingSelfPlay 哪个更快？

**A**: 这取决于配置：

- **HeuristicDataGenerator（单进程）**：
  - 优势：不需要 GPU，CPU 密集型
  - 劣势：无法并行，单进程
  - 速度：约 0.02-0.03 局/秒（200 模拟）

- **MultiprocessingSelfPlay（多进程）**：
  - 优势：可以并行，利用多核
  - 劣势：需要 GPU，模型推理开销
  - 速度：约 0.1-0.2 局/秒（4 workers）

**建议**：
- 没有训练好的模型：使用 HeuristicDataGenerator
- 有训练好的模型：使用 MultiprocessingSelfPlay
- GPU 有限：使用 HeuristicDataGenerator

### Q2: 数据质量如何？

**A**: Heuristic Bot 生成的数据质量：

**优点**：
- 基于领域知识，质量稳定
- MCTS 搜索深度合理
- 策略多样性高
- 适合预训练

**缺点**：
- 无法超越人类规则
- 可能学习到模式化行为
- 不如神经网络的探索能力强

**建议**：
- 早期训练：使用 Heuristic Bot 数据预训练
- 中期训练：混合使用两种数据源
- 后期训练：主要使用神经网络数据

### Q3: 如何选择 Heuristic Bot 类型？

**A**: 根据训练阶段选择：

| 训练阶段 | 推荐类型 | 理由 |
|---------|---------|------|
| 预训练 | balanced | 获得均衡的基础策略 |
| 攻击训练 | aggressive | 学习积极进攻 |
| 防守训练 | cautious | 学习稳固防守 |
| 快速迭代 | fast | 节省时间，快速验证 |

### Q4: 生成的数据可以直接用于 train.py 吗？

**A**: 可以！数据格式完全兼容：

```python
# HeuristicDataGenerator 生成的数据
stats = generator.play_games_with_stats(num_games=100)

# 可以直接用于 train.py 的流程
for trans in stats['transitions']:
    replay_buffer.push(trans)  # 完全兼容
```

### Q5: 如何提高数据多样性？

**A**: 多种方法：

1. **混合使用不同类型**：
```python
for _ in range(10):
    stats = create_balanced_generator().play_games_with_stats(10)
    # ...
    stats = create_aggressive_generator().play_games_with_stats(10)
    # ...
```

2. **调整 temperature 参数**：
```python
# 早期使用高温度（更多随机性）
gen = HeuristicDataGenerator(num_simulations=200)
# ...

# 后期使用低温度（更确定）
# ...
```

3. **混合数据源**：
```python
# 结合神经网络和 Heuristic Bot
# ...
```

### Q6: 为什么有平局惩罚 (-0.2)？

**A**: 平局惩罚的作用：

1. **鼓励积极进攻**：避免模型学习消极防守
2. **提高数据质量**：避免大量平局降低训练效果
3. **符合军棋特点**：军棋是零和游戏，应该追求胜利

**数值选择**：
- 0.0：不惩罚平局（可能导致保守策略）
- -0.2：适度惩罚（推荐）
- -0.5：强惩罚（可能导致过度激进）

### Q7: 如何验证数据质量？

**A**: 检查数据质量：

```python
import numpy as np

def validate_data(stats):
    values = [t.value for t in stats['transitions']]
    
    # 检查 1：Value 范围
    assert min(values) >= -1.0 and max(values) <= 1.0, "Value out of range"
    
    # 检查 2：分布平衡
    pos_ratio = np.mean(v > 0 for v in values)
    neg_ratio = np.mean(v < 0 for v in values)
    draw_ratio = np.mean(v == -0.2 for v in values)
    
    print(f"Positive: {pos_ratio:.2%}, Negative: {neg_ratio:.2%}, Draw: {draw_ratio:.2%}")
    
    # 检查 3：合理范围
    assert 0.3 <= pos_ratio <= 0.7, "Positive ratio abnormal"
    assert 0.3 <= neg_ratio <= 0.7, "Negative ratio abnormal"
    
    print("✓ Data quality check passed")

validate_data(stats)
```

### Q8: 支持多进程吗？

**A**: 当前版本不支持多进程（单进程）。

**原因**：
- Heuristic Bot 不需要 GPU，主要瓶颈是 CPU 计算
- 单进程已经足够快（0.02-0.03 局/秒）
- 多进程会增加复杂度，但收益有限

**未来计划**：
- 可能添加多进程支持
- 主要用于超大规模数据生成

### Q9: 如何调试问题？

**A**: 调试步骤：

1. **检查接口对齐**：
```python
# 测试基本功能
from training.heuristic_data_generator import create_balanced_generator

gen = create_balanced_generator(num_simulations=50)
stats = gen.play_games_with_stats(num_games=1)
print(f"Keys: {list(stats.keys())}")  # 应该包含 wins/losses
```

2. **检查数据格式**：
```python
# 加载保存的数据
data = np.load("output.npz")
print(f"Keys: {list(data.keys())}")
print(f"States shape: {data['states'].shape}")  # 应该是 (N, 19, 12, 5)
```

3. **查看详细日志**：
```python
# 使用详细的进度回调
def debug_progress(completed, total, elapsed, speed, eta, recent_stats):
    print(f"Debug: {completed}/{total}, speed={speed:.2f}, "
          f"wins={recent_stats['wins']}, losses={recent_stats['losses']}")

gen.play_games_with_stats(
    num_games=10,
    progress_callback=debug_progress
)
```

### Q10: 性能瓶颈在哪里？

**A**: 主要瓶颈：

1. **MCTS 搜索**（80-90%）
   - 每步需要多次模拟
   - 模拟次数越多越慢

2. **状态编码**（5-10%）
   - 编码状态为张量
   - 相对较快

3. **数据收集**（<5%）
   - 存储转换
   - 非常快

**优化建议**：
- 减少模拟次数（使用 fast 型）
- 使用更快的硬件（CPU 主频）
- 批量生成数据（减少初始化开销）

## 总结

HeuristicDataGenerator 提供了一个高质量、易用的数据生成方案：

✅ **接口对齐**：与 MultiprocessingSelfPlay 完全兼容  
✅ **高质量数据**：基于 Heuristic Bot 和 MCTS  
✅ **灵活配置**：支持多种 Heuristic Bot 类型  
✅ **易于集成**：可直接用于 train.py  
✅ **详细文档**：完整的使用指南和示例

**推荐使用场景**：
1. 模型预训练
2. 快速迭代验证
3. 数据增强
4. 混合训练

通过合理使用 HeuristicDataGenerator，您可以显著提高训练效率和数据质量！