# 使用预生成数据训练模型指南

本指南介绍如何使用 `generate_heuristic_data.py` 和 `train_with_given_data.py` 进行离线训练。

## 📋 目录

- [快速开始](#快速开始)
- [步骤 1：生成数据](#步骤-1生成数据)
- [步骤 2：训练模型](#步骤-2训练模型)
- [工作流程示例](#工作流程示例)
- [详细参数说明](#详细参数说明)
- [常见问题](#常见问题)

## 快速开始

### 最简单的流程

```bash
# 1. 生成 100 局游戏的数据
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/heuristic_data.npz \
    --heuristic-type aggressive

# 2. 从生成的数据训练模型
python train_with_given_data.py \
    --data-path data/heuristic_data.npz \
    --iterations 50
```

## 步骤 1：生成数据

### 基本用法

生成 100 局游戏，保存到单个文件：

```bash
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/heuristic_data.npz \
    --heuristic-type aggressive \
    --verbose
```

### 分批生成（推荐）

生成 500 局游戏，每 100 局一个文件：

```bash
python generate_heuristic_data.py \
    --num-games 500 \
    --output-path "data/batch_{batch}_games.npz" \
    --heuristic-type aggressive \
    --verbose
```

这会生成：
- `data/batch_1_games.npz` (100 局)
- `data/batch_2_games.npz` (100 局)
- `data/batch_3_games.npz` (100 局)
- `data/batch_4_games.npz` (100 局)
- `data/batch_5_games.npz` (100 局)

### 使用不同类型的 Heuristic Bot

```bash
# 激进型（默认，降低平局率）
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/aggressive_data.npz \
    --heuristic-type aggressive

# 平衡型
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/balanced_data.npz \
    --heuristic-type balanced

# 保守型
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/cautious_data.npz \
    --heuristic-type cautious

# 快速型（用于快速迭代）
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/fast_data.npz \
    --heuristic-type fast
```

### 调整 MCTS 模拟次数

```bash
# 更高质量（300 模拟）
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/high_quality.npz \
    --heuristic-type aggressive \
    --num-simulations 300

# 快速生成（50 模拟）
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/quick.npz \
    --heuristic-type fast \
    --num-simulations 50
```
## 步骤 2：训练模型

### 基本用法（一次性加载所有数据）

```bash
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 50
```

这会：
1. 加载所有匹配 `data/*.npz` 的数据文件
2. 将所有数据添加到 replay buffer
3. 训练 50 个迭代
4. 每 10 个迭代评估一次
5. 每 5 个迭代保存一次检查点

### 增量训练（推荐）

每次迭代加载 1 个新数据文件：

```bash
python train_with_given_data.py \
    --data-path "data/batch_*_games.npz" \
    --incremental \
    --data-per-iter 1 \
    --iterations 50
```

### 增量训练 + 循环数据

如果数据文件用完了，循环使用：

```bash
python train_with_given_data.py \
    --data-path "data/batch_*_games.npz" \
    --incremental \
    --data-per-iter 2 \
    --cycle-data \
    --iterations 100
```

这会在每次迭代加载 2 个新数据文件，如果用完了就从头开始。

### 从现有模型继续训练

```bash
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --model-path checkpoints/model_from_data_final.pth \
    --iterations 100

python train_with_given_data.py 
    --data-path "data/heuristic_data.npz" 
    --model-path checkpoints/LTY.pth 
    --iterations 1
```

### 自定义训练参数

```bash
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 100 \
    --batch-size 64 \
    --learning-rate 0.0005 \
    --batches-per-iter 200 \
    --eval-interval 5 \
    --save-interval 10
```

## 工作流程示例

### 示例 1：预训练（无初始模型）

```bash
# 1. 生成大量预训练数据（激进型）
python generate_heuristic_data.py \
    --num-games 1000 \
    --output-path "data/pretrain/batch_{batch}_games.npz" \
    --heuristic-type aggressive \
    --num-simulations 250 \
    --verbose

# 2. 从头开始训练
python train_with_given_data.py \
    --data-path "data/pretrain/*.npz" \
    --incremental \
    --data-per-iter 1 \
    --iterations 200 \
    --batch-size 32 \
    --learning-rate 0.001
```

### 示例 2：增量训练（持续生成数据）

```bash
# 终端 1：持续生成数据
while true; do
    python generate_heuristic_data.py \
        --num-games 100 \
        --output-path "data/continuous/batch_{batch}.npz" \
        --heuristic-type aggressive
done

# 终端 2：持续训练
python train_with_given_data.py \
    --data-path "data/continuous/*.npz" \
    --incremental \
    --data-per-iter 1 \
    --cycle-data \
    --iterations 1000
```

### 示例 3：混合策略训练

```bash
# 1. 生成不同类型的数据
python generate_heuristic_data.py \
    --num-games 200 \
    --output-path "data/mixed/aggressive_{batch}.npz" \
    --heuristic-type aggressive

python generate_heuristic_data.py \
    --num-games 200 \
    --output-path "data/mixed/balanced_{batch}.npz" \
    --heuristic-type balanced

# 2. 训练时混合使用
python train_with_given_data.py \
    --data-path "data/mixed/*.npz" \
    --incremental \
    --data-per-iter 2 \
    --iterations 100
```

### 示例 4：从在线训练切换到离线训练

```bash
# 1. 先用 train.py 在线训练一些迭代
python train.py --iterations 20

# 2. 生成大量 Heuristic 数据
python generate_heuristic_data.py \
    --num-games 1000 \
    --output-path "data/heuristic/batch_{batch}.npz" \
    --heuristic-type aggressive

# 3. 使用离线训练继续训练
python train_with_given_data.py \
    --data-path "data/heuristic/*.npz" \
    --model-path checkpoints/checkpoint_iter_20.pth \
    --incremental \
    --data-per-iter 1 \
    --iterations 100
```

## 详细参数说明

### generate_heuristic_data.py 参数

| 参数 | 类型 | 必需 | 默认值 | 说明 |
|------|------|--------|----------|------|
| `--num-games` | int | ✓ | - | 要生成的游戏数量 |
| `--output-path` | str | ✓ | - | 输出文件路径（支持 `{batch}` 占位符） |
| `--heuristic-type` | str | - | aggressive | Heuristic Bot 类型 |
| `--num-simulations` | int | - | 250 | MCTS 模拟次数 |
| `--progress-interval` | int | - | 10 | 进度报告间隔（每 N 局） |
| `--verbose` | flag | - | False | 显示详细进度信息 |

**Heuristic Bot 类型**：
- `aggressive`：激进型（推荐，降低平局率）
- `balanced`：平衡型
- `cautious`：保守型
- `fast`：快速型

### train_with_given_data.py 参数

| 参数 | 类型 | 必需 | 默认值 | 说明 |
|------|------|--------|----------|------|
| `--data-path` | str | ✓ | - | 数据文件路径（支持通配符） |
| `--incremental` | flag | - | False | 启用增量训练 |
| `--data-per-iter` | int | - | 1 | 每次迭代加载的数据文件数 |
| `--cycle-data` | flag | - | False | 数据用完后循环使用 |
| `--model-path` | str | - | None | 初始模型路径 |
| `--device` | str | - | auto | 设备选择（cuda/cpu） |
| `--iterations` | int | - | config.NUM_EPOCHS | 训练迭代次数 |
| `--batch-size` | int | - | config.BATCH_SIZE | 批次大小 |
| `--learning-rate` | float | - | config.LEARNING_RATE | 学习率 |
| `--batches-per-iter` | int | - | auto | 每次迭代的批次数量 |
| `--log-interval` | int | - | config.LOG_INTERVAL | 日志间隔 |
| `--eval-interval` | int | - | config.EVAL_INTERVAL | 评估间隔 |
| `--save-interval` | int | - | config.SAVE_INTERVAL | 保存间隔 |

## 常见问题

### Q1: 数据生成很慢，怎么办？

**A**：可以采取以下优化措施：

1. **减少模拟次数**：
```bash
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/quick.npz \
    --heuristic-type fast \
    --num-simulations 50
```

2. **使用快速型 Heuristic Bot**：
```bash
--heuristic-type fast
```

3. **分批生成**：
```bash
# 先生成一批，再生成下一批
python generate_heuristic_data.py --num-games 100 --output-path data/batch_1.npz
python generate_heuristic_data.py --num-games 100 --output-path data/batch_2.npz
```

### Q2: 训练时内存不足？

**A**：可以采取以下措施：

1. **减少批次大小**：
```bash
--batch-size 16  # 或更小
```

2. **减少每次迭代的批次数量**：
```bash
--batches-per-iter 100
```

3. **使用增量训练**（每次只加载部分数据）：
```bash
--incremental --data-per-iter 1
```

### Q3: 如何选择 Heuristic Bot 类型？

**A**：根据训练阶段选择：

| 训练阶段 | 推荐类型 | 原因 |
|---------|-----------|------|
| 预训练 | aggressive | 降低平局率，获得高质量数据 |
| 早期训练 | balanced | 获得均衡的基础策略 |
| 中期训练 | aggressive + balanced | 混合使用，增加多样性 |
| 后期训练 | aggressive | 继续降低平局率 |

### Q4: 增量训练 vs 一次性加载，哪个更好？

**A**：各有优势：

**一次性加载**：
- ✅ 优点：训练更快，数据始终可用
- ❌ 缺点：内存占用大，灵活性低
- 适用场景：数据量不大，内存充足

**增量训练**：
- ✅ 优点：内存占用小，可以持续添加新数据
- ❌ 缺点：需要规划好数据文件
- 适用场景：大量数据，持续生成数据

**推荐**：
- 小规模（< 1000 局）：一次性加载
- 大规模（≥ 1000 局）：增量训练

### Q5: 如何监控训练效果？

**A**：查看日志输出：

```bash
# 训练时会输出：
Phase 1: Loading data (iteration 1)
  Replay buffer size: 5000

Phase 2: Training (updating model)
  Training for 100 batches...
  
Phase 3: Evaluation (testing model performance)
  Win Rate: 45.00%  # 关键指标
  Average Turns: 65.3
```

**关键指标**：
- **Win Rate**：越高越好（目标：>50%）
- **Loss**：下降趋势
- **Average Turns**：合理范围（50-100）

### Q6: 数据文件太大怎么办？

**A**：可以采取以下措施：

1. **分批生成**：
```bash
python generate_heuristic_data.py \
    --num-games 1000 \
    --output-path "data/batch_{batch}.npz" \
    --heuristic-type aggressive
```

2. **压缩数据**：
- `.npz` 已经是压缩格式
- 如果还是太大，减少每批的游戏数

3. **删除旧数据**：
```bash
rm data/old_batch_*.npz
```

### Q7: 如何评估模型性能？

**A**：使用评估脚本：

```bash
# 训练时会自动评估 vs random
# 也可以单独评估
python eval.py --checkpoint checkpoints/model_from_data_final.pth
```

### Q8: 训练过程中断怎么办？

**A**：使用 `--model-path` 继续：

```bash
# 假设训练在迭代 50 时中断
# 使用保存的检查点继续
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --model-path checkpoints/checkpoint_from_data_iter_50.pth \
    --iterations 100
```

## 总结

### 推荐的工作流程

1. **数据生成阶段**：
   ```bash
   python generate_heuristic_data.py \
       --num-games 1000 \
       --output-path "data/batch_{batch}.npz" \
       --heuristic-type aggressive \
       --num-simulations 250 \
       --verbose
   ```

2. **训练阶段**：
   ```bash
   python train_with_given_data.py \
       --data-path "data/batch_*.npz" \
       --incremental \
       --data-per-iter 1 \
       --iterations 200 \
       --batch-size 32 \
       --learning-rate 0.001
   ```

3. **评估阶段**：
   ```bash
   python eval.py --checkpoint checkpoints/model_from_data_final.pth
   ```

### 关键优势

✅ **无需 GPU 生成数据**：使用 CPU 即可  
✅ **降低平局率**：激进型 Heuristic Bot  
✅ **灵活的训练方式**：支持增量和一次性加载  
✅ **易于扩展**：持续生成新数据  
✅ **完整的功能**：训练、评估、保存检查点

通过合理使用这两个脚本，您可以高效地进行离线训练！