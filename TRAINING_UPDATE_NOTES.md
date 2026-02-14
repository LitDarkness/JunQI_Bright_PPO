# train_with_given_data.py 更新说明

## 📝 更新内容

### 1. 评估控制参数

**新增参数**：
- `--eval`：启用评估（默认不评估）
- `--no-eval`：显式禁用评估（默认行为）

**使用方式**：
```bash
# 默认不评估（推荐，节省时间）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 50

# 启用评估
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 50 \
    --eval
```

**说明**：
- 默认情况下，**不会进行评估**（因为评估比较耗时）
- 如果需要评估性能，使用 `--eval` 参数
- `--no-eval` 是默认行为的显式声明

### 2. iterations 参数语义修改

**修改**：`--iterations` 现在表示"增量"的训练次数，而不是总数

**示例**：

#### 场景 1：从头开始训练
```bash
# 训练 50 轮（0 到 49）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 50
```

#### 场景 2：从现有检查点继续
```bash
# 从 iteration 20 的检查点继续，再训练 10 轮
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --model-path checkpoints/checkpoint_iter_20.pth \
    --iterations 10
```
**结果**：训练 iteration 20 到 29（共 10 轮）

#### 场景 3：多次增量训练
```bash
# 第 1 次：训练 20 轮（0 到 19）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 20

# 第 2 次：继续训练 10 轮（20 到 29）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --model-path checkpoints/checkpoint_iter_19.pth \
    --iterations 10

# 第 3 次：继续训练 10 轮（30 到 39）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --model-path checkpoints/checkpoint_iter_29.pth \
    --iterations 10
```

## 🔄 迭代计数逻辑

### 旧版本（已废弃）
```python
# 旧逻辑
config.NUM_EPOCHS = args.iterations  # 直接设置总数
for iteration in range(start_iteration, config.NUM_EPOCHS):
    # 训练逻辑
```

**问题**：
- 如果从 iteration 20 继续，输入 `--iterations 1`，不会训练任何轮次
- 因为 `range(20, 1)` 是空的

### 新版本（当前）
```python
# 新逻辑
num_iterations_to_run = args.iterations
end_iteration = start_iteration + num_iterations_to_run
for iteration in range(start_iteration, end_iteration):
    # 训练逻辑
```

**优势**：
- `--iterations 10` 总是训练 10 轮
- 无论从哪个检查点开始
- 符合用户直觉

## 📊 日志输出变化

### 迭代显示

**旧版本**：
```
Iteration 1/100
Iteration 2/100
...
```

**新版本**：
```
Iteration 21 (training iteration 1/10)  # 总迭代 21，本次训练第 1 轮
Iteration 22 (training iteration 2/10)  # 总迭代 22，本次训练第 2 轮
...
```

### 评估显示

**默认（不评估）**：
```
Phase 1: Loading data (iteration 1)
  Replay buffer size: 5000

Phase 2: Training (updating model)
  Training for 100 batches...
  Epoch Loss: 0.4567
```

**启用评估**：
```
Phase 1: Loading data (iteration 1)
  Replay buffer size: 5000

Phase 2: Training (updating model)
  Training for 100 batches...
  Epoch Loss: 0.4567

Phase 3: Evaluation (testing model performance)
  Win Rate: 45.00%
```

## 🎯 使用示例

### 示例 1：快速测试（不评估）
```bash
# 生成数据
python generate_heuristic_data.py \
    --num-games 20 \
    --output-path test_data/test.npz \
    --heuristic-type fast \
    --num-simulations 50

# 训练（不评估）
python train_with_given_data.py \
    --data-path test_data/test.npz \
    --iterations 5
```

### 示例 2：完整训练（带评估）
```bash
# 生成数据
python generate_heuristic_data.py \
    --num-games 100 \
    --output-path data/heuristic_data.npz \
    --heuristic-type aggressive \
    --num-simulations 250 \
    --verbose

# 训练（带评估）
python train_with_given_data.py \
    --data-path data/heuristic_data.npz \
    --iterations 50 \
    --eval \
    --eval-interval 10 \
    --save-interval 10
```

### 示例 3：增量训练（多次运行）
```bash
# 第 1 次训练
python train_with_given_data.py \
    --data-path data/batch_1.npz \
    --iterations 20 \
    --save-interval 5

# 第 2 次训练（从第 1 次的检查点继续）
python train_with_given_data.py \
    --data-path data/batch_2.npz \
    --model-path checkpoints/checkpoint_from_data_iter_20.pth \
    --iterations 10 \
    --save-interval 5

# 第 3 次训练（继续）
python train_with_given_data.py \
    --data-path data/batch_3.npz \
    --model-path checkpoints/checkpoint_from_data_iter_30.pth \
    --iterations 10 \
    --save-interval 5
```

## ⚠️ 重要提示

### 1. 评估默认不开启

**原因**：评估需要运行多局游戏，比较耗时（可能比训练还慢）

**建议**：
- 早期训练：不评估（`--no-eval` 或默认）
- 后期训练：启用评估（`--eval`）
- 验证时：单独运行评估

### 2. iterations 是增量次数

**记住**：`--iterations` 表示"还要训练多少轮"，不是"总共训练多少轮"

**示例**：
- 已经训练了 20 轮，想再训练 10 轮 → `--iterations 10`
- 从头开始训练 50 轮 → `--iterations 50`
- 从检查点继续训练 → `--iterations` + `--model-path`

### 3. 迭代编号

**编号规则**：
- 从 0 开始计数（0, 1, 2, ...）
- 保存的检查点编号是实际的迭代次数
- 不是本次训练的序号

**示例**：
```
Iteration 21 (training iteration 1/10)
```
- `21`：实际迭代编号（从 0 开始）
- `1/10`：本次训练的第 1 轮，共 10 轮

## 📚 相关文档

- `TRAIN_WITH_DATA_GUIDE.md`：完整使用指南
- `HEURISTIC_DATA_GENERATOR_GUIDE.md`：数据生成指南
- `train_with_given_data.py`：训练脚本源码
- `generate_heuristic_data.py`：数据生成脚本源码

## 🆘 常见问题

### Q1: 为什么默认不评估？

**A**：评估比较耗时（可能需要几分钟），而训练可能只需要几秒。默认不评估可以加快训练速度。

### Q2: 如何知道训练效果？

**A**：
1. 查看 Loss 下降情况
2. 定期启用 `--eval` 评估
3. 使用 `eval.py` 单独评估

### Q3: iterations 参数怎么理解？

**A**：简单理解就是"再训练多少轮"：
- 从头开始：`--iterations 50` → 训练 50 轮
- 从迭代 20 继续：`--iterations 10` → 再训练 10 轮（20 到 29）

### Q4: 如何知道当前训练了多少轮？

**A**：查看日志：
```
Iteration 21 (training iteration 1/10)
```
- `21`：总共训练了 21 轮（从 0 开始）
- `1/10`：本次训练的第 1 轮，共 10 轮

### Q5: 评估间隔怎么设置？

**A**：根据需要：
```bash
# 每 5 轮评估一次（频繁）
--eval --eval-interval 5

# 每 20 轮评估一次（适中）
--eval --eval-interval 20

# 每 50 轮评估一次（稀疏）
--eval --eval-interval 50
```

## ✅ 总结

### 主要改进

1. ✅ **评估默认不开启**：节省训练时间
2. ✅ **iterations 是增量次数**：符合用户直觉
3. ✅ **清晰的迭代显示**：显示总迭代和本次训练轮次
4. ✅ **灵活的评估控制**：随时启用/禁用

### 推荐使用

```bash
# 快速迭代（不评估）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 50

# 完整训练（带评估）
python train_with_given_data.py \
    --data-path "data/*.npz" \
    --iterations 100 \
    --eval \
    --eval-interval 20 \
    --save-interval 10
```

这些改进让训练更加灵活和高效！