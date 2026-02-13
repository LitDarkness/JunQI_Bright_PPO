"""
Performance test for training speed.
Tests the impact of MCTS caching optimization.
"""

import time
import torch
from env.junqi_wrapper import JunqiWrapper
from mcts.mcts_engine import MCTSEngine
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from training.self_play import SelfPlayWorker
from utils.config import QuickRunConfig


def test_performance():
    """Test training performance."""
    print("=" * 70)
    print("性能测试：MCTS 缓存优化效果")
    print("=" * 70)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n使用设备: {device}")
    
    # Create model
    model = JunqiResNet(
        num_channels=19,
        num_filters=64,      # Small for testing
        num_res_blocks=2,
        num_actions=3600
    )
    model.eval()
    
    encoder = StateEncoder()
    
    # Create config
    config = QuickRunConfig()
    
    # Create worker
    worker = SelfPlayWorker(model, encoder, config, device)
    
    # Set max_turns to 10 for quick test
    worker.env.max_turns = 10
    worker.env.no_capture_counter = 0
    
    print(f"\n测试配置:")
    print(f"  max_turns: {worker.env.max_turns}")
    print(f"  max_no_capture_turns: {worker.env.max_no_capture_turns}")
    print(f"  NUM_SIMULATIONS: {config.NUM_SIMULATIONS}")
    
    # Run test
    print(f"\n开始测试...")
    start_time = time.time()
    
    stats = worker.play_game_with_stats()
    
    end_time = time.time()
    elapsed = end_time - start_time
    
    # Results
    print(f"\n{'=' * 70}")
    print(f"测试结果:")
    print(f"{'=' * 70}")
    print(f"总回合数: {stats['turns']}")
    print(f"红方移动: {stats['red_moves']}")
    print(f"黑方移动: {stats['black_moves']}")
    print(f"胜利者: {'红方' if stats['winner'] == 1 else '黑方' if stats['winner'] == -1 else '平局'}")
    print(f"数据点数: {stats['num_transitions']}")
    print(f"\n总耗时: {elapsed:.2f} 秒")
    print(f"平均每回合: {elapsed / stats['turns']:.3f} 秒")
    
    # Predictions
    print(f"\n{'=' * 70}")
    print(f"性能预测:")
    print(f"{'=' * 70}")
    
    turns_100 = elapsed * 100 / stats['turns']
    turns_200 = elapsed * 200 / stats['turns']
    
    print(f"100回合预计: {turns_100:.1f} 秒 ({turns_100/60:.1f} 分钟)")
    print(f"200回合预计: {turns_200:.1f} 秒 ({turns_200/60:.1f} 分钟)")
    
    # Comparison
    print(f"\n{'=' * 70}")
    print(f"优化对比:")
    print(f"{'=' * 70}")
    print(f"优化前 (双重MCTS):")
    print(f"  10回合 ≈ 36秒")
    print(f"  100回合 ≈ 360秒 (6分钟)")
    print(f"  200回合 ≈ 720秒 (12分钟)")
    print(f"\n优化后 (缓存MCTS):")
    print(f"  {stats['turns']}回合 ≈ {elapsed:.1f}秒")
    print(f"  100回合 ≈ {turns_100:.1f}秒 ({turns_100/60:.1f}分钟)")
    print(f"  200回合 ≈ {turns_200:.1f}秒 ({turns_200/60:.1f}分钟)")
    
    speedup = 36 / (elapsed * 10 / stats['turns']) if stats['turns'] > 0 else 0
    print(f"\n加速比: {speedup:.2f}x ⚡")
    
    return stats, elapsed


if __name__ == "__main__":
    test_performance()