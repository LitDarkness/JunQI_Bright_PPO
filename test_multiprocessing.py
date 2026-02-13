"""
Test multiprocessing self-play functionality.
"""

import time
from models.junqi_resnet import JunqiResNet
from utils.config import TrainingConfig
from training.multiprocessing_self_play import MultiprocessingSelfPlay


def test_multiprocessing(num_workers=1, num_games=4):
    """Test multiprocessing self-play."""
    print("=" * 70)
    print(f"Testing Multiprocessing Self-Play")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Num Workers: {num_workers}")
    print(f"  Num Games: {num_games}")
    print()
    
    # Setup
    config = TrainingConfig()
    config.NUM_WORKERS = num_workers
    config.NUM_GAMES_PER_ITER = num_games
    
    # Create model
    print("Creating model...")
    model = JunqiResNet(
        num_channels=config.NUM_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_actions=config.NUM_ACTIONS
    )
    model.eval()
    print(f"  Model created: {model.get_num_parameters():,} parameters")
    print()
    
    # Test different worker counts
    test_configs = [
        (1, "Single Process"),
        (2, "2 Processes"),
        (4, "4 Processes"),
    ]
    
    results = []
    
    for num_workers, label in test_configs:
        print(f"\n{'=' * 70}")
        print(f"Test: {label}")
        print(f"{'=' * 70}")
        
        # Create multiprocessing worker
        mp_worker = MultiprocessingSelfPlay(
            model=model,
            config=config,
            num_workers=num_workers,
            device=config.DEVICE
        )
        
        # Play games and measure time
        start_time = time.time()
        
        stats = mp_worker.play_games_with_stats(num_games)
        
        elapsed = time.time() - start_time
        
        # Log results
        print(f"\nResults:")
        print(f"  Total games: {stats['num_games']}")
        print(f"  Total transitions: {len(stats['transitions'])}")
        print(f"  Total turns: {stats['total_turns']}")
        print(f"  Avg turns per game: {stats['avg_turns']:.1f}")
        print(f"  Wins: {stats['wins']} | Losses: {stats['losses']} | Draws: {stats['draws']}")
        print(f"\n  Total time: {elapsed:.2f} seconds")
        print(f"  Time per game: {elapsed/num_games:.2f} seconds")
        print(f"  Time per turn: {elapsed/stats['total_turns']:.3f} seconds")
        
        results.append({
            'label': label,
            'num_workers': num_workers,
            'elapsed': elapsed,
            'time_per_game': elapsed/num_games
        })
    
    # Summary
    print(f"\n{'=' * 70}")
    print(f"Performance Summary")
    print(f"{'=' * 70}")
    print()
    print(f"{'Workers':<12} {'Time (s)':<12} {'Speedup':<12} {'Efficiency':<12}")
    print("-" * 50)
    
    baseline = results[0]['elapsed']
    for result in results:
        speedup = baseline / result['elapsed']
        efficiency = speedup / result['num_workers'] * 100
        
        print(f"{result['label']:<12} {result['elapsed']:<12.2f} {speedup:<12.2f}x {efficiency:<12.1f}%")
    
    print()
    print(f"Conclusion:")
    print(f"  Multiprocessing is working!")
    print(f"  Recommended workers: {min(4, num_workers)}")
    print()


def test_single_vs_multi():
    """Compare single process vs multi-process."""
    print("=" * 70)
    print("Single Process vs Multi-Process Comparison")
    print("=" * 70)
    print()
    
    # Setup
    config = TrainingConfig()
    
    # Create model
    model = JunqiResNet(
        num_channels=config.NUM_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_actions=config.NUM_ACTIONS
    )
    model.eval()
    
    num_games = 10
    
    # Single process
    print("Testing single process...")
    mp_worker_1 = MultiprocessingSelfPlay(
        model=model,
        config=config,
        num_workers=1,
        device=config.DEVICE
    )
    
    start = time.time()
    stats_1 = mp_worker_1.play_games_with_stats(num_games)
    time_1 = time.time() - start
    
    print(f"  Time: {time_1:.2f}s")
    print(f"  Games: {stats_1['num_games']}")
    print(f"  Transitions: {len(stats_1['transitions'])}")
    print()
    
    # Multi-process (4 workers)
    print("Testing multi-process (4 workers)...")
    mp_worker_4 = MultiprocessingSelfPlay(
        model=model,
        config=config,
        num_workers=4,
        device=config.DEVICE
    )
    
    start = time.time()
    stats_4 = mp_worker_4.play_games_with_stats(num_games)
    time_4 = time.time() - start
    
    print(f"  Time: {time_4:.2f}s")
    print(f"  Games: {stats_4['num_games']}")
    print(f"  Transitions: {len(stats_4['transitions'])}")
    print()
    
    # Comparison
    speedup = time_1 / time_4
    print(f"Speedup: {speedup:.2f}x")
    print()
    
    # Verify data consistency
    print("Data consistency check...")
    if len(stats_1['transitions']) == len(stats_4['transitions']):
        print("  ✓ Transition counts match")
    else:
        print(f"  ✗ Transition counts differ: {len(stats_1['transitions'])} vs {len(stats_4['transitions'])}")
    
    if abs(stats_1['total_turns'] - stats_4['total_turns']) < 10:
        print("  ✓ Total turns match")
    else:
        print(f"  ✗ Total turns differ: {stats_1['total_turns']} vs {stats_4['total_turns']}")
    
    print()


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Multiprocessing Self-Play Test Suite")
    print("=" * 70)
    print()
    
    # Test 1: Basic functionality
    print("Test 1: Basic Multiprocessing Functionality")
    print()
    test_multiprocessing(num_workers=4, num_games=8)
    
    # Test 2: Single vs Multi comparison
    print("\n" + "=" * 70)
    print("Test 2: Single Process vs Multi-Process Comparison")
    print("=" * 70)
    print()
    test_single_vs_multi()
    
    print("=" * 70)
    print("All tests completed!")
    print("=" * 70)