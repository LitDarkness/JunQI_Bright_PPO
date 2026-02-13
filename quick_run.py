"""
Quick validation run for testing the training system.
Minimal configuration for fast testing.
"""

import os
import sys
import torch
import numpy as np

from utils.config import QuickRunConfig
from utils.logger import get_logger
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from training.replay_buffer import ReplayBuffer
from training.self_play import SelfPlayWorker
from training.trainer import Trainer
from training.evaluator import Evaluator


def main():
    """Quick validation run."""
    
    print("=" * 80)
    print("QUICK VALIDATION RUN")
    print("=" * 80)
    print()
    
    # Setup quick configuration
    config = QuickRunConfig()
    
    # Setup logger
    logger = get_logger("quick_run", config.LOG_DIR)
    
    print("Configuration:")
    print(f"  Device: {config.DEVICE}")
    print(f"  Model: {config.NUM_RES_BLOCKS} ResBlocks, {config.NUM_FILTERS} filters")
    print(f"  Batch Size: {config.BATCH_SIZE}")
    print(f"  Learning Rate: {config.LEARNING_RATE}")
    print(f"  MCTS Simulations: {config.NUM_SIMULATIONS}")
    print(f"  Num Games: {config.NUM_GAMES_PER_ITER}")
    print(f"  Num Epochs: {config.NUM_EPOCHS}")
    print()
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Set random seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # ==================== Test 1: Model Creation ====================
    print("Test 1: Creating model...")
    try:
        model = JunqiResNet(
            num_channels=config.NUM_CHANNELS,
            num_filters=config.NUM_FILTERS,
            num_res_blocks=config.NUM_RES_BLOCKS,
            num_actions=config.NUM_ACTIONS
        )
        
        num_params = model.get_num_parameters()
        model_size = model.get_model_size()
        
        print(f"  ✓ Model created successfully")
        print(f"    Parameters: {num_params:,}")
        print(f"    Size: {model_size:.2f} MB")
        print()
    except Exception as e:
        print(f"  ✗ Model creation failed: {e}")
        return False
    
    # ==================== Test 2: Model Forward Pass ====================
    print("Test 2: Testing model forward pass...")
    try:
        model.eval()
        
        # Create dummy input
        batch_size = 2
        x = torch.randn(batch_size, config.NUM_CHANNELS, 12, 5)
        legal_mask = torch.ones(batch_size, config.NUM_ACTIONS, dtype=torch.bool)
        
        # Forward pass
        with torch.no_grad():
            policy_logits, value = model(x, legal_mask)
        
        print(f"  ✓ Forward pass successful")
        print(f"    Policy logits shape: {policy_logits.shape}")
        print(f"    Value shape: {value.shape}")
        print(f"    Value range: [{value.min().item():.4f}, {value.max().item():.4f}]")
        print()
    except Exception as e:
        print(f"  ✗ Forward pass failed: {e}")
        return False
    
    # ==================== Test 3: State Encoder ====================
    print("Test 3: Testing state encoder...")
    try:
        encoder = StateEncoder()
        
        # Create dummy state
        state = [0] * 60
        current_player = 1
        
        # Encode state
        state_tensor = encoder.encode_state(state, current_player)
        
        print(f"  ✓ State encoding successful")
        print(f"    Input shape: [60]")
        print(f"    Output shape: {state_tensor.shape}")
        print(f"    Output dtype: {state_tensor.dtype}")
        print()
    except Exception as e:
        print(f"  ✗ State encoding failed: {e}")
        return False
    
    # ==================== Test 4: Environment ====================
    print("Test 4: Testing environment...")
    try:
        from env.junqi_wrapper import JunqiWrapper
        
        env = JunqiWrapper(use_perfect_info=True)
        state, current_player = env.reset()
        
        legal_mask = env.get_legal_action_mask(current_player)
        legal_actions = env.get_legal_actions(current_player)
        
        print(f"  ✓ Environment working")
        print(f"    State shape: {len(state)}")
        print(f"    Current player: {current_player}")
        print(f"    Legal actions: {len(legal_actions)}")
        print(f"    Legal mask sum: {legal_mask.sum()}")
        print()
    except Exception as e:
        print(f"  ✗ Environment test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ==================== Test 5: MCTS Engine ====================
    print("Test 5: Testing MCTS engine...")
    try:
        from mcts.mcts_engine import MCTSEngine
        
        mcts = MCTSEngine(model, encoder, config, config.DEVICE)
        
        # Run a few MCTS simulations
        visit_counts = mcts.search(env, state, current_player, legal_mask, num_simulations=10)
        
        print(f"  ✓ MCTS working")
        print(f"    Visit counts: {len(visit_counts)} actions")
        print(f"    Total visits: {sum(visit_counts.values())}")
        print(f"    Top action visits: {max(visit_counts.values()) if visit_counts else 0}")
        print()
    except Exception as e:
        print(f"  ✗ MCTS test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ==================== Test 6: Self-Play ====================
    print("Test 6: Testing self-play (1 game)...")
    try:
        worker = SelfPlayWorker(model, encoder, config, config.DEVICE)
        
        # Play one game
        stats = worker.play_game_with_stats()
        
        print(f"  ✓ Self-play working")
        print(f"    Turns: {stats['turns']}")
        print(f"    Red moves: {stats['red_moves']}")
        print(f"    Black moves: {stats['black_moves']}")
        print(f"    Winner: {stats['winner']}")
        print(f"    Transitions: {stats['num_transitions']}")
        print()
    except Exception as e:
        print(f"  ✗ Self-play test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ==================== Test 7: Replay Buffer ====================
    print("Test 7: Testing replay buffer...")
    try:
        replay_buffer = ReplayBuffer(max_size=1000)
        
        # Add some transitions
        for i in range(10):
            replay_buffer.push(stats['transitions'][i % len(stats['transitions'])])
        
        # Sample
        batch = replay_buffer.sample(5)
        buffer_stats = replay_buffer.get_stats()
        
        print(f"  ✓ Replay buffer working")
        print(f"    Buffer size: {len(replay_buffer)}")
        print(f"    Sampled batch: {len(batch)}")
        print(f"    Buffer stats: {buffer_stats}")
        print()
    except Exception as e:
        print(f"  ✗ Replay buffer test failed: {e}")
        return False
    
    # ==================== Test 8: Training Step ====================
    print("Test 8: Testing training step...")
    try:
        trainer = Trainer(model, config, logger, config.DEVICE)
        
        # Train one step
        train_stats = trainer.train_step(batch, 0)
        
        print(f"  ✓ Training step working")
        print(f"    Loss: {train_stats['loss']:.4f}")
        print(f"    Value loss: {train_stats['value_loss']:.4f}")
        print(f"    Policy loss: {train_stats['policy_loss']:.4f}")
        print(f"    Learning rate: {train_stats['lr']:.6f}")
        print()
    except Exception as e:
        print(f"  ✗ Training step failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ==================== Test 9: Evaluation ====================
    print("Test 9: Testing evaluation (2 games)...")
    try:
        evaluator = Evaluator(model, encoder, config, config.DEVICE)
        
        # Evaluate vs random
        eval_stats = evaluator.evaluate_vs_random(num_games=2)
        
        print(f"  ✓ Evaluation working")
        print(f"    Wins: {eval_stats['wins']}")
        print(f"    Losses: {eval_stats['losses']}")
        print(f"    Draws: {eval_stats['draws']}")
        print(f"    Win rate: {eval_stats['win_rate']:.2%}")
        print()
    except Exception as e:
        print(f"  ✗ Evaluation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ==================== Test 10: Save/Load ====================
    print("Test 10: Testing save/load...")
    try:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "test_checkpoint.pth")
        
        # Save
        trainer.save_checkpoint(checkpoint_path)
        
        # Load with weights_only=False for PyTorch 2.6+ compatibility
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        
        print(f"  ✓ Save/load working")
        print(f"    Checkpoint saved to: {checkpoint_path}")
        print(f"    Checkpoint epoch: {checkpoint['epoch']}")
        print(f"    Checkpoint keys: {list(checkpoint.keys())}")
        print()
    except Exception as e:
        print(f"  ✗ Save/load test failed: {e}")
        return False
    
    # ==================== All Tests Passed ====================
    print("=" * 80)
    print("ALL TESTS PASSED! ✓")
    print("=" * 80)
    print()
    print("The training system is ready to use!")
    print()
    print("Next steps:")
    print("  1. Run 'python train.py' for full training")
    print("  2. Check 'logs/' directory for detailed logs")
    print("  3. Monitor GPU usage with nvidia-smi")
    print()
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)