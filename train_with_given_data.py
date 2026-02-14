"""
Train model from pre-generated data (no self-play).
Supports incremental training from multiple data files.
"""

import os
import sys
import argparse
import glob
import torch
import numpy as np
from datetime import datetime

from utils.config import TrainingConfig
from utils.logger import get_logger
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from training.replay_buffer import ReplayBuffer, Transition
from training.trainer import Trainer
from training.evaluator import Evaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train JunQi model from pre-generated data'
    )
    
    # Data configuration
    parser.add_argument('--data-path', type=str, required=True,
                       help='Path to training data files (supports wildcards, e.g., "data/*.npz")')
    parser.add_argument('--incremental', action='store_true',
                       help='Enable incremental training (load new data each iteration)')
    parser.add_argument('--data-per-iter', type=int, default=1,
                       help='Number of data files to load per iteration (default: 1)')
    parser.add_argument('--cycle-data', action='store_true',
                       help='Cycle through data files if running out of new data')
    
    # Model configuration
    parser.add_argument('--model-path', type=str, default=None,
                       help='Path to initial model checkpoint (optional)')
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu'],
                       help='Device to use (default: auto-detect)')
    
    # Training configuration
    parser.add_argument('--iterations', type=int, default=None,
                       help='Number of training iterations to run (default: config.NUM_EPOCHS)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (default: config.BATCH_SIZE)')
    parser.add_argument('--learning-rate', type=float, default=None,
                       help='Learning rate (default: config.LEARNING_RATE)')
    parser.add_argument('--batches-per-iter', type=int, default=None,
                       help='Number of batches per iteration (default: auto-calculated)')
    
    # Logging and evaluation
    parser.add_argument('--log-interval', type=int, default=None,
                       help='Log every N steps (default: config.LOG_INTERVAL)')
    parser.add_argument('--eval', action='store_true',
                       help='Enable evaluation (default: False, evaluation is skipped)')
    parser.add_argument('--no-eval', action='store_true',
                       help='Explicitly disable evaluation (default: True)')
    parser.add_argument('--eval-interval', type=int, default=None,
                       help='Evaluate every N iterations (default: config.EVAL_INTERVAL)')
    parser.add_argument('--save-interval', type=int, default=25,
                       help='Save checkpoint every N iterations (default: config.SAVE_INTERVAL)')
    
    return parser.parse_args()


def load_data_file(file_path, logger):
    """
    Load a single data file.
    
    Args:
        file_path: Path to .npz file
        logger: Logger for logging
        
    Returns:
        List of Transition objects
    """
    logger.info(f"  Loading data from {file_path}")
    
    if not os.path.exists(file_path):
        logger.warning(f"  Data file not found: {file_path}")
        return []
    
    # Load data
    data = np.load(file_path)
    
    # Extract arrays
    states = data['states']          # (N, 19, 12, 5)
    policies = data['policies']      # (N, 3600)
    values = data['values']          # (N,)
    
    # Verify shapes
    assert states.ndim == 4, f"States should be 4D, got {states.ndim}D"
    assert states.shape[1:] == (19, 12, 5), f"State shape mismatch: {states.shape}"
    assert policies.ndim == 2, f"Policies should be 2D, got {policies.ndim}D"
    assert policies.shape[1] == 3600, f"Policy shape mismatch: {policies.shape}"
    assert values.ndim == 1, f"Values should be 1D, got {values.ndim}D"
    assert len(states) == len(policies) == len(values), "Data length mismatch"
    
    # Create Transition objects
    transitions = []
    for i in range(len(states)):
        transitions.append(Transition(
            state=states[i],
            action_probs=policies[i],
            value=values[i]
        ))
    
    # Log statistics
    if 'num_games' in data:
        num_games = data['num_games']
        total_turns = data.get('total_turns', 0)
        wins = data.get('wins', 0)
        losses = data.get('losses', 0)
        draws = data.get('draws', 0)
        
        logger.info(f"    Games: {num_games}, Turns: {total_turns}")
        logger.info(f"    Wins: {wins}, Losses: {losses}, Draws: {draws}")
    
    logger.info(f"    Loaded {len(transitions)} transitions")
    
    return transitions


def load_all_data_files(file_pattern, logger):
    """
    Load all data files matching pattern.
    
    Args:
        file_pattern: File path pattern (supports wildcards)
        logger: Logger for logging
        
    Returns:
        List of file paths
    """
    # Expand wildcards
    file_paths = sorted(glob.glob(file_pattern))
    
    if not file_paths:
        logger.warning(f"No data files found matching: {file_pattern}")
        return []
    
    logger.info(f"Found {len(file_paths)} data files:")
    for i, path in enumerate(file_paths):
        file_size = os.path.getsize(path) / (1024 * 1024)  # MB
        logger.info(f"  [{i+1}] {path} ({file_size:.2f} MB)")
    
    return file_paths


def load_checkpoint(model, checkpoint_path, device, logger):
    """
    Load model from checkpoint.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        logger: Logger for logging
        
    Returns:
        Dictionary with checkpoint info
    """
    if not os.path.exists(checkpoint_path):
        logger.warning(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    logger.info(f"Loading model from {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load model weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("  Loaded model weights")
    else:
        model.load_state_dict(checkpoint)
        logger.info("  Loaded model weights (legacy format)")
    
    # Extract metadata
    info = {}
    if 'iteration' in checkpoint:
        info['iteration'] = checkpoint['iteration']
        logger.info(f"  Checkpoint iteration: {info['iteration']}")
    if 'best_win_rate' in checkpoint:
        info['best_win_rate'] = checkpoint['best_win_rate']
        logger.info(f"  Checkpoint best win rate: {info['best_win_rate']:.2%}")
    
    return info


def main():
    """Main training loop."""
    
    # Parse arguments
    args = parse_args()
    
    # Setup configuration
    config = TrainingConfig()
    
    # Override config with command line arguments
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.learning_rate is not None:
        config.LEARNING_RATE = args.learning_rate
    if args.log_interval is not None:
        config.LOG_INTERVAL = args.log_interval
    if args.eval_interval is not None:
        config.EVAL_INTERVAL = args.eval_interval
    if args.save_interval is not None:
        config.SAVE_INTERVAL = args.save_interval
    if args.device is not None:
        config.DEVICE = args.device
    
    # Setup logger
    logger = get_logger("train_from_data", config.LOG_DIR)
    logger.info("=" * 80)
    logger.info("Training from Pre-Generated Data")
    logger.info("=" * 80)
    
    # Determine evaluation setting
    enable_eval = args.eval and not args.no_eval
    
    # Determine number of iterations to run
    if args.iterations is not None:
        num_iterations_to_run = args.iterations
    else:
        num_iterations_to_run = config.NUM_EPOCHS
    
    # Log configuration
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Incremental mode: {args.incremental}")
    if args.incremental:
        logger.info(f"Data files per iteration: {args.data_per_iter}")
        logger.info(f"Cycle data: {args.cycle_data}")
    logger.info(f"Evaluation enabled: {enable_eval}")
    logger.info(f"Model: {config.NUM_RES_BLOCKS} ResBlocks, {config.NUM_FILTERS} filters")
    logger.info(f"Batch Size: {config.BATCH_SIZE}")
    logger.info(f"Learning Rate: {config.LEARNING_RATE}")
    logger.info(f"Mixed Precision: {config.USE_MIXED_PRECISION}")
    logger.info(f"Gradient Checkpointing: {config.USE_GRADIENT_CHECKPOINTING}")
    logger.info("")
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    
    # Set random seed
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    
    # Create model
    logger.info("Creating model...")
    model = JunqiResNet(
        num_channels=config.NUM_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_actions=config.NUM_ACTIONS
    )
    
    # Log model info
    num_params = model.get_num_parameters()
    model_size = model.get_model_size()
    logger.info(f"Model parameters: {num_params:,}")
    logger.info(f"Model size: {model_size:.2f} MB")
    logger.info("")
    
    # Load initial model if specified
    checkpoint_info = None
    if args.model_path:
        checkpoint_info = load_checkpoint(model, args.model_path, config.DEVICE, logger)
        if checkpoint_info:
            logger.info("")
    
    # Create state encoder
    encoder = StateEncoder()
    
    # Create replay buffer
    replay_buffer = ReplayBuffer(max_size=config.MAX_REPLAY_SIZE)
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = Trainer(model, config, logger, config.DEVICE)
    
    # Create evaluator (only if evaluation is enabled)
    if enable_eval:
        evaluator = Evaluator(model, encoder, config, config.DEVICE)
    
    # Load data files
    logger.info("Loading data files...")
    data_files = load_all_data_files(args.data_path, logger)
    
    if not data_files:
        logger.error("No data files found. Exiting.")
        return 1
    
    # Load all data at once if not incremental
    if not args.incremental:
        logger.info("")
        logger.info("Loading all data into replay buffer...")
        logger.info("")
        
        total_transitions = 0
        for file_path in data_files:
            transitions = load_data_file(file_path, logger)
            for trans in transitions:
                replay_buffer.push(trans)
            total_transitions += len(transitions)
        
        logger.info("")
        logger.info(f"Total transitions loaded: {total_transitions}")
        logger.info(f"Replay buffer size: {len(replay_buffer)}")
        
        # Get buffer statistics
        buffer_stats = replay_buffer.get_stats()
        logger.info(f"Buffer value mean: {buffer_stats['value_mean']:.4f}")
        logger.info(f"Buffer positive ratio: {buffer_stats['pos_value_ratio']:.2%}")
        logger.info(f"Buffer negative ratio: {buffer_stats['neg_value_ratio']:.2%}")
        logger.info("")
    
    # Training loop
    logger.info("Starting training loop...")
    logger.info("")
    
    best_win_rate = checkpoint_info.get('best_win_rate', 0.0) if checkpoint_info else 0.0
    start_iteration = checkpoint_info.get('iteration', 0) if checkpoint_info else 0
    
    # Calculate end iteration (iterations to run is incremental)
    end_iteration = start_iteration + num_iterations_to_run
    
    # Data file index for incremental training
    data_file_idx = 0
    
    for iteration in range(start_iteration, end_iteration):
        logger.info("=" * 80)
        logger.info(f"Iteration {iteration + 1} (training iteration {iteration + 1 - start_iteration}/{num_iterations_to_run})")
        logger.info("=" * 80)
        
        # ==================== Load Data (Incremental) ====================
        if args.incremental:
            logger.info(f"Phase 1: Loading data (iteration {iteration + 1})")
            
            # Load data files for this iteration
            files_loaded = 0
            transitions_added = 0
            
            while files_loaded < args.data_per_iter:
                # Check if we've exhausted all files
                if data_file_idx >= len(data_files):
                    if args.cycle_data:
                        data_file_idx = 0  # Start over
                        logger.info(f"  Cycling through data files (starting from beginning)")
                    else:
                        logger.info(f"  All data files loaded, reusing existing data")
                        break
                
                # Load the file
                file_path = data_files[data_file_idx]
                transitions = load_data_file(file_path, logger)
                
                for trans in transitions:
                    replay_buffer.push(trans)
                
                transitions_added += len(transitions)
                files_loaded += 1
                data_file_idx += 1
            
            logger.info(f"  Added {transitions_added} transitions from {files_loaded} files")
            logger.info(f"  Replay buffer size: {len(replay_buffer)}")
            
            # Get buffer statistics
            buffer_stats = replay_buffer.get_stats()
            logger.info(f"  Buffer value mean: {buffer_stats['value_mean']:.4f}")
            logger.info(f"  Buffer positive ratio: {buffer_stats['pos_value_ratio']:.2%}")
            logger.info(f"  Buffer negative ratio: {buffer_stats['neg_value_ratio']:.2%}")
            logger.info("")
        else:
            logger.info("Phase 1: Using pre-loaded data")
            logger.info(f"  Replay buffer size: {len(replay_buffer)}")
            logger.info("")
        
        # ==================== Training ====================
        logger.info(f"Phase 2: Training (updating model)")
        
        # Calculate number of batches
        if args.batches_per_iter:
            num_batches = args.batches_per_iter
        else:
            num_batches = max(100, len(replay_buffer) // config.BATCH_SIZE)
            num_batches = min(num_batches, 500)  # Cap at 500 batches per iteration
        
        logger.info(f"  Training for {num_batches} batches...")
        
        epoch_stats = trainer.train_epoch(replay_buffer, num_batches)
        
        logger.info("")
        logger.info(f"  Epoch Loss: {epoch_stats['epoch_loss']:.4f}")
        logger.info(f"  Value Loss: {epoch_stats['epoch_value_loss']:.4f}")
        logger.info(f"  Policy Loss: {epoch_stats['epoch_policy_loss']:.4f}")
        logger.info(f"  Loss Std: {epoch_stats['epoch_std_loss']:.4f}")
        logger.info("")
        
        # ==================== Evaluation ====================
        if enable_eval and (iteration + 1) % config.EVAL_INTERVAL == 0:
            logger.info("Phase 3: Evaluation (testing model performance)")
            logger.info(f"  Evaluating vs random policy ({config.EVAL_GAMES} games)...")
            
            eval_stats = evaluator.evaluate_vs_random(config.EVAL_GAMES)
            
            logger.info("")
            logger.info(f"  Wins: {eval_stats['wins']}")
            logger.info(f"  Losses: {eval_stats['losses']}")
            logger.info(f"  Draws: {eval_stats['draws']}")
            logger.info(f"  Win Rate: {eval_stats['win_rate']:.2%}")
            logger.info(f"  Draw Rate: {eval_stats['draw_rate']:.2%}")
            logger.info(f"  Loss Rate: {eval_stats['loss_rate']:.2%}")
            logger.info(f"  Average Turns: {eval_stats['avg_turns']:.1f}")
            
            # Check if new best model
            if eval_stats['win_rate'] > best_win_rate:
                best_win_rate = eval_stats['win_rate']
                logger.info(f"  *** NEW BEST MODEL! Win rate: {best_win_rate:.2%} ***")
                trainer.save_checkpoint(config.BEST_MODEL_PATH, is_best=True,
                                   iteration=iteration, best_win_rate=best_win_rate)
            
            logger.info("")
        
        # ==================== Save Checkpoint ====================
        if (iteration + 1) % config.SAVE_INTERVAL == 0:
            checkpoint_path = os.path.join(
                config.CHECKPOINT_DIR,
                f"checkpoint_from_data_iter_{iteration + 1}.pth"
            )
            trainer.save_checkpoint(checkpoint_path, iteration=iteration,
                               best_win_rate=best_win_rate)
            trainer.save_checkpoint(config.LATEST_MODEL_PATH, iteration=iteration,
                               best_win_rate=best_win_rate)
        
        logger.info("")
        logger.info(f"Iteration {iteration + 1} completed")
        logger.info("")
    
    # Final evaluation (only if enabled)
    logger.info("=" * 80)
    logger.info("Training completed!")
    logger.info("=" * 80)
    
    if enable_eval:
        logger.info("Running final evaluation...")
        eval_stats = evaluator.evaluate_vs_random(config.EVAL_GAMES * 2)
        
        logger.info("")
        logger.info("Final Results:")
        logger.info(f"  Win Rate: {eval_stats['win_rate']:.2%}")
        logger.info(f"  Average Turns: {eval_stats['avg_turns']:.1f}")
        logger.info("")
    
    # Save final model
    final_path = os.path.join(config.CHECKPOINT_DIR, "model_from_data_final.pth")
    trainer.save_checkpoint(final_path, iteration=end_iteration - 1,
                       best_win_rate=best_win_rate)
    
    logger.info("Training finished!")
    
    return 0


if __name__ == "__main__":
    try:
        exit(main())
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
        exit(1)
    except Exception as e:
        logger.error(f"\nTraining error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)