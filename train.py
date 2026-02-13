"""
Main training script for JunQi PPO.
"""

import os
import sys
import argparse
import torch
import numpy as np
from datetime import datetime

from utils.config import TrainingConfig
from utils.logger import get_logger
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from training.replay_buffer import ReplayBuffer
from training.self_play import SelfPlayWorker
from training.multiprocessing_self_play import MultiprocessingSelfPlay
from training.trainer import Trainer
from training.evaluator import Evaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train JunQi PPO model')
    
    # Training configuration
    parser.add_argument('--iterations', type=int, default=None,
                       help='Number of training iterations (default: config.NUM_EPOCHS)')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Batch size (default: config.BATCH_SIZE)')
    parser.add_argument('--learning-rate', type=float, default=None,
                       help='Learning rate (default: config.LEARNING_RATE)')
    
    # MCTS configuration
    parser.add_argument('--num-simulations', type=int, default=None,
                       help='Number of MCTS simulations (default: config.NUM_SIMULATIONS)')
    
    # Self-play configuration
    parser.add_argument('--num-workers', type=int, default=None,
                       help='Number of self-play workers (default: config.NUM_WORKERS)')
    parser.add_argument('--num-games', type=int, default=None,
                       help='Number of games per iteration (default: config.NUM_GAMES_PER_ITER)')
    parser.add_argument('--progress-interval', type=int, default=4,
                       help='Report self-play progress every N games (default: 4)')
    
    # Checkpoint/Resume
    parser.add_argument('--resume', action='store_true',
                       help='Resume training from latest checkpoint')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Load model from specific checkpoint path')
    
    # Device configuration
    parser.add_argument('--device', type=str, default=None,
                       choices=['cuda', 'cpu'],
                       help='Device to use (default: auto-detect)')
    
    # Logging
    parser.add_argument('--log-interval', type=int, default=None,
                       help='Log every N steps (default: config.LOG_INTERVAL)')
    parser.add_argument('--save-interval', type=int, default=None,
                       help='Save checkpoint every N iterations (default: config.SAVE_INTERVAL)')
    
    return parser.parse_args()


def load_checkpoint(model, checkpoint_path, device, logger):
    """
    Load model from checkpoint.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
        logger: Logger for logging
        
    Returns:
        Dictionary with checkpoint info (iteration, best_win_rate, etc.)
    """
    if not os.path.exists(checkpoint_path):
        logger.warning(f"Checkpoint not found: {checkpoint_path}")
        return None
    
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    
    # Load checkpoint (weights_only=False for PyTorch 2.6 compatibility)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load model weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("  Loaded model weights from checkpoint")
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
    if args.iterations is not None:
        config.NUM_EPOCHS = args.iterations
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.learning_rate is not None:
        config.LEARNING_RATE = args.learning_rate
    if args.num_simulations is not None:
        config.NUM_SIMULATIONS = args.num_simulations
    if args.num_workers is not None:
        config.NUM_WORKERS = args.num_workers
    if args.num_games is not None:
        config.NUM_GAMES_PER_ITER = args.num_games
    if args.log_interval is not None:
        config.LOG_INTERVAL = args.log_interval
    if args.save_interval is not None:
        config.SAVE_INTERVAL = args.save_interval
    if args.device is not None:
        config.DEVICE = args.device
    
    # Setup logger
    logger = get_logger("junqi_training", config.LOG_DIR)
    logger.info("=" * 80)
    logger.info("Starting JunQi PPO Training")
    logger.info("=" * 80)
    
    # Log configuration
    logger.info(f"Device: {config.DEVICE}")
    logger.info(f"Num GPUs: {config.NUM_GPUS}")
    logger.info(f"Model: {config.NUM_RES_BLOCKS} ResBlocks, {config.NUM_FILTERS} filters")
    logger.info(f"Batch Size: {config.BATCH_SIZE} (effective: {config.BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS})")
    logger.info(f"Learning Rate: {config.LEARNING_RATE}")
    logger.info(f"MCTS Simulations: {config.NUM_SIMULATIONS}")
    logger.info(f"Num Workers: {config.NUM_WORKERS}")
    logger.info(f"Num Games per Iter: {config.NUM_GAMES_PER_ITER}")
    logger.info(f"Mixed Precision: {config.USE_MIXED_PRECISION}")
    logger.info(f"Gradient Checkpointing: {config.USE_GRADIENT_CHECKPOINTING}")
    logger.info("")
    
    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    os.makedirs(config.DATA_DIR, exist_ok=True)
    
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
    
    # Load checkpoint if specified
    checkpoint_info = None
    if args.resume or args.checkpoint:
        checkpoint_path = config.LATEST_MODEL_PATH if args.resume else args.checkpoint
        checkpoint_info = load_checkpoint(model, checkpoint_path, config.DEVICE, logger)
        if checkpoint_info:
            logger.info("")
    
    # Create state encoder
    encoder = StateEncoder()
    
    # Create replay buffer
    replay_buffer = ReplayBuffer(max_size=config.MAX_REPLAY_SIZE)
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = Trainer(model, config, logger, config.DEVICE)
    
    # Create evaluator
    evaluator = Evaluator(model, encoder, config, config.DEVICE)
    
    # Create self-play worker
    logger.info("Creating self-play worker...")
    worker = SelfPlayWorker(model, encoder, config, config.DEVICE)
    
    # Training loop
    logger.info("Starting training loop...")
    logger.info("")
    
    best_win_rate = checkpoint_info.get('best_win_rate', 0.0) if checkpoint_info else 0.0
    start_iteration = checkpoint_info.get('iteration', 0) if checkpoint_info else 0
    
    # Progress callback function for self-play
    def self_play_progress(completed, total, elapsed, speed, eta, recent_stats):
        """Display self-play progress."""
        progress_pct = completed / total * 100
        eta_min = eta / 60
        
        logger.info(
            f"  Self-Play Progress: {completed}/{total} "
            f"({progress_pct:.1f}%) | "
            f"Speed: {speed:.2f} games/s | "
            f"ETA: {eta_min:.1f} min | "
            f"Wins: {recent_stats['wins']} "
            f"Losses: {recent_stats['losses']} "
            f"Draws: {recent_stats['draws']}"
        )
    
    for iteration in range(start_iteration, config.NUM_EPOCHS):
        logger.info("=" * 80)
        logger.info(f"Iteration {iteration + 1}/{config.NUM_EPOCHS}")
        logger.info("=" * 80)
        
        # ==================== Self-Play ====================
        logger.info("Phase 1: Self-Play (generating training data)")
        logger.info(f"  Playing {config.NUM_GAMES_PER_ITER} games...")
        logger.info(f"  Using {config.NUM_WORKERS} worker processes")
        logger.info(f"  Progress interval: {args.progress_interval} games")
        
        # Use multiprocessing self-play
        mp_worker = MultiprocessingSelfPlay(
            model=model,
            config=config,
            num_workers=config.NUM_WORKERS,
            device=config.DEVICE
        )
        
        # Play games with statistics and progress callback
        stats = mp_worker.play_games_with_stats(
            config.NUM_GAMES_PER_ITER,
            progress_interval=args.progress_interval,
            progress_callback=self_play_progress
        )
        
        # Save training data to disk
        data_filename = f"training_data_iter_{iteration + 1}.npz"
        data_path = os.path.join(config.DATA_DIR, data_filename)
        
        # Prepare data for saving
        states = np.array([trans.state for trans in stats['transitions']])
        policies = np.array([trans.action_probs for trans in stats['transitions']])
        values = np.array([trans.value for trans in stats['transitions']])
        
        # Save to disk (compressed)
        np.savez_compressed(
            data_path,
            states=states,
            policies=policies,
            values=values,
            num_games=stats['num_games'],
            total_turns=stats['total_turns'],
            wins=stats['wins'],
            losses=stats['losses'],
            draws=stats['draws']
        )
        logger.info(f"  Saved training data to {data_path}")
        logger.info(f"  Data size: {os.path.getsize(data_path) / (1024*1024):.2f} MB")
        
        # Add transitions to replay buffer
        logger.info(f"  Adding {len(stats['transitions'])} transitions to replay buffer")
        for trans in stats['transitions']:
            replay_buffer.push(trans)
        
        # Log statistics
        logger.info(f"  Total turns: {stats['total_turns']}")
        logger.info(f"  Average turns per game: {stats['avg_turns']:.1f}")
        logger.info(f"  Red moves: {stats['total_red_moves']}")
        logger.info(f"  Black moves: {stats['total_black_moves']}")
        logger.info(f"  Wins: {stats['wins']} | Losses: {stats['losses']} | Draws: {stats['draws']}")
        
        # Get buffer statistics
        buffer_stats = replay_buffer.get_stats()
        logger.info(f"  Buffer size: {buffer_stats['size']}")
        logger.info(f"  Buffer value mean: {buffer_stats['value_mean']:.4f}")
        logger.info(f"  Buffer positive ratio: {buffer_stats['pos_value_ratio']:.2%}")
        logger.info(f"  Buffer negative ratio: {buffer_stats['neg_value_ratio']:.2%}")
        logger.info("")
        
        # ==================== Training ====================
        logger.info("Phase 2: Training (updating model)")
        
        # Calculate number of batches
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
        if (iteration + 1) % config.EVAL_INTERVAL == 0:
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
                f"checkpoint_iter_{iteration + 1}.pth"
            )
            trainer.save_checkpoint(checkpoint_path, iteration=iteration, 
                               best_win_rate=best_win_rate)
            trainer.save_checkpoint(config.LATEST_MODEL_PATH, iteration=iteration,
                               best_win_rate=best_win_rate)
        
        logger.info("")
        logger.info(f"Iteration {iteration + 1} completed")
        logger.info("")
    
    # Final evaluation
    logger.info("=" * 80)
    logger.info("Training completed!")
    logger.info("=" * 80)
    
    # Final evaluation
    logger.info("Running final evaluation...")
    eval_stats = evaluator.evaluate_vs_random(config.EVAL_GAMES * 2)
    
    logger.info("")
    logger.info("Final Results:")
    logger.info(f"  Win Rate: {eval_stats['win_rate']:.2%}")
    logger.info(f"  Average Turns: {eval_stats['avg_turns']:.1f}")
    logger.info("")
    
    # Save final model
    final_path = os.path.join(config.CHECKPOINT_DIR, "final_model.pth")
    trainer.save_checkpoint(final_path, iteration=config.NUM_EPOCHS - 1,
                       best_win_rate=best_win_rate)
    
    logger.info("Training finished!")


if __name__ == "__main__":
    main()