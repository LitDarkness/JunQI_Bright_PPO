"""
Evaluation script for trained models.
"""

import os
import sys
import torch
import argparse

from utils.config import TrainingConfig
from utils.logger import get_logger
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from training.evaluator import Evaluator


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate trained JunQi model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--num_games', type=int, default=100,
                       help='Number of evaluation games')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on (cuda/cpu)')
    parser.add_argument('--output', type=str, default='evaluation_results.txt',
                       help='Output file for results')
    
    args = parser.parse_args()
    
    # Setup configuration
    config = TrainingConfig()
    config.DEVICE = args.device
    
    # Setup logger
    logger = get_logger("evaluation", "logs")
    
    print("=" * 80)
    print("JUNQI MODEL EVALUATION")
    print("=" * 80)
    print()
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {config.DEVICE}")
    print(f"Number of games: {args.num_games}")
    print(f"Output file: {args.output}")
    print()
    
    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return False
    
    print("Loading model...")
    checkpoint = torch.load(args.checkpoint, map_location=config.DEVICE)
    
    # Create model
    model = JunqiResNet(
        num_channels=config.NUM_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_actions=config.NUM_ACTIONS
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.to(config.DEVICE)
    
    print(f"  ✓ Model loaded from epoch {checkpoint['epoch']}")
    print(f"    Parameters: {model.get_num_parameters():,}")
    print(f"    Size: {model.get_model_size():.2f} MB")
    print()
    
    # Create encoder and evaluator
    encoder = StateEncoder()
    evaluator = Evaluator(model, encoder, config, config.DEVICE)
    
    # Run evaluation
    print("Running evaluation...")
    print()
    
    eval_stats = evaluator.evaluate_vs_random(args.num_games)
    
    print()
    print("=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print()
    print(f"Total Games: {eval_stats['total_games']}")
    print(f"Wins: {eval_stats['wins']}")
    print(f"Losses: {eval_stats['losses']}")
    print(f"Draws: {eval_stats['draws']}")
    print()
    print(f"Win Rate: {eval_stats['win_rate']:.2%}")
    print(f"Loss Rate: {eval_stats['loss_rate']:.2%}")
    print(f"Draw Rate: {eval_stats['draw_rate']:.2%}")
    print()
    print(f"Average Turns: {eval_stats['avg_turns']:.1f}")
    print()
    
    # Save results to file
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    
    with open(args.output, 'w') as f:
        f.write("JunQi Model Evaluation Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Device: {config.DEVICE}\n")
        f.write(f"Date: {checkpoint.get('date', 'Unknown')}\n\n")
        
        f.write("Results:\n")
        f.write(f"  Total Games: {eval_stats['total_games']}\n")
        f.write(f"  Wins: {eval_stats['wins']}\n")
        f.write(f"  Losses: {eval_stats['losses']}\n")
        f.write(f"  Draws: {eval_stats['draws']}\n\n")
        
        f.write("Rates:\n")
        f.write(f"  Win Rate: {eval_stats['win_rate']:.4f}\n")
        f.write(f"  Loss Rate: {eval_stats['loss_rate']:.4f}\n")
        f.write(f"  Draw Rate: {eval_stats['draw_rate']:.4f}\n\n")
        
        f.write(f"Average Turns: {eval_stats['avg_turns']:.2f}\n")
    
    print(f"Results saved to: {args.output}")
    print()
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)