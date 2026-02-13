"""
Arena command-line interface for comparing two checkpoints.
Run this script to compare the strength of two model checkpoints.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from training.arena import run_arena


def main():
    """Main entry point for arena battles."""
    parser = argparse.ArgumentParser(
        description='Arena: Compare two JunQi model checkpoints',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare two checkpoints with default settings
  python arena.py --model1 checkpoints/best_model.pth --model2 checkpoints/latest_model.pth
  
  # Run with more games for better statistical significance
  python arena.py --model1 checkpoints/best_model.pth --model2 checkpoints/latest_model.pth --games 50
  
  # Run on CPU if GPU is not available
  python arena.py --model1 model1.pth --model2 model2.pth --device cpu
  
  # Don't save results to file
  python arena.py --model1 model1.pth --model2 model2.pth --no-save
        """
    )
    
    parser.add_argument(
        '--model1', '-m1',
        type=str,
        required=True,
        help='Path to first model checkpoint (Model 1)'
    )
    
    parser.add_argument(
        '--model2', '-m2',
        type=str,
        required=True,
        help='Path to second model checkpoint (Model 2)'
    )
    
    parser.add_argument(
        '--games', '-g',
        type=int,
        default=20,
        help='Number of games to play (default: 20)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run on (default: cuda)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to file'
    )
    
    parser.add_argument(
        '--results-dir',
        type=str,
        default='arena_results',
        help='Directory to save results (default: arena_results)'
    )
    
    parser.add_argument(
        '--max-turns',
        type=int,
        default=500,
        help='Maximum turns per game (default: 500)'
    )
    
    args = parser.parse_args()
    
    # Validate checkpoint paths
    if not Path(args.model1).exists():
        print(f"Error: Model 1 checkpoint not found: {args.model1}")
        sys.exit(1)
    
    if not Path(args.model2).exists():
        print(f"Error: Model 2 checkpoint not found: {args.model2}")
        sys.exit(1)
    
    # Print configuration
    print("=" * 70)
    print("ARENA: CHECKPOINT BATTLE")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Model 1: {args.model1}")
    print(f"  Model 2: {args.model2}")
    print(f"  Games: {args.games}")
    print(f"  Device: {args.device}")
    print(f"  Max Turns: {args.max_turns}")
    print(f"  Save Results: {'Yes' if not args.no_save else 'No'}")
    print(f"  Results Dir: {args.results_dir}")
    print("\n" + "=" * 70 + "\n")
    
    # Run arena battle
    try:
        stats = run_arena(
            model1_path=args.model1,
            model2_path=args.model2,
            num_games=args.games,
            device=args.device,
            save_results=not args.no_save,
            results_dir=args.results_dir
        )
        
        # Print summary
        print("\n" + "=" * 70)
        print("BATTLE SUMMARY")
        print("=" * 70)
        print(f"\nWinner: {stats['winner']}")
        print(f"\nModel 1: {stats['model1_wins']}/{stats['total_games']} wins ({stats['model1_win_rate']:.1%})")
        print(f"Model 2: {stats['model2_wins']}/{stats['total_games']} wins ({stats['model2_win_rate']:.1%})")
        print(f"Draws: {stats['draws']}/{stats['total_games']} ({stats['draw_rate']:.1%})")
        print(f"\nAverage Turns: {stats['avg_turns']:.1f}")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError during arena battle: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()