"""
Generate training data using Heuristic Bot.
Supports both single-process and multi-process modes.
"""

import os
import sys
import argparse
from datetime import datetime

from training.heuristic_data_generator import (
    HeuristicDataGenerator,
    create_balanced_generator,
    create_aggressive_generator,
    create_cautious_generator,
    create_fast_generator
)
from training.multiprocessing_heuristic_generator import (
    MultiprocessingHeuristicDataGenerator,
    create_balanced_multiprocess_generator,
    create_aggressive_multiprocess_generator,
    create_cautious_multiprocess_generator,
    create_fast_multiprocess_generator
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate training data using Heuristic Bot'
    )
    
    # Data generation configuration
    parser.add_argument('--num-games', type=int, required=True,
                       help='Number of games to generate')
    parser.add_argument('--output-path', type=str, required=True,
                       help='Output path for generated data (supports format placeholders)')
    
    # Heuristic Bot configuration
    parser.add_argument('--heuristic-type', type=str, default='aggressive',
                       choices=['balanced', 'aggressive', 'cautious', 'fast'],
                       help='Type of heuristic bot (default: aggressive)')
    parser.add_argument('--num-simulations', type=int, default=25,
                       help='Number of MCTS simulations (default: 25 for aggressive)')
    
    # Multiprocessing configuration
    parser.add_argument('--num-workers', type=int, default=None,
                       help='Number of worker processes (default: auto-detect if --multiprocess is set, 1 otherwise)')
    parser.add_argument('--multiprocess', action='store_true',
                       help='Enable multiprocessing (faster, uses multiple CPU cores)')
    
    # Progress reporting
    parser.add_argument('--progress-interval', type=int, default=10,
                       help='Report progress every N games (default: 10)')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed progress information')
    
    return parser.parse_args()


def create_generator(heuristic_type, num_simulations, num_workers, use_multiprocess):
    """
    Create appropriate generator based on configuration.
    
    Args:
        heuristic_type: Type of heuristic bot
        num_simulations: Number of MCTS simulations
        num_workers: Number of worker processes (for multiprocessing)
        use_multiprocess: Whether to use multiprocessing
        
    Returns:
        Generator instance
    """
    if not use_multiprocess or num_workers == 1:
        # Single-process mode
        if heuristic_type == 'balanced':
            return create_balanced_generator(num_simulations=num_simulations)
        elif heuristic_type == 'aggressive':
            return create_aggressive_generator(num_simulations=num_simulations)
        elif heuristic_type == 'cautious':
            return create_cautious_generator(num_simulations=num_simulations)
        elif heuristic_type == 'fast':
            return create_fast_generator(num_simulations=num_simulations)
        else:
            raise ValueError(f"Unknown heuristic type: {heuristic_type}")
    else:
        # Multi-process mode
        if heuristic_type == 'balanced':
            return create_balanced_multiprocess_generator(num_workers=num_workers,
                                                     num_simulations=num_simulations)
        elif heuristic_type == 'aggressive':
            return create_aggressive_multiprocess_generator(num_workers=num_workers,
                                                       num_simulations=num_simulations)
        elif heuristic_type == 'cautious':
            return create_cautious_multiprocess_generator(num_workers=num_workers,
                                                      num_simulations=num_simulations)
        elif heuristic_type == 'fast':
            return create_fast_multiprocess_generator(num_workers=num_workers,
                                                 num_simulations=num_simulations)
        else:
            raise ValueError(f"Unknown heuristic type: {heuristic_type}")


def generate_single_batch(num_games, output_path, heuristic_type, 
                     num_simulations, num_workers, use_multiprocess,
                     progress_interval, verbose):
    """
    Generate a single batch of data.
    
    Args:
        num_games: Number of games to generate
        output_path: Output path for data file
        heuristic_type: Type of heuristic bot
        num_simulations: Number of MCTS simulations
        num_workers: Number of worker processes
        use_multiprocess: Whether to use multiprocessing
        progress_interval: Progress reporting interval
        verbose: Show detailed progress
        
    Returns:
        Statistics dictionary
    """
    # Create generator
    generator = create_generator(heuristic_type, num_simulations, num_workers, use_multiprocess)
    
    # Progress callback
    def progress_callback(completed, total, elapsed, speed, eta, recent_stats):
        if verbose:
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
        else:
            print(
                f"Progress: {completed}/{total} games "
                f"({completed/total*100:.1f}%) | "
                f"Speed: {speed:.2f} games/s"
            )
    
    # Generate data
    stats = generator.play_games_and_save(
        num_games=num_games,
        output_path=output_path,
        progress_interval=progress_interval,
        progress_callback=progress_callback
    )
    
    return stats


def generate_multiple_batches(num_games, games_per_batch, output_pattern,
                         heuristic_type, num_simulations, num_workers, use_multiprocess,
                         progress_interval, verbose):
    """
    Generate multiple batches of data.
    
    Args:
        num_games: Total number of games to generate
        games_per_batch: Games per batch file
        output_pattern: Output path pattern (supports {batch} placeholder)
        heuristic_type: Type of heuristic bot
        num_simulations: Number of MCTS simulations
        num_workers: Number of worker processes
        use_multiprocess: Whether to use multiprocessing
        progress_interval: Progress reporting interval
        verbose: Show detailed progress
    """
    # Calculate number of batches
    num_batches = (num_games + games_per_batch - 1) // games_per_batch
    
    print(f"\nGenerating {num_games} games in {num_batches} batches")
    print(f"Games per batch: {games_per_batch}")
    print(f"Heuristic type: {heuristic_type}")
    print(f"Simulations: {num_simulations}")
    if use_multiprocess:
        print(f"Multiprocessing: YES ({num_workers} workers)")
    else:
        print(f"Multiprocessing: NO")
    print("=" * 80 + "\n")
    
    all_stats = {
        'num_games': 0,
        'total_turns': 0,
        'wins': 0,
        'losses': 0,
        'draws': 0
    }
    
    # Generate each batch
    for batch_idx in range(num_batches):
        # Calculate games in this batch
        games_in_batch = min(games_per_batch, num_games - all_stats['num_games'])
        
        # Generate output path
        output_path = output_pattern.format(batch=batch_idx + 1)
        
        print(f"\nBatch {batch_idx + 1}/{num_batches}")
        print("-" * 80)
        
        # Generate batch
        batch_stats = generate_single_batch(
            num_games=games_in_batch,
            output_path=output_path,
            heuristic_type=heuristic_type,
            num_simulations=num_simulations,
            num_workers=num_workers,
            use_multiprocess=use_multiprocess,
            progress_interval=progress_interval,
            verbose=verbose
        )
        
        # Accumulate statistics
        all_stats['num_games'] += batch_stats['num_games']
        all_stats['total_turns'] += batch_stats['total_turns']
        all_stats['wins'] += batch_stats['wins']
        all_stats['losses'] += batch_stats['losses']
        all_stats['draws'] += batch_stats['draws']
        
        print(f"\nBatch {batch_idx + 1} completed")
        print(f"  Games: {batch_stats['num_games']}")
        print(f"  Turns: {batch_stats['total_turns']}")
        print(f"  Wins: {batch_stats['wins']}, Losses: {batch_stats['losses']}, Draws: {batch_stats['draws']}")
    
    # Print summary
    print("\n" + "=" * 80)
    print("GENERATION SUMMARY")
    print("=" * 80)
    print(f"Total games: {all_stats['num_games']}")
    print(f"Total turns: {all_stats['total_turns']}")
    print(f"Avg turns per game: {all_stats['total_turns'] / all_stats['num_games']:.1f}")
    print(f"Wins: {all_stats['wins']} ({all_stats['wins']/all_stats['num_games']:.2%})")
    print(f"Losses: {all_stats['losses']} ({all_stats['losses']/all_stats['num_games']:.2%})")
    print(f"Draws: {all_stats['draws']} ({all_stats['draws']/all_stats['num_games']:.2%})")
    print("=" * 80 + "\n")
    
    return all_stats


def main():
    """Main function."""
    
    # Parse arguments
    args = parse_args()
    
    # Determine number of workers
    if args.multiprocess:
        if args.num_workers is None:
            # Auto-detect CPU count
            args.num_workers = os.cpu_count() or 4
        num_workers = args.num_workers
        use_multiprocess = True
    else:
        # Single-process mode
        num_workers = 1
        use_multiprocess = False
    
    # Print configuration
    print("=" * 80)
    print("HEURISTIC DATA GENERATOR")
    print("=" * 80)
    print(f"Number of games: {args.num_games}")
    print(f"Output path: {args.output_path}")
    print(f"Heuristic type: {args.heuristic_type}")
    print(f"Simulations: {args.num_simulations}")
    print(f"Multiprocessing: {use_multiprocess}")
    if use_multiprocess:
        print(f"Number of workers: {num_workers}")
        print(f"CPU cores detected: {os.cpu_count()}")
    print(f"Progress interval: {args.progress_interval}")
    print(f"Verbose: {args.verbose}")
    print("=" * 80 + "\n")
    
    # Check if output path contains batch placeholder
    is_batch_mode = '{batch}' in args.output_path
    
    if is_batch_mode:
        # Batch mode: generate multiple files
        # Parse games per batch from filename or use default
        import re
        batch_match = re.search(r'batch_\d+.*?(\d+)', args.output_path)
        if batch_match:
            games_per_batch = int(batch_match.group(1))
        else:
            games_per_batch = 100  # Default
        
        stats = generate_multiple_batches(
            num_games=args.num_games,
            games_per_batch=games_per_batch,
            output_pattern=args.output_path,
            heuristic_type=args.heuristic_type,
            num_simulations=args.num_simulations,
            num_workers=num_workers,
            use_multiprocess=use_multiprocess,
            progress_interval=args.progress_interval,
            verbose=args.verbose
        )
    else:
        # Single file mode
        stats = generate_single_batch(
            num_games=args.num_games,
            output_path=args.output_path,
            heuristic_type=args.heuristic_type,
            num_simulations=args.num_simulations,
            num_workers=num_workers,
            use_multiprocess=use_multiprocess,
            progress_interval=args.progress_interval,
            verbose=args.verbose
        )
        
        # Print summary
        print("\n" + "=" * 80)
        print("GENERATION SUMMARY")
        print("=" * 80)
        print(f"Total games: {stats['num_games']}")
        print(f"Total turns: {stats['total_turns']}")
        print(f"Avg turns per game: {stats['avg_turns']:.1f}")
        print(f"Wins: {stats['wins']} ({stats['wins']/stats['num_games']:.2%})")
        print(f"Losses: {stats['losses']} ({stats['losses']/stats['num_games']:.2%})")
        print(f"Draws: {stats['draws']} ({stats['draws']/stats['num_games']:.2%})")
        print("=" * 80 + "\n")
    
    return 0


if __name__ == "__main__":
    try:
        exit(main())
    except KeyboardInterrupt:
        print("\n\nGeneration interrupted by user")
        exit(1)
    except Exception as e:
        print(f"\n\nGeneration error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)