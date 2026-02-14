"""
Heuristic Data Generator - Wrapper for HeuristicSelfPlayWorker.
Aligns interface with MultiprocessingSelfPlay for train.py compatibility.
"""

import numpy as np
from typing import Dict, Callable
import time

from training.heuristic_self_play import HeuristicSelfPlayWorker
from training.replay_buffer import Transition


class HeuristicDataGenerator:
    """
    Data generator using Heuristic Bot.
    Interface aligned with MultiprocessingSelfPlay for train.py compatibility.
    """
    
    def __init__(self, 
                 num_simulations: int = 250,
                 heuristic_type: str = 'aggressive'):
        """
        Initialize Heuristic data generator.
        
        Args:
            num_simulations: Number of MCTS simulations per move (default: 250 for aggressive)
            heuristic_type: Type of heuristic bot (balanced/aggressive/cautious/fast)
                          Default: 'aggressive' to reduce draw rate
        """
        self.num_simulations = num_simulations
        self.heuristic_type = heuristic_type
        
        # Create HeuristicSelfPlayWorker
        self.worker = HeuristicSelfPlayWorker(num_simulations=num_simulations)
        
        print(f"HeuristicDataGenerator initialized")
        print(f"  Heuristic type: {heuristic_type}")
        print(f"  Simulations: {num_simulations}")
    
    def play_games(self, num_games: int):
        """
        Play multiple games and return all transitions.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            List of all transitions
        """
        transitions, stats = self.worker.play_games(num_games, verbose=False)
        return transitions
    
    def play_games_with_stats(self, 
                           num_games: int,
                           progress_interval: int = 4,
                           progress_callback: Callable = None) -> Dict:
        """
        Play games and return statistics (interface aligned with MultiprocessingSelfPlay).
        
        Args:
            num_games: Number of games to play
            progress_interval: Report progress every N games
            progress_callback: Callback function for progress updates
                Signature: callback(completed, total, elapsed, speed, eta, recent_stats)
            
        Returns:
            Dictionary with statistics (format matches MultiprocessingSelfPlay)
        """
        import concurrent.futures
        
        all_transitions = []
        total_turns = 0
        total_red_moves = 0
        total_black_moves = 0
        wins = 0      # Red wins (not red_wins!)
        losses = 0     # Black wins (not black_wins!)
        draws = 0
        completed = 0
        
        start_time = time.time()
        
        # Play games sequentially (single process)
        for game_idx in range(num_games):
            # Play single game
            game_transitions, game_stats = self.worker.play_game()
            
            # Collect data
            all_transitions.extend(game_transitions)
            total_turns += game_stats['turns']
            total_red_moves += game_stats['red_moves']
            total_black_moves += game_stats['black_moves']
            
            # Map HeuristicSelfPlayWorker stats to MultiprocessingSelfPlay format
            # HeuristicSelfPlayWorker uses 'red_wins'/'black_wins'
            # MultiprocessingSelfPlay expects 'wins'/'losses'
            if game_stats['winner'] == 1:
                wins += 1  # Red wins
            elif game_stats['winner'] == -1:
                losses += 1  # Black wins
            else:
                draws += 1  # Draw
            
            completed += 1
            
            # Report progress
            if progress_callback and (completed % progress_interval == 0 or completed == num_games):
                elapsed = time.time() - start_time
                speed = completed / elapsed if elapsed > 0 else 0
                eta = (num_games - completed) / speed if speed > 0 else 0
                
                recent_stats = {
                    'wins': wins,
                    'losses': losses,
                    'draws': draws,
                    'avg_turns': total_turns / completed if completed > 0 else 0
                }
                
                progress_callback(
                    completed=completed,
                    total=num_games,
                    elapsed=elapsed,
                    speed=speed,
                    eta=eta,
                    recent_stats=recent_stats
                )
        
        return {
            'transitions': all_transitions,
            'total_turns': total_turns,
            'avg_turns': total_turns / num_games if num_games > 0 else 0,
            'total_red_moves': total_red_moves,
            'total_black_moves': total_black_moves,
            'wins': wins,      # Red wins (aligned with MultiprocessingSelfPlay)
            'losses': losses,    # Black wins (aligned with MultiprocessingSelfPlay)
            'draws': draws,
            'num_games': num_games
        }
    
    def save_data(self, output_path: str, stats: Dict):
        """
        Save training data to disk.
        
        Args:
            output_path: Path to save data
            stats: Statistics dictionary from play_games_with_stats
        """
        import os
        
        # Prepare data arrays
        states = np.array([t.state for t in stats['transitions']])
        policies = np.array([t.action_probs for t in stats['transitions']])
        values = np.array([t.value for t in stats['transitions']])
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save in train.py format
        np.savez_compressed(
            output_path,
            states=states,
            policies=policies,
            values=values,
            num_games=stats['num_games'],
            total_turns=stats['total_turns'],
            wins=stats['wins'],
            losses=stats['losses'],
            draws=stats['draws']
        )
        
        print(f"  Saved training data to {output_path}")
        print(f"  Data size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
        print(f"  Transitions: {len(stats['transitions'])}")
        print(f"  States shape: {states.shape}")
        print(f"  Policies shape: {policies.shape}")
        print(f"  Values shape: {values.shape}")
        
        # Value statistics
        print(f"  Value stats: mean={values.mean():.4f}, std={values.std():.4f}")
        print(f"  Value distribution:")
        print(f"    Positive (>0): {np.sum(values > 0)} ({np.mean(values > 0):.2%})")
        print(f"    Negative (<0): {np.sum(values < 0)} ({np.mean(values < 0):.2%})")
        print(f"    Zero (==0): {np.sum(values == 0)} ({np.mean(values == 0):.2%})")
        print(f"    Draw penalty (-0.2): {np.sum(values == -0.2)} ({np.mean(values == -0.2):.2%})")
    
    def play_games_and_save(self, 
                        num_games: int,
                        output_path: str,
                        progress_interval: int = 4,
                        progress_callback: Callable = None) -> Dict:
        """
        Play games and save data to disk.
        
        Args:
            num_games: Number of games to play
            output_path: Path to save data
            progress_interval: Report progress every N games
            progress_callback: Callback function for progress updates
            
        Returns:
            Dictionary with statistics
        """
        # Play games with stats
        stats = self.play_games_with_stats(
            num_games=num_games,
            progress_interval=progress_interval,
            progress_callback=progress_callback
        )
        
        # Save data
        self.save_data(output_path, stats)
        
        return stats


# Convenience functions for creating generators with different configurations

def create_balanced_generator(num_simulations: int = 200) -> HeuristicDataGenerator:
    """
    Create a balanced Heuristic data generator.
    
    Args:
        num_simulations: Number of MCTS simulations
        
    Returns:
        HeuristicDataGenerator configured for balanced play
    """
    return HeuristicDataGenerator(
        num_simulations=num_simulations,
        heuristic_type='balanced'
    )


def create_aggressive_generator(num_simulations: int = 250) -> HeuristicDataGenerator:
    """
    Create an aggressive Heuristic data generator.
    
    Args:
        num_simulations: Number of MCTS simulations
        
    Returns:
        HeuristicDataGenerator configured for aggressive play
    """
    return HeuristicDataGenerator(
        num_simulations=num_simulations,
        heuristic_type='aggressive'
    )


def create_cautious_generator(num_simulations: int = 150) -> HeuristicDataGenerator:
    """
    Create a cautious Heuristic data generator.
    
    Args:
        num_simulations: Number of MCTS simulations
        
    Returns:
        HeuristicDataGenerator configured for cautious play
    """
    return HeuristicDataGenerator(
        num_simulations=num_simulations,
        heuristic_type='cautious'
    )


def create_fast_generator(num_simulations: int = 50) -> HeuristicDataGenerator:
    """
    Create a fast Heuristic data generator.
    
    Args:
        num_simulations: Number of MCTS simulations
        
    Returns:
        HeuristicDataGenerator configured for fast play
    """
    return HeuristicDataGenerator(
        num_simulations=num_simulations,
        heuristic_type='fast'
    )