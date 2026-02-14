"""
Multiprocessing Heuristic Data Generator.
Parallel game generation using Heuristic Bot.
"""

import os
import numpy as np
from typing import Dict, List, Callable
import time
import concurrent.futures

from training.heuristic_self_play import HeuristicSelfPlayWorker
from training.replay_buffer import Transition


def play_heuristic_game_worker(game_idx: int,
                               num_simulations: int,
                               heuristic_type: str) -> Dict:
    """
    Play a single game using Heuristic Bot in a worker process.
    
    Args:
        game_idx: Game index
        num_simulations: Number of MCTS simulations
        heuristic_type: Type of heuristic bot
        
    Returns:
        Dictionary with game statistics
    """
    try:
        # Create HeuristicSelfPlayWorker
        worker = HeuristicSelfPlayWorker(num_simulations=num_simulations)
        
        # Play game
        transitions, stats = worker.play_game()
        
        # Debug: Log game ending type
        game_end_type = "unknown"
        if stats['winner'] == 1:
            game_end_type = "RED_WIN"
        elif stats['winner'] == -1:
            game_end_type = "BLACK_WIN"
        else:
            game_end_type = "DRAW"
        
        print(f"  [GAME {game_idx}] {game_end_type} | "
              f"Winner: {stats['winner']} | Turns: {stats['turns']} | "
              f"Red moves: {stats['red_moves']} | Black moves: {stats['black_moves']}")
        
        return {
            'game_idx': game_idx,
            'transitions': transitions,
            'turns': stats['turns'],
            'red_moves': stats['red_moves'],
            'black_moves': stats['black_moves'],
            'winner': stats['winner'],
            'num_transitions': len(transitions)
        }
    
    except Exception as e:
        # Return error information
        return {
            'game_idx': game_idx,
            'error': str(e),
            'transitions': [],
            'turns': 0,
            'red_moves': 0,
            'black_moves': 0,
            'winner': 0,
            'num_transitions': 0
        }


class MultiprocessingHeuristicDataGenerator:
    """
    Multiprocessing Heuristic data generator.
    Uses multiple processes to generate games in parallel.
    """
    
    def __init__(self,
                 num_workers: int,
                 num_simulations: int = 25,
                 heuristic_type: str = 'aggressive'):
        """
        Initialize multiprocessing Heuristic data generator.
        
        Args:
            num_workers: Number of worker processes
            num_simulations: Number of MCTS simulations per move
            heuristic_type: Type of heuristic bot (balanced/aggressive/cautious/fast)
        """
        self.num_workers = num_workers
        self.num_simulations = num_simulations
        self.heuristic_type = heuristic_type
        
        print(f"MultiprocessingHeuristicDataGenerator initialized")
        print(f"  Num workers: {num_workers}")
        print(f"  Heuristic type: {heuristic_type}")
        print(f"  Simulations: {num_simulations}")
    
    def play_games(self, num_games: int) -> List[Transition]:
        """
        Play multiple games in parallel.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            List of all transitions
        """
        if self.num_workers == 1:
            # Single process mode
            return self._play_games_single_process(num_games)
        else:
            # Multi-process mode
            return self._play_games_multiprocess(num_games)
    
    def _play_games_single_process(self, num_games: int) -> List[Transition]:
        """Play games in single process mode."""
        worker = HeuristicSelfPlayWorker(num_simulations=self.num_simulations)
        transitions, _ = worker.play_games(num_games)
        return transitions
    
    def _play_games_multiprocess(self, num_games: int) -> List[Transition]:
        """Play games using multiprocessing."""
        all_transitions = []
        
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.num_workers
        ) as executor:
            # Submit all games
            futures = []
            for game_idx in range(num_games):
                future = executor.submit(
                    play_heuristic_game_worker,
                    game_idx=game_idx,
                    num_simulations=self.num_simulations,
                    heuristic_type=self.heuristic_type
                )
                futures.append(future)
            
            # Collect results as they complete
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                
                # Check for errors
                if 'error' in result:
                    print(f"Game {result['game_idx']} failed: {result['error']}")
                    continue
                
                # Add transitions
                all_transitions.extend(result['transitions'])
        
        return all_transitions
    
    def play_games_with_stats(self,
                            num_games: int,
                            progress_interval: int = 4,
                            progress_callback: Callable = None) -> Dict:
        """
        Play games and return statistics.
        
        Args:
            num_games: Number of games to play
            progress_interval: Report progress every N games
            progress_callback: Callback function for progress updates
                Signature: callback(completed, total, elapsed, speed, eta, recent_stats)
            
        Returns:
            Dictionary with statistics (format matches MultiprocessingSelfPlay)
        """
        all_transitions = []
        total_turns = 0
        total_red_moves = 0
        total_black_moves = 0
        wins = 0
        losses = 0
        draws = 0
        completed = 0
        
        start_time = time.time()
        
        # Use ProcessPoolExecutor
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.num_workers
        ) as executor:
            # Submit all games
            futures = []
            for game_idx in range(num_games):
                future = executor.submit(
                    play_heuristic_game_worker,
                    game_idx=game_idx,
                    num_simulations=self.num_simulations,
                    heuristic_type=self.heuristic_type
                )
                futures.append(future)
            
            # Collect results
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                
                # Check for errors
                if 'error' in result:
                    print(f"Game {result['game_idx']} failed: {result['error']}")
                    completed += 1
                    continue
                
                # Collect statistics
                all_transitions.extend(result['transitions'])
                total_turns += result['turns']
                total_red_moves += result['red_moves']
                total_black_moves += result['black_moves']
                
                if result['winner'] == 1:
                    wins += 1
                elif result['winner'] == -1:
                    losses += 1
                else:
                    draws += 1
                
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
            'wins': wins,
            'losses': losses,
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

def create_balanced_multiprocess_generator(num_workers: int,
                                         num_simulations: int = 200) -> MultiprocessingHeuristicDataGenerator:
    """
    Create a balanced multiprocess Heuristic data generator.
    
    Args:
        num_workers: Number of worker processes
        num_simulations: Number of MCTS simulations
        
    Returns:
        MultiprocessingHeuristicDataGenerator configured for balanced play
    """
    return MultiprocessingHeuristicDataGenerator(
        num_workers=num_workers,
        num_simulations=num_simulations,
        heuristic_type='balanced'
    )


def create_aggressive_multiprocess_generator(num_workers: int,
                                         num_simulations: int = 250) -> MultiprocessingHeuristicDataGenerator:
    """
    Create an aggressive multiprocess Heuristic data generator.
    
    Args:
        num_workers: Number of worker processes
        num_simulations: Number of MCTS simulations
        
    Returns:
        MultiprocessingHeuristicDataGenerator configured for aggressive play
    """
    return MultiprocessingHeuristicDataGenerator(
        num_workers=num_workers,
        num_simulations=num_simulations,
        heuristic_type='aggressive'
    )


def create_cautious_multiprocess_generator(num_workers: int,
                                        num_simulations: int = 150) -> MultiprocessingHeuristicDataGenerator:
    """
    Create a cautious multiprocess Heuristic data generator.
    
    Args:
        num_workers: Number of worker processes
        num_simulations: Number of MCTS simulations
        
    Returns:
        MultiprocessingHeuristicDataGenerator configured for cautious play
    """
    return MultiprocessingHeuristicDataGenerator(
        num_workers=num_workers,
        num_simulations=num_simulations,
        heuristic_type='cautious'
    )


def create_fast_multiprocess_generator(num_workers: int,
                                    num_simulations: int = 50) -> MultiprocessingHeuristicDataGenerator:
    """
    Create a fast multiprocess Heuristic data generator.
    
    Args:
        num_workers: Number of worker processes
        num_simulations: Number of MCTS simulations
        
    Returns:
        MultiprocessingHeuristicDataGenerator configured for fast play
    """
    return MultiprocessingHeuristicDataGenerator(
        num_workers=num_workers,
        num_simulations=num_simulations,
        heuristic_type='fast'
    )