"""
Heuristic Self-Play Worker for generating training data.
Uses Heuristic Bot for self-play games.
"""

import numpy as np
from typing import List, Tuple
import time
import os

from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from heuristic_bot import HeuristicBot, create_balanced_bot
from training.replay_buffer import Transition


class HeuristicSelfPlayWorker:
    """Worker for generating self-play games using heuristic bot."""
    
    def __init__(self, num_simulations: int = 150):
        """
        Initialize self-play worker.
        
        Args:
            num_simulations: Number of MCTS simulations per move
        """
        self.env = JunqiWrapper(use_perfect_info=True)
        self.encoder = StateEncoder()
        
        # Create heuristic bots for both players
        self.bot_red = create_balanced_bot(num_simulations=num_simulations)
        self.bot_black = create_balanced_bot(num_simulations=num_simulations)
        
        print(f"Heuristic Self-Play Worker initialized (simulations: {num_simulations})")
    
    def play_game(self) -> Tuple[List[Transition], dict]:
        """
        Play a complete self-play game.
        
        Returns:
            Tuple of (transitions, game_stats)
                transitions: List of Transition objects (state, action_probs, value)
                game_stats: Dictionary with game statistics
        """
        # Rebuild environment for each game to avoid C++ state accumulation
        # This prevents performance degradation after many games
        self.env = JunqiWrapper(use_perfect_info=True)
        state, current_player = self.env.reset()
        
        # Initialize game data (store metadata separately)
        game_data = []  # List of dicts with metadata
        transitions = []  # List of Transition objects
        
        turn_count = 0
        red_moves = 0
        black_moves = 0
        capture_count = 0
        
        # Game loop
        while not self.env.is_game_over():
            # Get legal actions
            legal_mask = self.env.get_legal_action_mask(current_player)
            legal_mask_np = np.array(legal_mask)
            
            # Check if there are legal moves
            if legal_mask_np.sum() == 0:
                break
            
            # Select bot based on current player
            bot = self.bot_red if current_player == 1 else self.bot_black
            
            # Get action from bot
            start_time = time.time()
            action, from_pos, to_pos, visit_counts = self._get_action_with_probs(
                bot, state, current_player, legal_mask_np, turn_count
            )
            action_time = time.time() - start_time
            
            # Convert visit_counts to probabilities
            total_visits = sum(visit_counts.values())
            action_probs = np.zeros(3600)
            for a, count in visit_counts.items():
                action_probs[a] = count / total_visits
            
            # Encode state
            state_tensor = self.encoder.encode_state(state, current_player)
            
            # Store metadata (for statistics)
            game_data.append({
                'current_player': current_player,
                'action': action,
                'action_time': action_time
            })
            
            # Store transition (without value - will be set after game ends)
            transitions.append(Transition(
                state=state_tensor,
                action_probs=action_probs,
                value=0.0  # Placeholder, will be set after game
            ))
            
            # Track moves
            if current_player == 1:
                red_moves += 1
            else:
                black_moves += 1
            
            # Execute action
            piece_count_before = self._count_pieces()
            state, current_player, result, done = self.env.step(from_pos, to_pos)
            piece_count_after = self._count_pieces()
            
            # Check for capture
            if piece_count_after < piece_count_before:
                capture_count += 1
            
            turn_count += 1
        
        # Get winner
        winner = self.env.get_winner()
        if winner == 0:
            winner = 0  # Draw
        else:
            winner = winner
        
        # Set value for each transition based on winner
        # IMPORTANT: Draw is -0.2 for BOTH players (not 0.0)
        for i, (metadata, trans) in enumerate(zip(game_data, transitions)):
            if winner == 0:
                # Draw: both players get -0.2 (encourages aggressive play)
                value = -0.2
            elif winner == metadata['current_player']:
                # Current player won
                value = 1.0
            else:
                # Current player lost
                value = -1.0
            
            # Update transition value (create new Transition since namedtuple is immutable)
            transitions[i] = Transition(
                state=trans.state,
                action_probs=trans.action_probs,
                value=value
            )
        
        # Prepare game statistics
        game_stats = {
            'turns': turn_count,
            'red_moves': red_moves,
            'black_moves': black_moves,
            'winner': winner,
            'num_transitions': len(transitions),
            'captures': capture_count,
            'avg_action_time': sum([t['action_time'] for t in game_data]) / len(game_data) if game_data else 0
        }
        
        return transitions, game_stats
    
    def _get_action_with_probs(self, bot: HeuristicBot, state: List[int],
                              current_player: int, legal_mask: np.ndarray,
                              turn_count: int) -> Tuple[int, int, int, dict]:
        """
        Get action with visit counts for probability calculation.
        
        Args:
            bot: Heuristic bot
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            turn_count: Turn number
            
        Returns:
            Tuple of (action, from_pos, to_pos, visit_counts)
        """
        # Run MCTS search
        visit_counts = bot.mcts.search(self.env, state, current_player, legal_mask)
        
        # Select action based on temperature
        if turn_count < 30:
            # Use temperature for exploration
            action = self._select_with_temperature(visit_counts, legal_mask)
        else:
            # Select most visited action
            action = max(visit_counts.keys(), key=lambda a: visit_counts[a])
        
        from_pos, to_pos = divmod(action, 60)
        
        return action, from_pos, to_pos, visit_counts
    
    def _select_with_temperature(self, visit_counts: dict,
                                 legal_mask: np.ndarray) -> int:
        """
        Select action with temperature sampling.
        
        Args:
            visit_counts: Dictionary of {action: visit_count}
            legal_mask: Legal action mask
            
        Returns:
            int: Selected action
        """
        legal_actions = np.where(legal_mask)[0]
        
        # Filter to only legal actions
        legal_visit_counts = {a: visit_counts[a] for a in legal_actions if a in visit_counts}
        
        if not legal_visit_counts:
            # Fallback to random legal action
            return np.random.choice(legal_actions)
        
        actions = list(legal_visit_counts.keys())
        counts = np.array([legal_visit_counts[a] for a in actions])
        
        # Temperature sampling
        temperature = 1.0
        probs = counts ** (1.0 / temperature)
        probs = probs / probs.sum()
        
        # Sample action
        action = np.random.choice(actions, p=probs)
        
        return action
    
    def _count_pieces(self) -> int:
        """
        Count total pieces on board.
        
        Returns:
            int: Number of pieces
        """
        count = 0
        for pos in range(60):
            piece = self.env.env.get_piece_at(pos)
            if piece.owner != 0:
                count += 1
        return count
    
    def play_games(self, num_games: int, verbose: bool = True) -> Tuple[List, dict]:
        """
        Play multiple games and return all data.
        
        Args:
            num_games: Number of games to play
            verbose: Whether to print progress
            
        Returns:
            Tuple of (all_data, aggregate_stats)
        """
        all_data = []
        all_stats = []
        game_times = []  # Track time per game to detect performance degradation
        
        total_start = time.time()
        
        for game_idx in range(num_games):
            game_start = time.time()
            game_data, game_stats = self.play_game()
            game_time = time.time() - game_start
            
            all_data.extend(game_data)
            all_stats.append(game_stats)
            game_times.append(game_time)
            
            if verbose and (game_idx + 1) % 10 == 0:
                avg_last_10 = np.mean(game_times[-10:])
                avg_all = np.mean(game_times)
                winner_str = 'Red' if game_stats['winner'] == 1 else 'Black' if game_stats['winner'] == -1 else 'Draw'
                print(f"  Completed {game_idx + 1}/{num_games} games")
                print(f"    Last game: {game_stats['turns']} turns, {game_time:.2f}s, winner={winner_str}")
                print(f"    Avg time (last 10): {avg_last_10:.2f}s, Avg (all): {avg_all:.2f}s")
                
                # Detect performance degradation
                if avg_last_10 > avg_all * 1.5:
                    print(f"    ⚠ WARNING: Performance degradation detected! Last 10 games slower than average.")
        
        # Calculate aggregate statistics
        aggregate_stats = self._calculate_aggregate_stats(all_stats)
        
        if verbose:
            print(f"\n  Total: {num_games} games")
            print(f"    Total transitions: {len(all_data)}")
            print(f"    Avg turns: {aggregate_stats['avg_turns']:.1f}")
            print(f"    Red wins: {aggregate_stats['red_wins']} ({aggregate_stats['red_win_rate']:.1%})")
            print(f"    Black wins: {aggregate_stats['black_wins']} ({aggregate_stats['black_win_rate']:.1%})")
            print(f"    Draws: {aggregate_stats['draws']} ({aggregate_stats['draw_rate']:.1%})")
        
        return all_data, aggregate_stats
    
    def _calculate_aggregate_stats(self, game_stats_list: List[dict]) -> dict:
        """
        Calculate aggregate statistics from multiple games.
        
        Args:
            game_stats_list: List of game statistics
            
        Returns:
            dict: Aggregate statistics
        """
        total_games = len(game_stats_list)
        
        red_wins = sum(1 for s in game_stats_list if s['winner'] == 1)
        black_wins = sum(1 for s in game_stats_list if s['winner'] == -1)
        draws = sum(1 for s in game_stats_list if s['winner'] == 0)
        
        total_turns = sum(s['turns'] for s in game_stats_list)
        total_transitions = sum(s['num_transitions'] for s in game_stats_list)
        total_captures = sum(s['captures'] for s in game_stats_list)
        
        return {
            'total_games': total_games,
            'red_wins': red_wins,
            'black_wins': black_wins,
            'draws': draws,
            'red_win_rate': red_wins / total_games if total_games > 0 else 0,
            'black_win_rate': black_wins / total_games if total_games > 0 else 0,
            'draw_rate': draws / total_games if total_games > 0 else 0,
            'avg_turns': total_turns / total_games if total_games > 0 else 0,
            'total_transitions': total_transitions,
            'avg_transitions_per_game': total_transitions / total_games if total_games > 0 else 0,
            'total_captures': total_captures,
            'avg_captures_per_game': total_captures / total_games if total_games > 0 else 0
        }
    
    def get_bot_stats(self) -> Tuple[dict, dict]:
        """
        Get statistics from both bots.
        
        Returns:
            Tuple of (red_bot_stats, black_bot_stats)
        """
        return self.bot_red.get_stats(), self.bot_black.get_stats()
    
    def reset_bot_stats(self):
        """Reset statistics for both bots."""
        self.bot_red.reset_stats()
        self.bot_black.reset_stats()
    
    def save_data(self, transitions: List[Transition], stats: dict, 
                  output_path: str, verbose: bool = True):
        """
        Save training data to disk in the same format as train.py.
        
        Args:
            transitions: List of Transition objects
            stats: Aggregate statistics from play_games
            output_path: Path to save the data
            verbose: Whether to print save information
        """
        # Prepare data arrays
        states = np.array([t.state for t in transitions])
        policies = np.array([t.action_probs for t in transitions])
        values = np.array([t.value for t in transitions])
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save in the same format as train.py
        np.savez_compressed(
            output_path,
            states=states,
            policies=policies,
            values=values,
            num_games=stats['total_games'],
            total_turns=stats['total_games'] * stats['avg_turns'],  # Approximate
            wins=stats['red_wins'],  # Red wins
            losses=stats['black_wins'],  # Black wins
            draws=stats['draws']
        )
        
        if verbose:
            file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
            print(f"  Saved training data to {output_path}")
            print(f"  Data size: {file_size_mb:.2f} MB")
            print(f"  Transitions: {len(transitions)}")
            print(f"  States shape: {states.shape}")
            print(f"  Policies shape: {policies.shape}")
            print(f"  Values shape: {values.shape}")
            print(f"  Value stats: mean={values.mean():.4f}, std={values.std():.4f}")
    
    def play_games_and_save(self, num_games: int, output_path: str,
                           verbose: bool = True) -> Tuple[List[Transition], dict]:
        """
        Play games and save data to disk.
        
        Args:
            num_games: Number of games to play
            output_path: Path to save the data
            verbose: Whether to print progress
            
        Returns:
            Tuple of (transitions, stats)
        """
        # Play games
        transitions, stats = self.play_games(num_games, verbose=verbose)
        
        # Save data
        self.save_data(transitions, stats, output_path, verbose=verbose)
        
        return transitions, stats