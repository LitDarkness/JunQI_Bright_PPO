"""
Self-play worker for generating training data.
"""

import numpy as np
from typing import Optional, List
import random

from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from training.replay_buffer import GameData, Transition


class SelfPlayWorker:
    """Worker for generating self-play games."""
    
    def __init__(self,
                 model,
                 encoder: StateEncoder,
                 config,
                 device: str = 'cpu'):
        """
        Initialize self-play worker.
        
        Args:
            model: Neural network model
            encoder: State encoder
            config: Configuration object
            device: Device to run model on
        """
        self.env = JunqiWrapper(use_perfect_info=True)
        self.encoder = encoder
        self.config = config
        self.device = device
        
        # Create MCTS engine
        self.mcts = MCTSEngine(model, encoder, config, device)
        
        self.model = model
        self.model.eval()
    
    def play_game(self) -> List[Transition]:
        """
        Play a complete self-play game.
        
        Returns:
            List of transitions from game
        """
        # Rebuild environment for each game to avoid C++ state accumulation
        self.env = JunqiWrapper(use_perfect_info=True)
        state, current_player = self.env.reset()
        
        # Initialize game data
        game_data = GameData()
        
        turn_count = 0
        
        # Game loop - no max_turns check, rely on env.is_game_over()
        while not self.env.is_game_over():
            # Get legal actions
            legal_mask = self.env.get_legal_action_mask(current_player)
            
            # Get action from MCTS (includes visit_counts for reuse!)
            action, from_pos, to_pos, visit_counts = self.mcts.select_action(
                self.env, state, current_player, legal_mask, turn_count
            )
            
            if action is None:
                # No legal actions
                break
            
            # Convert visit_counts to probabilities (no second MCTS search!)
            total_visits = sum(visit_counts.values())
            action_probs = np.zeros(3600)
            for a, count in visit_counts.items():
                action_probs[a] = count / total_visits
            
            # Encode state
            state_tensor = self.encoder.encode_state(state, current_player)
            
            # Store transition
            game_data.add_step(state_tensor, action_probs, current_player)
            
            # Execute action
            state, current_player, result, done = self.env.step(from_pos, to_pos)
            
            turn_count += 1
        
        # Get winner
        winner = self.env.get_winner()
        if winner == 0:
            winner = 0  # Draw
        else:
            winner = winner
        
        # Get transitions
        transitions = game_data.get_data(winner)
        
        return transitions
    
    def play_games(self, num_games: int) -> List[Transition]:
        """
        Play multiple games and return all transitions.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            List of all transitions from all games
        """
        all_transitions = []
        
        for game_idx in range(num_games):
            transitions = self.play_game()
            all_transitions.extend(transitions)
            
            if (game_idx + 1) % 10 == 0:
                print(f"  Completed {game_idx + 1}/{num_games} games")
        
        return all_transitions
    
    def play_game_with_stats(self) -> dict:
        """
        Play a game and return detailed statistics.
        
        Returns:
            Dictionary with game statistics
        """
        # Rebuild environment for each game to avoid C++ state accumulation
        self.env = JunqiWrapper(use_perfect_info=True)
        state, current_player = self.env.reset()
        
        game_data = GameData()
        
        turn_count = 0
        red_moves = 0
        black_moves = 0
        
        # Game loop - no max_turns check, rely on env.is_game_over()
        while not self.env.is_game_over():
            # Get current state before any operations
            current_board_state = self.env.get_board_state()
            legal_mask = self.env.get_legal_action_mask(current_player)
            
            # Check if there are legal moves
            if legal_mask.sum() == 0:
                break
            
            # Get action from MCTS (includes visit_counts for reuse!)
            action, from_pos, to_pos, visit_counts = self.mcts.select_action(
                self.env, current_board_state, current_player, legal_mask, turn_count
            )
            
            if action is None:
                break
            
            # Convert visit_counts to probabilities (no second MCTS search!)
            total_visits = sum(visit_counts.values())
            action_probs = np.zeros(3600)
            for a, count in visit_counts.items():
                action_probs[a] = count / total_visits
            
            # Encode state
            state_tensor = self.encoder.encode_state(current_board_state, current_player)
            
            # Store
            game_data.add_step(state_tensor, action_probs, current_player)
            
            # Track moves
            if current_player == 1:
                red_moves += 1
            else:
                black_moves += 1
            
            # Execute action
            state, current_player, result, done = self.env.step(from_pos, to_pos)
            turn_count += 1
        
        winner = self.env.get_winner()
        if winner == 0:
            winner = 0
        
        transitions = game_data.get_data(winner)
        
        return {
            'transitions': transitions,
            'turns': turn_count,
            'red_moves': red_moves,
            'black_moves': black_moves,
            'winner': winner,
            'num_transitions': len(transitions)
        }