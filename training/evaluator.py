"""
Evaluator for testing model performance.
"""

import numpy as np
from typing import List, Dict

from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from training.self_play import SelfPlayWorker


class Evaluator:
    """Evaluator for model performance."""
    
    def __init__(self,
                 model,
                 encoder: StateEncoder,
                 config,
                 device: str = 'cuda'):
        """
        Initialize evaluator.
        
        Args:
            model: Neural network model
            encoder: State encoder
            config: Configuration object
            device: Device to run model on
        """
        self.model = model
        self.encoder = encoder
        self.config = config
        self.device = device
        
        self.model.eval()
        self.model.to(device)
    
    def evaluate_vs_random(self, num_games: int = 20) -> Dict:
        """
        Evaluate model against random policy.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            Dictionary with evaluation statistics
        """
        self_play_worker = SelfPlayWorker(self.model, self.encoder, self.config, self.device)
        random_worker = RandomWorker()
        
        wins = 0
        losses = 0
        draws = 0
        total_turns = 0
        
        for game_idx in range(num_games):
            # Alternate who goes first
            if game_idx % 2 == 0:
                # Model is RED (first)
                result, turns = self._play_game(self_play_worker, random_worker, model_player=1)
            else:
                # Model is BLACK (second)
                result, turns = self._play_game(random_worker, self_play_worker, model_player=-1)
            
            total_turns += turns
            
            if result == 1:
                wins += 1
            elif result == -1:
                losses += 1
            else:
                draws += 1
            
            if (game_idx + 1) % 5 == 0:
                print(f"  Game {game_idx + 1}/{num_games}: W={wins}, L={losses}, D={draws}")
        
        win_rate = wins / num_games
        draw_rate = draws / num_games
        loss_rate = losses / num_games
        avg_turns = total_turns / num_games
        
        stats = {
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'win_rate': win_rate,
            'draw_rate': draw_rate,
            'loss_rate': loss_rate,
            'avg_turns': avg_turns,
            'total_games': num_games
        }
        
        return stats
    
    def _play_game(self, 
                   worker1,
                   worker2,
                   model_player: int = 1) -> tuple:
        """
        Play a game between two workers.
        
        Args:
            worker1: First worker
            worker2: Second worker
            model_player: Which worker uses the model (1 or -1)
            
        Returns:
            Tuple of (result, turns) where result is 1, 0, or -1
        """
        env = JunqiWrapper(use_perfect_info=True)
        state, current_player = env.reset()
        
        turns = 0
        max_turns = 500
        
        while not env.is_game_over() and turns < max_turns:
            legal_mask = env.get_legal_action_mask(current_player)
            
            if current_player == 1:
                # RED player
                if isinstance(worker1, SelfPlayWorker):
                    # Model player
                    action, from_pos, to_pos, _ = worker1.mcts.select_action(
                        env, state, current_player, legal_mask, turns
                    )
                else:
                    # Random player
                    action, from_pos, to_pos = worker1.select_action(
                        env, state, current_player, legal_mask
                    )
            else:
                # BLACK player
                if isinstance(worker2, SelfPlayWorker):
                    # Model player
                    action, from_pos, to_pos, _ = worker2.mcts.select_action(
                        env, state, current_player, legal_mask, turns
                    )
                else:
                    # Random player
                    action, from_pos, to_pos = worker2.select_action(
                        env, state, current_player, legal_mask
                    )
            
            if action is None:
                break
            
            # Execute action
            state, current_player, result, done = env.step(from_pos, to_pos)
            turns += 1
        
        # Get result from model's perspective
        winner = env.get_winner()
        if winner == 0:
            result = -0.2  # Draw penalty (both players get -0.2)
        else:
            # Result from model's perspective
            if model_player == 1:
                result = winner
            else:
                result = -winner
        
        return result, turns


class RandomWorker:
    """Random policy worker for evaluation."""
    
    def __init__(self):
        """Initialize random worker."""
        pass
    
    def select_action(self,
                   env: JunqiWrapper,
                   state,
                   current_player: int,
                   legal_mask: np.ndarray) -> tuple:
        """
        Select random legal action.
        
        Args:
            env: Environment wrapper
            state: Current state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            Tuple of (action, from_pos, to_pos)
        """
        # Get legal actions
        legal_indices = np.where(legal_mask)[0]
        
        if len(legal_indices) == 0:
            return None, None, None
        
        # Random action
        action = np.random.choice(legal_indices)
        from_pos = action // 60
        to_pos = action % 60
        
        return action, from_pos, to_pos