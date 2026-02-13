"""
MCTS Engine for JunQi PPO training.
Optimized for speed and memory efficiency.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

from .mcts_node import MCTSNode
from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder


class MCTSEngine:
    """MCTS search engine."""
    
    def __init__(self, 
                 model: torch.nn.Module,
                 encoder: StateEncoder,
                 config,
                 device: str = 'cpu'):
        """
        Initialize MCTS engine.
        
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
    
    def search(self, 
              env: JunqiWrapper,
              state: List[int],
              current_player: int,
              legal_mask: np.ndarray,
              num_simulations: int = None) -> Dict[int, int]:
        """
        Run MCTS search from given state.
        
        Args:
            env: Environment wrapper
            state: Current board state
            current_player: Current player
            legal_mask: Legal action mask
            num_simulations: Number of simulations (use config if None)
            
        Returns:
            Dictionary of {action: visit_count}
        """
        if num_simulations is None:
            num_simulations = self.config.NUM_SIMULATIONS
        
        # Create root node
        root = MCTSNode()
        
        # Get legal actions
        legal_actions = []
        legal_indices = np.where(legal_mask)[0]
        for idx in legal_indices:
            from_pos, to_pos = self.encoder.decode_action(idx)
            legal_actions.append((from_pos, to_pos, idx))
        
        if len(legal_actions) == 0:
            return {}
        
        # Expand root with prior probabilities
        prior_probs = self._get_action_probs(env, state, current_player, legal_mask)
        action_probs = [(idx, prior_probs[idx]) for idx in legal_indices]
        root.expand(action_probs)
        
        # Run simulations
        for _ in range(num_simulations):
            self._simulate(env, state, current_player, legal_mask, root)
        
        # Return visit counts
        return root.get_visit_counts()
    
    def _simulate(self, 
                  env: JunqiWrapper,
                  original_state: List[int],
                  original_player: int,
                  original_legal_mask: np.ndarray,
                  node: MCTSNode):
        """
        Run a single MCTS simulation.
        
        Args:
            env: Environment wrapper
            original_state: Original board state (for restoring)
            original_player: Original current player
            original_legal_mask: Original legal action mask
            node: Current node
        """
        # Clone environment state (enter virtual mode)
        env.load_board_state(original_state.copy(), original_player)
        
        try:
            # Selection path
            path = [node]
            current_state = original_state.copy()
            current_player = original_player
            
            # Select path to leaf
            while not node.is_leaf():
                action = node.select(self.config.C_PUCT)
                from_pos, to_pos = self.encoder.decode_action(action)
                
                # Execute action (virtual mode, won't update counters)
                env.step(from_pos, to_pos)
                current_state = env.get_board_state()
                current_player = env.get_current_player()
                
                node = node.children[action]
                path.append(node)
            
            # Check if game over
            is_game_end = env.is_game_over()
            winner = 0
            
            if is_game_end:
                # Use game result as value
                winner = env.get_winner()
                if winner == original_player:
                    value = 1.0  # Victory
                elif winner == 0:
                    value = -0.2  # Draw penalty (was 0.0, encourages aggression)
                else:
                    value = -1.0  # Defeat
            else:
                # Expansion and evaluation
                legal_mask = env.get_legal_action_mask(current_player)
                probs, value = self._evaluate_state(env, current_state, current_player, legal_mask)
                
                # Get legal actions and expand
                legal_indices = np.where(legal_mask)[0]
                action_probs = [(idx, probs[idx]) for idx in legal_indices]
                node.expand(action_probs)
            
            # Backpropagation
            # For wins/losses: negate value for opponent (zero-sum game)
            # For draws: do NOT negate (both players get -0.2 penalty)
            is_draw = (is_game_end and winner == 0)
            for i, node in enumerate(path):
                if i % 2 == 0:
                    # Same perspective as original player
                    node.update(value)
                else:
                    # Opponent perspective: negate only for non-draws
                    if is_draw:
                        node.update(value)  # Draw: both get -0.2
                    else:
                        node.update(-value)  # Win/loss: zero-sum
        finally:
            # Always restore original state (still virtual mode)
            env.load_board_state(original_state, original_player)
    
    def _evaluate_state(self,
                       env: JunqiWrapper,
                       state: List[int],
                       current_player: int,
                       legal_mask: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Evaluate state using neural network.
        
        Args:
            env: Environment wrapper
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            Tuple of (action_probs, value)
        """
        # Encode state
        state_tensor = self.encoder.encode_state(state, current_player)
        state_tensor = torch.from_numpy(state_tensor).unsqueeze(0).to(self.device)
        legal_mask_tensor = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)
        
        # Get predictions
        with torch.no_grad():
            policy_logits, value = self.model(state_tensor, legal_mask_tensor)
            action_probs = F.softmax(policy_logits, dim=-1)
        
        # Convert to numpy
        action_probs = action_probs.squeeze(0).cpu().numpy()
        value = value.squeeze(0).cpu().item()
        
        return action_probs, value
    
    def _get_action_probs(self,
                         env: JunqiWrapper,
                         state: List[int],
                         current_player: int,
                         legal_mask: np.ndarray) -> np.ndarray:
        """
        Get action probabilities from neural network.
        
        Args:
            env: Environment wrapper
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            Action probabilities
        """
        probs, _ = self._evaluate_state(env, state, current_player, legal_mask)
        return probs
    
    def select_action(self,
                    env: JunqiWrapper,
                    state: List[int],
                    current_player: int,
                    legal_mask: np.ndarray,
                    turn_count: int = 0) -> Tuple[int, int, Dict[int, int]]:
        """
        Select action using MCTS.
        
        Args:
            env: Environment wrapper
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            turn_count: Current turn count (for temperature)
            
        Returns:
            Tuple of (action, from_pos, to_pos, visit_counts)
        """
        # Save current state
        original_state = env.get_board_state()
        original_player = env.get_current_player()
        
        # Run MCTS search (enters virtual mode)
        visit_counts = self.search(env, state, current_player, legal_mask)
        
        # Restore environment state and real mode
        env.load_board_state(original_state, original_player)
        env.is_virtual = False  # Exit virtual mode, restore real mode
        
        if len(visit_counts) == 0:
            # No legal actions
            return None, None, None, {}
        
        # Select action based on temperature
        if turn_count < self.config.TEMP_THRESHOLD:
            # Use temperature for exploration
            actions = list(visit_counts.keys())
            counts = np.array([visit_counts[a] for a in actions])
            
            # Temperature scaling
            tau = 1.0
            probs = counts ** (1.0 / tau)
            probs = probs / probs.sum()
            
            # Sample action
            action = np.random.choice(actions, p=probs)
        else:
            # Select most visited action
            action = max(visit_counts.keys(), key=lambda a: visit_counts[a])
        
        from_pos, to_pos = self.encoder.decode_action(action)
        return action, from_pos, to_pos, visit_counts
    
    def get_action_probs(self,
                       env: JunqiWrapper,
                       state: List[int],
                       current_player: int,
                       legal_mask: np.ndarray,
                       turn_count: int = 0) -> np.ndarray:
        """
        Get action probabilities from MCTS visit counts.
        
        Args:
            env: Environment wrapper
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            turn_count: Current turn count
            
        Returns:
            Action probabilities
        """
        # Run MCTS search (enters virtual mode)
        visit_counts = self.search(env, state, current_player, legal_mask)
        
        # Restore real mode
        env.is_virtual = False
        
        if len(visit_counts) == 0:
            return np.zeros(3600)
        
        # Convert visit counts to probabilities
        total_visits = sum(visit_counts.values())
        probs = np.zeros(3600)
        
        for action, count in visit_counts.items():
            if turn_count < self.config.TEMP_THRESHOLD:
                # Use temperature
                tau = 1.0
                probs[action] = count ** (1.0 / tau)
            else:
                # Most visited only
                if count == max(visit_counts.values()):
                    probs[action] = 1.0
        
        # Normalize
        if probs.sum() > 0:
            probs = probs / probs.sum()
        
        return probs