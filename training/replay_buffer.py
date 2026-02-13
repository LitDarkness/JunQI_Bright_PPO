"""
Replay buffer for storing self-play data.
"""

import numpy as np
from collections import deque
from typing import List, NamedTuple, Optional
import random


class Transition(NamedTuple):
    """Transition tuple for replay buffer."""
    state: np.ndarray  # [19, 12, 5]
    action_probs: np.ndarray  # [3600]
    value: float  # [-1, 1]


class ReplayBuffer:
    """Replay buffer for storing self-play transitions."""
    
    def __init__(self, max_size: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            max_size: Maximum number of transitions to store
        """
        self.max_size = max_size
        self.buffer: List[Transition] = []
        self.position = 0
    
    def push(self, transition: Transition):
        """
        Add a transition to buffer.
        
        Args:
            transition: Transition to add
        """
        if len(self.buffer) < self.max_size:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
            self.position = (self.position + 1) % self.max_size
    
    def push_game(self, 
                 states: List[np.ndarray],
                 action_probs_list: List[np.ndarray],
                 winner: int):
        """
        Add a complete game to buffer.
        
        Args:
            states: List of states from the game
            action_probs_list: List of action probabilities for each state
            winner: Game winner (1 for RED, -1 for BLACK, 0 for draw)
        """
        for state, action_probs in zip(states, action_probs_list):
            # Value is +1 if RED wins, -1 if BLACK wins, 0 for draw
            self.push(Transition(
                state=state,
                action_probs=action_probs,
                value=float(winner)
            ))
    
    def sample(self, batch_size: int) -> List[Transition]:
        """
        Sample a random batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            List of transitions
        """
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        return random.sample(self.buffer, batch_size)
    
    def __len__(self) -> int:
        """Get current buffer size."""
        return len(self.buffer)
    
    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()
        self.position = 0
    
    def get_stats(self) -> dict:
        """
        Get buffer statistics.
        
        Returns:
            Dictionary with buffer statistics
        """
        if len(self.buffer) == 0:
            return {
                'size': 0,
                'value_mean': 0.0,
                'value_std': 0.0,
                'pos_value_ratio': 0.0,
                'neg_value_ratio': 0.0
            }
        
        values = [t.value for t in self.buffer]
        pos_values = sum(1 for v in values if v > 0)
        neg_values = sum(1 for v in values if v < 0)
        
        return {
            'size': len(self.buffer),
            'value_mean': np.mean(values),
            'value_std': np.std(values),
            'pos_value_ratio': pos_values / len(values),
            'neg_value_ratio': neg_values / len(values)
        }


class GameData:
    """Helper class to store game data during self-play."""
    
    def __init__(self):
        """Initialize game data."""
        self.states: List[np.ndarray] = []
        self.action_probs_list: List[np.ndarray] = []
        self.players: List[int] = []
    
    def add_step(self, 
                state: np.ndarray,
                action_probs: np.ndarray,
                player: int):
        """
        Add a step to game data.
        
        Args:
            state: Current state
            action_probs: Action probabilities from MCTS
            player: Current player
        """
        self.states.append(state)
        self.action_probs_list.append(action_probs)
        self.players.append(player)
    
    def get_data(self, winner: int) -> List[Transition]:
        """
        Get transitions for this game.
        
        Args:
            winner: Game winner
            
        Returns:
            List of transitions
        """
        transitions = []
        for state, action_probs, player in zip(
            self.states, self.action_probs_list, self.players
        ):
            # Adjust value based on player perspective
            # Draw penalty of -0.2 encourages active play instead of passive defense
            if winner == player:
                value = 1.0  # Victory
            elif winner == 0:
                value = -0.2  # Draw penalty (was 0.0, encourages aggression)
            else:
                value = -1.0  # Defeat
            
            transitions.append(Transition(
                state=state,
                action_probs=action_probs,
                value=value
            ))
        
        return transitions
    
    def clear(self):
        """Clear game data."""
        self.states.clear()
        self.action_probs_list.clear()
        self.players.clear()
    
    def __len__(self) -> int:
        """Get number of steps in game."""
        return len(self.states)