"""
Heuristic Bot - Main Interface.
Integrates MCTS search with heuristic evaluation and action prioritization.
"""

import numpy as np
from typing import Tuple, Dict

from .mcts_search import MCTSSearch
from .heuristic_evaluator import HeuristicEvaluator
from .action_prioritizer import ActionPrioritizer


class HeuristicBot:
    """
    Heuristic Bot using MCTS + heuristic evaluation.
    Independent implementation without neural networks.
    """
    
    def __init__(self, 
                 num_simulations: int = 200,
                 c_puct: float = 1.5,
                 temperature: float = 1.0):
        """
        Initialize Heuristic Bot.
        
        Args:
            num_simulations: Number of MCTS simulations (default: 200)
            c_puct: PUCT exploration constant (default: 1.5)
            temperature: Temperature for action selection (default: 1.0)
                       Higher = more random, Lower = more deterministic
        """
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.temperature = temperature
        
        # Initialize components
        self.evaluator = HeuristicEvaluator()
        self.prioritizer = ActionPrioritizer()
        self.mcts = MCTSSearch(
            evaluator=self.evaluator,
            prioritizer=self.prioritizer,
            num_simulations=num_simulations,
            c_puct=c_puct
        )
        
        # Statistics
        self.stats = {
            'total_moves': 0,
            'total_simulations': 0
        }
    
    def select_action(self, env, state, current_player: int,
                     legal_mask: np.ndarray, turn_count: int = 0) -> Tuple[int, int, int]:
        """
        Select action using MCTS + heuristic evaluation.
        
        Args:
            env: JunQi environment
            state: Current board state (60-dimensional)
            current_player: Current player (1=RED, -1=BLACK)
            legal_mask: Legal action mask (3600-dimensional boolean array)
            turn_count: Current turn number (for temperature adjustment)
            
        Returns:
            Tuple of (action, from_pos, to_pos)
                action: Action index (0-3599)
                from_pos: Starting position (0-59)
                to_pos: Target position (0-59)
        """
        # Check if there are legal actions
        legal_actions = np.where(legal_mask)[0]
        if len(legal_actions) == 0:
            return -1, None, None
        
        # Run MCTS search
        visit_counts = self.mcts.search(env, state, current_player, legal_mask)
        
        # Update statistics
        self.stats['total_moves'] += 1
        self.stats['total_simulations'] += self.num_simulations
        
        # Select action based on temperature
        if turn_count < 30 and self.temperature > 0:
            # Use temperature for exploration in early game
            action = self._select_with_temperature(visit_counts, legal_actions)
        else:
            # Select most visited action (deterministic)
            action = max(visit_counts.keys(), key=lambda a: visit_counts[a])
        
        # Decode action
        from_pos, to_pos = divmod(action, 60)
        
        return action, from_pos, to_pos
    
    def _select_with_temperature(self, visit_counts: Dict[int, int],
                                 legal_actions: np.ndarray) -> int:
        """
        Select action with temperature sampling.
        
        Args:
            visit_counts: Dictionary of {action: visit_count}
            legal_actions: Array of legal action indices
            
        Returns:
            int: Selected action
        """
        # Convert visit counts to probabilities
        actions = list(visit_counts.keys())
        counts = np.array([visit_counts[a] for a in actions])
        
        # Apply temperature
        probs = counts ** (1.0 / self.temperature)
        probs = probs / probs.sum()
        
        # Sample action
        action = np.random.choice(actions, p=probs)
        
        return action
    
    def get_action_probs(self, env, state, current_player: int,
                        legal_mask: np.ndarray) -> np.ndarray:
        """
        Get action probabilities from MCTS visit counts.
        
        Args:
            env: JunQi environment
            state: Current board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            np.ndarray: Action probabilities (length 3600)
        """
        # Run MCTS search
        visit_counts = self.mcts.search(env, state, current_player, legal_mask)
        
        if len(visit_counts) == 0:
            return np.zeros(3600)
        
        # Convert visit counts to probabilities
        total_visits = sum(visit_counts.values())
        probs = np.zeros(3600)
        
        for action, count in visit_counts.items():
            probs[action] = count / total_visits
        
        return probs
    
    def evaluate_state(self, env, state, current_player: int) -> float:
        """
        Evaluate state using heuristic evaluator.
        
        Args:
            env: JunQi environment
            state: Current board state
            current_player: Current player
            
        Returns:
            float: Evaluation score
        """
        return self.evaluator.evaluate(env, state, current_player)
    
    def get_stats(self) -> Dict:
        """
        Get bot statistics.
        
        Returns:
            Dict with statistics
        """
        return self.stats.copy()
    
    def reset_stats(self):
        """Reset bot statistics."""
        self.stats = {
            'total_moves': 0,
            'total_simulations': 0
        }
    
    def set_temperature(self, temperature: float):
        """
        Set temperature for action selection.
        
        Args:
            temperature: New temperature value
        """
        self.temperature = temperature
    
    def set_num_simulations(self, num_simulations: int):
        """
        Set number of MCTS simulations.
        
        Args:
            num_simulations: New simulation count
        """
        self.num_simulations = num_simulations
        self.mcts.num_simulations = num_simulations
    
    def set_c_puct(self, c_puct: float):
        """
        Set PUCT exploration constant.
        
        Args:
            c_puct: New C_PUCT value
        """
        self.c_puct = c_puct
        self.mcts.c_puct = c_puct


# Convenience functions for common use cases

def create_aggressive_bot(num_simulations: int = 250) -> HeuristicBot:
    """
    Create an aggressive bot (prioritizes attacks).
    
    Args:
        num_simulations: Number of simulations
        
    Returns:
        HeuristicBot configured for aggressive play
    """
    bot = HeuristicBot(
        num_simulations=num_simulations,
        c_puct=1.8,  # Higher exploration
        temperature=0.8  # More deterministic, aggressive
    )
    return bot


def create_balanced_bot(num_simulations: int = 200) -> HeuristicBot:
    """
    Create a balanced bot (mix of offense and defense).
    
    Args:
        num_simulations: Number of simulations
        
    Returns:
        HeuristicBot configured for balanced play
    """
    bot = HeuristicBot(
        num_simulations=num_simulations,
        c_puct=1.5,  # Standard exploration
        temperature=1.0  # Standard randomness
    )
    return bot


def create_cautious_bot(num_simulations: int = 150) -> HeuristicBot:
    """
    Create a cautious bot (prioritizes safety).
    
    Args:
        num_simulations: Number of simulations
        
    Returns:
        HeuristicBot configured for cautious play
    """
    bot = HeuristicBot(
        num_simulations=num_simulations,
        c_puct=1.2,  # Lower exploration
        temperature=1.2  # More random, avoids patterns
    )
    return bot


def create_fast_bot(num_simulations: int = 50) -> HeuristicBot:
    """
    Create a fast bot (fewer simulations, quick decisions).
    
    Args:
        num_simulations: Number of simulations
        
    Returns:
        HeuristicBot configured for fast play
    """
    bot = HeuristicBot(
        num_simulations=num_simulations,
        c_puct=1.5,
        temperature=1.0
    )
    return bot