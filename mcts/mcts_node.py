"""
MCTS Node for JunQi PPO training.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple


class MCTSNode:
    """Node in MCTS tree."""
    
    def __init__(self, parent: Optional['MCTSNode'] = None, prior_p: float = 1.0):
        """
        Initialize MCTS node.
        
        Args:
            parent: Parent node
            prior_p: Prior probability from policy network
        """
        self.parent = parent
        self.children: Dict[int, MCTSNode] = {}  # action -> child node
        
        # Visit count
        self.N: int = 0
        
        # Total action value
        self.W: float = 0.0
        
        # Prior probability
        self.P: float = prior_p
        
        # Whether this node has been evaluated
        self.evaluated: bool = False
        
        # Value from neural network
        self.V: float = 0.0
    
    @property
    def Q(self) -> float:
        """Get average action value (Q = W / N)."""
        return self.W / (self.N + 1e-8)
    
    def expand(self, action_probs: List[Tuple[int, float]]):
        """
        Expand node with children.
        
        Args:
            action_probs: List of (action, probability) tuples
        """
        for action, prob in action_probs:
            if action not in self.children:
                self.children[action] = MCTSNode(self, prob)
    
    def select(self, c_puct: float = 1.5) -> int:
        """
        Select best action using PUCT algorithm.
        
        Args:
            c_puct: Exploration constant
            
        Returns:
            Selected action
        """
        best_action = -1
        best_score = -float('inf')
        
        sqrt_parent_N = np.sqrt(self.N)
        
        for action, child in self.children.items():
            # PUCT score: Q + U
            # U = c_puct * P * sqrt(N_parent) / (1 + N_child)
            u = c_puct * child.P * sqrt_parent_N / (1 + child.N)
            score = child.Q + u
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action
    
    def update(self, value: float):
        """
        Update node statistics.
        
        Args:
            value: Value to add to W (will be negated for opponent)
        """
        self.N += 1
        self.W += value
        self.evaluated = True
        self.V = value
    
    def is_leaf(self) -> bool:
        """Check if node is a leaf (no children)."""
        return len(self.children) == 0
    
    def get_children_actions(self) -> List[int]:
        """Get list of children actions."""
        return list(self.children.keys())
    
    def get_visit_counts(self) -> Dict[int, int]:
        """Get visit counts for all children."""
        return {action: child.N for action, child in self.children.items()}