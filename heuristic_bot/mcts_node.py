"""
MCTS Node for Heuristic Bot.
Independent implementation.
"""

import numpy as np
from typing import Dict, Optional


class MCTSNode:
    """Node in MCTS search tree."""
    
    def __init__(self, parent: Optional['MCTSNode'] = None, action: Optional[int] = None):
        """
        Initialize MCTS node.
        
        Args:
            parent: Parent node
            action: Action that led to this node
        """
        self.parent = parent
        self.action = action  # Action that led to this node
        self.children: Dict[int, 'MCTSNode'] = {}  # action -> child node
        
        # Visit statistics
        self.visit_count: int = 0
        
        # Total value (sum of all evaluation results)
        self.total_value: float = 0.0
        
        # Prior probability from action prioritizer
        self.prior_prob: float = 1.0
    
    @property
    def value(self) -> float:
        """Get average value (Q = total_value / visit_count)."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count
    
    def is_fully_expanded(self) -> bool:
        """Check if node has children (has been expanded)."""
        return len(self.children) > 0
    
    def is_leaf(self) -> bool:
        """Check if node is a leaf (no children)."""
        return len(self.children) == 0
    
    def best_child(self, c_puct: float) -> 'MCTSNode':
        """
        Select best child using PUCT algorithm.
        
        Args:
            c_puct: Exploration constant
            
        Returns:
            Best child node
        """
        best_score = -float('inf')
        best_child = None
        
        sqrt_parent_visits = np.sqrt(self.visit_count)
        
        for action, child in self.children.items():
            # PUCT score: Q + U
            # Q = total_value / visit_count
            # U = c_puct * prior_prob * sqrt(N_parent) / (1 + N_child)
            
            q_value = child.total_value / (child.visit_count + 1e-8)
            u_value = c_puct * child.prior_prob * sqrt_parent_visits / (1 + child.visit_count)
            
            score = q_value + u_value
            
            if score > best_score:
                best_score = score
                best_child = child
        
        return best_child
    
    def update(self, value: float):
        """
        Update node statistics with new value.
        
        Args:
            value: Value to add to total_value
        """
        self.visit_count += 1
        self.total_value += value
    
    def get_visit_counts(self) -> Dict[int, int]:
        """
        Get visit counts for all children.
        
        Returns:
            Dictionary of {action: visit_count}
        """
        return {action: child.visit_count for action, child in self.children.items()}
    
    def get_children(self) -> Dict[int, 'MCTSNode']:
        """
        Get all children.
        
        Returns:
            Dictionary of {action: child_node}
        """
        return self.children.copy()