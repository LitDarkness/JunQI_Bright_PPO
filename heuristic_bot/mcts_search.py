"""
MCTS Search Engine for Heuristic Bot.
Independent implementation using heuristic evaluation.
"""

import numpy as np
from typing import Dict, List, Tuple

from .mcts_node import MCTSNode
from .heuristic_evaluator import HeuristicEvaluator
from .action_prioritizer import ActionPrioritizer


class MCTSSearch:
    """MCTS search engine with heuristic evaluation."""
    
    def __init__(self, 
                 evaluator: HeuristicEvaluator,
                 prioritizer: ActionPrioritizer,
                 num_simulations: int = 200,
                 c_puct: float = 1.5):
        """
        Initialize MCTS search engine.
        
        Args:
            evaluator: Heuristic state evaluator
            prioritizer: Action prioritizer for priors
            num_simulations: Number of MCTS simulations
            c_puct: PUCT exploration constant
        """
        self.evaluator = evaluator
        self.prioritizer = prioritizer
        self.num_simulations = num_simulations
        self.c_puct = c_puct
    
    def search(self, env, state: List[int], current_player: int,
               legal_mask: np.ndarray) -> Dict[int, int]:
        """
        Run MCTS search from given state.
        
        Args:
            env: JunQi environment
            state: Current board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            Dictionary of {action: visit_count}
        """
        # Create root node
        root = MCTSNode()
        
        # Get legal actions
        legal_actions = np.where(legal_mask)[0]
        if len(legal_actions) == 0:
            return {}
        
        # Expand root with prior probabilities
        prior_probs = self.prioritizer.get_prior_probs(
            env, state, current_player, legal_mask
        )
        
        for action in legal_actions:
            child = MCTSNode(parent=root, action=action)
            child.prior_prob = prior_probs[action]
            root.children[action] = child
        
        # Save original state
        original_state = state.copy()
        original_player = current_player
        
        # Run simulations
        for sim_idx in range(self.num_simulations):
            self._simulate(env, original_state, original_player, legal_mask, root)
        
        # Return visit counts
        return root.get_visit_counts()
    
    def _simulate(self, env, original_state: List[int], original_player: int,
                  original_legal_mask: np.ndarray, node: MCTSNode):
        """
        Run a single MCTS simulation.
        
        Args:
            env: JunQi environment
            original_state: Original board state (for restoring)
            original_player: Original current player
            original_legal_mask: Original legal action mask
            node: Current node
        """
        # Load original state
        env.load_board_state(original_state.copy(), original_player)
        
        # Selection path
        path = [node]
        current_state = original_state.copy()
        current_player = original_player
        
        # Select path to leaf
        while not node.is_leaf():
            # Select best child
            node = node.best_child(self.c_puct)
            path.append(node)
            
            # Execute action
            from_pos, to_pos = divmod(node.action, 60)
            result = env.step(from_pos, to_pos)
            
            # Update state
            current_state = env.get_perfect_state()
            current_player = env.get_current_player()
            
            # Check if game over
            if env.is_game_over():
                break
        
        # Check terminal state
        if env.is_game_over():
            # Use game result as value
            value = self._get_terminal_value(env, original_player)
        else:
            # Expansion and evaluation
            legal_mask = env.get_legal_action_mask(current_player)
            
            # Get prior probabilities and expand
            prior_probs = self.prioritizer.get_prior_probs(
                env, current_state, current_player, legal_mask
            )
            
            legal_actions = np.where(legal_mask)[0]
            for action in legal_actions:
                child = MCTSNode(parent=node, action=action)
                child.prior_prob = prior_probs[action]
                node.children[action] = child
            
            # Evaluate state
            value = self.evaluator.evaluate(env, current_state, current_player)
            
            # Normalize value to [-1, 1]
            value = np.tanh(value / 10000.0)
        
        # Backpropagation
        for i, n in enumerate(path):
            # Alternate sign for zero-sum game
            if i % 2 == 0:
                # Same perspective as original player
                n.update(value)
            else:
                # Opponent perspective: negate value
                n.update(-value)
        
        # Restore original state and exit virtual mode (only if using wrapper)
        env.load_board_state(original_state, original_player)
        if hasattr(env, 'is_virtual'):
            env.is_virtual = False  # CRITICAL: Explicitly exit virtual mode
    
    def _get_terminal_value(self, env, original_player: int) -> float:
        """
        Get value for terminal state.
        DOMINANT REWARD for game outcome.
        
        Args:
            env: JunQi environment
            original_player: Original player
            
        Returns:
            float: Value in [-1, 1]
        """
        winner = env.get_winner()
        
        if winner == original_player:
            # MASSIVE reward for winning - should dominate all other evaluation
            return 1.0
        elif winner == 0:
            # Draw is neutral - let material difference decide
            return 0.0
        else:
            # MAJOR penalty for losing - should dominate all other evaluation
            return -1.0
    
    def select_action(self, env, state: List[int], current_player: int,
                     legal_mask: np.ndarray) -> int:
        """
        Select best action using MCTS.
        
        Args:
            env: JunQi environment
            state: Current board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            int: Selected action index
        """
        # Run MCTS search
        visit_counts = self.search(env, state, current_player, legal_mask)
        
        if len(visit_counts) == 0:
            return -1  # No legal actions
        
        # Select action with most visits
        best_action = max(visit_counts.keys(), key=lambda a: visit_counts[a])
        
        return best_action
    
    def get_action_probs(self, env, state: List[int], current_player: int,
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
        visit_counts = self.search(env, state, current_player, legal_mask)
        
        if len(visit_counts) == 0:
            return np.zeros(3600)
        
        # Convert visit counts to probabilities
        total_visits = sum(visit_counts.values())
        probs = np.zeros(3600)
        
        for action, count in visit_counts.items():
            probs[action] = count / total_visits
        
        return probs