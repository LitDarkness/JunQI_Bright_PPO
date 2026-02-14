"""
Action Prioritizer for MCTS.
Generates prior probabilities for actions using heuristic rules.
"""

import numpy as np
from typing import List, Dict


class ActionPrioritizer:
    """Prioritizes actions based on heuristic rules."""
    
    def __init__(self):
        """Initialize action prioritizer."""
        
        # Camp positions (safe zones)
        self.camp_positions = {11, 13, 17, 21, 23,  # Red camps
                               41, 43, 47, 51, 53}  # Black camps
        
        # HQ positions (flag locations)
        self.hq_positions = {1, 3,      # Red HQs
                             31, 33}    # Black HQs
        
        # Railway positions
        self.railway_positions = self._create_railway_positions()
    
    def _create_railway_positions(self) -> set:
        """Create set of railway positions."""
        railway = set()
        
        # Rows 1, 5, 6, 10 are full railway
        for row in [1, 5, 6, 10]:
            for col in range(5):
                railway.add(row * 5 + col)
        
        # Rows 2, 3, 4 have railway on edges
        for row in [2, 3, 4]:
            for col in [0, 4]:
                railway.add(row * 5 + col)
        
        # Rows 7, 8, 9 have railway on edges
        for row in [7, 8, 9]:
            for col in [0, 4]:
                railway.add(row * 5 + col)
        
        return railway
    
    def get_prior_probs(self, env, state: List[int], current_player: int, 
                        legal_mask: np.ndarray) -> np.ndarray:
        """
        Get prior probabilities for all legal actions.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            legal_mask: Legal action mask
            
        Returns:
            np.ndarray: Action probabilities (length 3600)
        """
        # Get legal actions
        legal_actions = np.where(legal_mask)[0]
        
        if len(legal_actions) == 0:
            return np.zeros(3600)
        
        # Calculate scores for each legal action
        scores = np.zeros(3600)
        for action in legal_actions:
            from_pos, to_pos = divmod(action, 60)
            scores[action] = self._evaluate_action(
                env, state, current_player, from_pos, to_pos
            )
        
        # Normalize scores using softmax
        probs = np.zeros(3600)
        legal_scores = scores[legal_actions]
        
        # Temperature for exploration
        temperature = 1.5
        
        # Subtract max for numerical stability
        scores_shifted = legal_scores - legal_scores.max()
        exp_scores = np.exp(scores_shifted / temperature)
        probs[legal_actions] = exp_scores / exp_scores.sum()
        
        return probs
    
    def _evaluate_action(self, env, state: List[int], current_player: int,
                         from_pos: int, to_pos: int) -> float:
        """
        Evaluate a single action.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            from_pos: Starting position
            to_pos: Target position
            
        Returns:
            float: Action score
        """
        score = 0.0
        
        # Get pieces
        moving_piece = env.get_piece_at(from_pos)
        target_piece = env.get_piece_at(to_pos)
        
        # 1. Capture bonus (highest priority)
        if target_piece.owner == -current_player:
            # Can capture enemy piece
            capture_score = self._evaluate_capture(moving_piece, target_piece)
            score += capture_score
        
        # 2. Aggression bonus (forward movement)
        score += self._evaluate_aggression(from_pos, to_pos, current_player)
        
        # 3. Position bonus (strategic positions)
        score += self._evaluate_position(to_pos, current_player)
        
        # 4. Mobility bonus (railway moves)
        score += self._evaluate_mobility(from_pos, to_pos)
        
        # 5. Safety bonus (avoid dangerous moves)
        score += self._evaluate_safety(env, moving_piece, to_pos, current_player)
        
        # 6. Camp bonus (entering camp for protection)
        score += self._evaluate_camp(to_pos, current_player)
        
        # 7. Piece importance (high-rank pieces should be more careful)
        score *= self._get_piece_importance_factor(abs(moving_piece.type))
        
        return score
    
    def _evaluate_capture(self, moving_piece, target_piece) -> float:
        """
        Evaluate capture potential.
        
        Args:
            moving_piece: Piece making the move
            target_piece: Target piece
            
        Returns:
            float: Capture score
        """
        att_type = abs(moving_piece.type)
        def_type = abs(target_piece.type)
        
        # Flag capture
        if def_type == 3:
            return 1000.0  # Highest priority
        
        # Bomb vs anything
        if att_type == 2:
            return 200.0  # Good trade if enemy piece is valuable
        
        # Sapper vs mine
        if att_type == 10 and def_type == 1:
            return 150.0
        
        # Regular capture
        result = self._predict_combat(moving_piece, target_piece)
        
        if result == 1:  # We win
            # Value proportional to enemy piece rank
            return def_type * 10
        elif result == 2:  # We lose
            # Penalty for losing valuable piece
            return -att_type * 20
        elif result == 3:  # Draw
            # Trade: good if we trade down, bad if we trade up
            if att_type < def_type:
                return 50.0  # Good trade
            else:
                return -att_type * 5  # Bad trade
        
        return 0.0
    
    def _evaluate_aggression(self, from_pos: int, to_pos: int, 
                            current_player: int) -> float:
        """
        Evaluate forward movement (aggression).
        
        Args:
            from_pos: Starting position
            to_pos: Target position
            current_player: Current player
            
        Returns:
            float: Aggression score
        """
        from_row, from_col = divmod(from_pos, 5)
        to_row, to_col = divmod(to_pos, 5)
        
        score = 0.0
        
        if current_player == 1:  # Red
            # Moving towards black territory (higher rows)
            if to_row > from_row:
                score += 30.0 * (to_row - from_row)  # Forward bonus
            elif to_row < from_row:
                score -= 15.0 * (from_row - to_row)  # Backward penalty
        else:  # Black
            # Moving towards red territory (lower rows)
            if to_row < from_row:
                score += 30.0 * (from_row - to_row)  # Forward bonus
            elif to_row > from_row:
                score -= 15.0 * (to_row - from_row)  # Backward penalty
        
        # Bonus for crossing frontline
        if (current_player == 1 and from_row < 6 and to_row >= 6) or \
           (current_player == -1 and from_row > 5 and to_row <= 5):
            score += 50.0  # Cross frontline bonus
        
        return score
    
    def _evaluate_position(self, to_pos: int, current_player: int) -> float:
        """
        Evaluate target position value.
        
        Args:
            to_pos: Target position
            current_player: Current player
            
        Returns:
            float: Position score
        """
        to_row, to_col = divmod(to_pos, 5)
        
        score = 0.0
        
        # Center control (columns 1-3 are more valuable)
        center_dist = abs(to_col - 2)
        score += (3 - center_dist) * 10
        
        # Frontline bonus (rows 5-6 are valuable)
        if to_row in [5, 6]:
            score += 20.0
        
        # Distance to enemy base
        if current_player == 1:  # Red
            # Closer to black base (rows 6-11)
            distance_to_enemy = max(0, to_row - 5)
        else:  # Black
            # Closer to red base (rows 0-5)
            distance_to_enemy = max(0, 5 - to_row)
        
        score += distance_to_enemy * 15
        
        # Near enemy HQs
        if current_player == 1:
            # Black HQs at positions 31, 33
            for hq_pos in [31, 33]:
                hq_row, hq_col = divmod(hq_pos, 5)
                dist = abs(to_row - hq_row) + abs(to_col - hq_col)
                if dist <= 3:
                    score += (3 - dist) * 10
        else:
            # Red HQs at positions 1, 3
            for hq_pos in [1, 3]:
                hq_row, hq_col = divmod(hq_pos, 5)
                dist = abs(to_row - hq_row) + abs(to_col - hq_col)
                if dist <= 3:
                    score += (3 - dist) * 10
        
        return score
    
    def _evaluate_mobility(self, from_pos: int, to_pos: int) -> float:
        """
        Evaluate mobility (railway moves).
        
        Args:
            from_pos: Starting position
            to_pos: Target position
            
        Returns:
            float: Mobility score
        """
        # Both positions on railway
        if from_pos in self.railway_positions and to_pos in self.railway_positions:
            return 15.0
        
        return 0.0
    
    def _evaluate_safety(self, env, moving_piece, to_pos: int, 
                        current_player: int) -> float:
        """
        Evaluate safety of target position.
        
        Args:
            env: JunQi environment
            moving_piece: Piece making the move
            to_pos: Target position
            current_player: Current player
            
        Returns:
            float: Safety score
        """
        score = 0.0
        
        # Camp protection
        if to_pos in self.camp_positions:
            score += 20.0  # Camps are safe
        
        # Check if piece is under threat at target position
        is_threatened = self._is_position_threatened(env, to_pos, current_player)
        
        if is_threatened:
            piece_value = abs(moving_piece.type)
            # Penalty for moving valuable piece to danger
            if piece_value >= 70:  # High-rank officers
                score -= 50.0
            elif piece_value >= 50:  # Mid-rank officers
                score -= 30.0
            else:  # Low-rank pieces
                score -= 10.0
        
        return score
    
    def _evaluate_camp(self, to_pos: int, current_player: int) -> float:
        """
        Evaluate camp entry/exit.
        
        Args:
            to_pos: Target position
            current_player: Current player
            
        Returns:
            float: Camp score
        """
        # Bonus for entering own camp
        if to_pos in self.camp_positions:
            return 10.0
        
        return 0.0
    
    def _get_piece_importance_factor(self, piece_type: int) -> float:
        """
        Get importance factor for a piece type.
        
        Args:
            piece_type: Piece type
            
        Returns:
            float: Importance factor (1.0 = normal, <1.0 = cautious)
        """
        if piece_type >= 90:  # Marshal
            return 0.5  # Very cautious
        elif piece_type >= 80:  # Army Commander
            return 0.6
        elif piece_type >= 70:  # General
            return 0.7
        elif piece_type >= 60:  # Brigadier
            return 0.8
        elif piece_type >= 50:  # Colonel
            return 0.9
        else:
            return 1.0  # Normal
    
    def _is_position_threatened(self, env, pos: int, 
                                current_player: int) -> bool:
        """
        Check if a position is threatened by enemy pieces.
        Optimized to avoid O(3600*60) complexity.
        
        Args:
            env: JunQi environment
            pos: Position to check
            current_player: Current player (owner of piece at pos)
            
        Returns:
            bool: True if position is threatened
        """
        enemy_player = -current_player
        our_piece = env.get_piece_at(pos)
        
        # If no piece there, not threatened
        if our_piece.owner == 0:
            return False
        
        # Check each enemy position to see if it can attack pos
        for from_pos in range(60):
            enemy_piece = env.get_piece_at(from_pos)
            
            # Skip if no enemy piece
            if enemy_piece.owner != enemy_player:
                continue
            
            # Use env's efficient method to check if move is possible
            if env.can_move(from_pos, pos):
                # Enemy can move to this position
                # Check if enemy would win combat
                result = self._predict_combat(enemy_piece, our_piece)
                
                if result == 1:  # Enemy wins
                    return True
        
        return False
    
    def _predict_combat(self, attacker, defender) -> int:
        """
        Predict combat result.
        
        Args:
            attacker: Attacking piece
            defender: Defending piece
            
        Returns:
            int: 1=attacker wins, 2=defender wins, 3=draw
        """
        att_type = abs(attacker.type)
        def_type = abs(defender.type)
        
        # Flag
        if def_type == 3:
            return 1
        
        # Bomb
        if att_type == 2 or def_type == 2:
            return 3
        
        # Mine
        if def_type == 1:
            if att_type == 10:  # Sapper
                return 1
            else:
                return 2
        
        # Regular combat
        if att_type > def_type:
            return 1
        elif att_type < def_type:
            return 2
        else:
            return 3