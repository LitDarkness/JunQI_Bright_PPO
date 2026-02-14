"""
Heuristic Evaluator for JunQi.
Evaluates board state using domain knowledge.
"""

import numpy as np
from typing import List, Tuple


class HeuristicEvaluator:
    """Heuristic state evaluator for JunQi."""
    
    def __init__(self):
        """Initialize evaluator with piece values and position bonuses."""
        
        # Piece values (based on rank)
        # Higher rank = higher value
        self.piece_values = {
            90: 9000,  # Field Marshal (司令)
            80: 8000,  # Army Commander (军长)
            70: 7000,  # General (师长)
            60: 6000,  # Brigadier (旅长)
            50: 5000,  # Colonel (团长)
            40: 4000,  # Major (营长)
            30: 3000,  # Captain (连长)
            20: 2000,  # Lieutenant (排长)
            10: 2500,  # Sapper (工兵) - raised for strategic value (can clear mines)
            2: 500,    # Bomb (炸弹)
            1: 800,    # Mine (地雷) - raised to reflect defensive importance
            3: 10000,  # Flag (军旗) - highest value
        }
        
        # Position bonus matrix (12 rows x 5 cols)
        # Rewards advancing towards enemy base
        self.position_bonus = self._create_position_bonus()
        
        # Camp positions (protection zones)
        self.camp_positions = {11, 13, 17, 21, 23,  # Red camps (rows 2-3)
                               41, 43, 47, 51, 53}  # Black camps (rows 8-9)
        
        # HQ positions (flag locations)
        self.hq_positions = {1, 3,      # Red HQs (row 0)
                             31, 33}    # Black HQs (row 11)
        
        # Railway positions (mobility)
        self.railway_positions = self._create_railway_positions()
    
    def _create_position_bonus(self) -> np.ndarray:
        """
        Create position bonus matrix.
        Rewards advancing towards enemy territory.
        
        Returns:
            np.ndarray: 12x5 position bonus matrix
        """
        bonus = np.zeros((12, 5))
        
        # For red player: higher rows (6-11) are closer to black base
        # For black player: lower rows (0-5) are closer to red base
        for row in range(12):
            for col in range(5):
                # Base distance bonus
                if row <= 5:
                    # Red side (closer to red base)
                    distance_to_enemy = 6 - row  # Distance to frontline
                else:
                    # Black side (closer to black base)
                    distance_to_enemy = row - 5
                
                # Reward being closer to enemy (reduced significantly)
                bonus[row, col] = distance_to_enemy * 5
                
                # Center control bonus (columns 1-3 are more valuable)
                center_dist = abs(col - 2)
                bonus[row, col] += (3 - center_dist) * 10
                
                # Frontline bonus (rows 5-6 are valuable)
                if row in [5, 6]:
                    bonus[row, col] += 5
        
        return bonus
    
    def _create_railway_positions(self) -> set:
        """
        Create set of railway positions.
        
        Returns:
            set: Set of railway position indices
        """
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
    
    def evaluate(self, env, state: List[int], current_player: int) -> float:
        """
        Evaluate board state from current player's perspective.
        
        Args:
            env: JunQi environment
            state: 60-dimensional board state
            current_player: Current player (1=RED, -1=BLACK)
            
        Returns:
            float: Evaluation score (positive = good for current player)
        """
        score = 0.0
        
        # 1. Material evaluation (piece values)
        score += self._evaluate_material(env, current_player)
        
        # 2. Position evaluation
        score += self._evaluate_position(env, state, current_player)
        
        # 3. Tactical evaluation
        score += self._evaluate_tactics(env, state, current_player)
        
        # 4. Aggression bonus (to avoid draws)
        score += self._evaluate_aggression(env, state, current_player)
        
        # 5. Endgame evaluation
        score += self._evaluate_endgame(env, state, current_player)
        
        return score
    
    def _evaluate_material(self, env, current_player: int) -> float:
        """
        Evaluate material balance.
        
        Args:
            env: JunQi environment
            current_player: Current player
            
        Returns:
            float: Material score
        """
        score = 0.0
        
        for pos in range(60):
            piece = env.get_piece_at(pos)
            if piece.owner == 0:
                continue
            
            piece_value = self.piece_values.get(abs(piece.type), 0)
            
            if piece.owner == current_player:
                # Our piece
                score += piece_value
            else:
                # Enemy piece
                score -= piece_value
        
        return score
    
    def _evaluate_position(self, env, state: List[int], current_player: int) -> float:
        """
        Evaluate piece positioning.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            
        Returns:
            float: Position score
        """
        score = 0.0
        
        for pos in range(60):
            piece = env.get_piece_at(pos)
            if piece.owner == current_player:
                # Our piece
                row, col = divmod(pos, 5)
                
                # Position bonus
                if current_player == 1:  # Red
                    score += self.position_bonus[row, col] * 0
                else:  # Black
                    # Flip for black (mirror vertically)
                    score += self.position_bonus[11 - row, col] * 0
                
                # Mobility bonus
                if pos in self.railway_positions:
                    # Pieces on railway have better mobility
                    piece_type = abs(piece.type)
                    if piece_type >= 20:  # Officers benefit more
                        score += 15
                    else:  # Combat pieces
                        score += 5
                
                # Camp protection (increased to reflect strategic importance)
                if pos in self.camp_positions:
                    # Pieces in camps are safe
                    score += 30
                    # High-value pieces in camps get extra bonus
                    piece_type = abs(piece.type)
                    if piece_type >= 60:
                        score += 20  # Extra protection for officers
        
        return score
    
    def _evaluate_tactics(self, env, state: List[int], current_player: int) -> float:
        """
        Evaluate tactical situation.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            
        Returns:
            float: Tactical score
        """
        score = 0.0
        
        try:
            # Get legal actions for both players to estimate mobility
            our_legal_mask = env.get_legal_action_mask(current_player)
            enemy_legal_mask = env.get_legal_action_mask(-current_player)
            
            # Ensure masks are numpy arrays (critical fix)
            our_legal_array = np.array(our_legal_mask, dtype=bool)
            enemy_legal_array = np.array(enemy_legal_mask, dtype=bool)
            
            our_moves = our_legal_array.sum()
            enemy_moves = enemy_legal_array.sum()
            
            # Mobility advantage
            score += (our_moves - enemy_moves) * 5
            
            # CRITICAL FIX: Check if we can capture enemy flag FIRST
            # This should dominate all other evaluation
            for from_pos in range(60):
                for to_pos in range(60):
                    action_idx = from_pos * 60 + to_pos
                    if our_legal_mask[action_idx]:
                        target_piece = env.get_piece_at(to_pos)
                        
                        # Check if we can capture enemy flag
                        if target_piece.owner == -current_player and abs(target_piece.type) == 3:
                            # CAPTURING FLAG - this should be the #1 priority!
                            # Give massive reward that dominates all other evaluation
                            score += 5000000  # Huge reward - should dominate everything else
                            return score  # Return immediately - no need to evaluate other moves
            
            # Check for threats and opportunities (simplified version)
            # Get all our pieces with legal moves
            for from_pos in range(60):
                for to_pos in range(60):
                    action_idx = from_pos * 60 + to_pos
                    if our_legal_mask[action_idx]:
                        piece = env.get_piece_at(from_pos)
                        target_piece = env.get_piece_at(to_pos)
                        
                        # Can capture enemy piece? (MAJOR REWARD INCREASE)
                        if target_piece.owner == -current_player:
                            # Check if we can win the exchange
                            result = self._predict_combat(piece, target_piece)
                            if result == 1:  # We win
                                # Massive reward for capturing - this should dominate evaluation
                                target_value = abs(target_piece.type)
                                score += target_value * 10
                                
                                # Special bonus: sapper clearing mine
                                if abs(piece.type) == 10 and abs(target_piece.type) == 1:
                                    score += 1000  # Huge bonus for clearing mine
                            elif result == 2:  # We lose
                                # Heavy penalty for losing valuable piece
                                score -= abs(piece.type) * 10
                            elif result == 3:  # Draw
                                # Neutral for trading - MCTS will calculate if it's good
                                score += 0
            
            # Check for threats to our pieces (simplified version)
            for from_pos in range(60):
                for to_pos in range(60):
                    action_idx = from_pos * 60 + to_pos
                    if enemy_legal_mask[action_idx]:
                        enemy_piece = env.get_piece_at(from_pos)
                        target_piece = env.get_piece_at(to_pos)
                        
                        if target_piece.owner == current_player:
                            # Our piece is under attack
                            result = self._predict_combat(enemy_piece, target_piece)
                            if result == 1:  # Enemy wins
                                score -= abs(target_piece.type) * 2
        
        except Exception as e:
            # Defensive: if evaluation fails, return current score (may be partial)
            print(f"Warning: Tactical evaluation failed - {e}")
            import traceback
            traceback.print_exc()
            return score
        
        return score
    
    def _evaluate_aggression(self, env, state: List[int], current_player: int) -> float:
        """
        Add aggression bonus to encourage attacking play.
        NOTE: Removed position-based rewards to focus on material advantage.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            
        Returns:
            float: Aggression score
        """
        score = 0.0
        
        # No position-based aggression rewards - let MCTS calculate optimal positioning
        # Material advantage and tactical evaluation will drive the strategy
        
        return score
    
    def _evaluate_endgame(self, env, state: List[int], current_player: int) -> float:
        """
        Evaluate endgame situation.
        
        Args:
            env: JunQi environment
            state: Board state
            current_player: Current player
            
        Returns:
            float: Endgame score
        """
        score = 0.0
        
        # Simplified endgame evaluation - check for flag positions
        enemy_flag_pos = self._find_flag(env, -current_player)
        our_flag_pos = self._find_flag(env, current_player)
        
        # If we know where enemy flag is, reward attacking it
        if enemy_flag_pos != -1:
            for pos in range(60):
                piece = env.get_piece_at(pos)
                if piece.owner == current_player:
                    distance = self._distance(pos, enemy_flag_pos)
                    score += (60 - distance) * 1
        
        # Reward protecting our flag
        if our_flag_pos != -1:
            for pos in range(60):
                piece = env.get_piece_at(pos)
                if piece.owner == current_player:
                    distance = self._distance(pos, our_flag_pos)
                    if distance <= 5:
                        score += 10  # Bonus for nearby defenders
        
        return score
    
    def _predict_combat(self, attacker, defender) -> int:
        """
        Predict combat result without actually executing.
        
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
            return 1  # Attacker wins (captures flag)
        
        # Bomb
        if att_type == 2 or def_type == 2:
            return 3  # Draw (both die)
        
        # Mine
        if def_type == 1:
            if att_type == 10:  # Sapper
                return 1  # Sapper can remove mine
            elif att_type == 1:
                return 3
            else:
                return 2  # Attacker dies
        
        # Regular combat
        if att_type > def_type:
            return 1  # Attacker wins
        elif att_type < def_type:
            return 2  # Defender wins
        else:
            return 3  # Draw (same rank)
    
    def _find_flag(self, env, player: int) -> int:
        """
        Find flag position for a player.
        
        Args:
            env: JunQi environment
            player: Player ID
            
        Returns:
            int: Flag position, or -1 if not found
        """
        for pos in range(60):
            piece = env.get_piece_at(pos)
            if piece.owner == player and abs(piece.type) == 3:
                return pos
        return -1
    
    def _distance(self, pos1: int, pos2: int) -> int:
        """
        Calculate Manhattan distance between two positions.
        
        Args:
            pos1: First position
            pos2: Second position
            
        Returns:
            int: Manhattan distance
        """
        row1, col1 = divmod(pos1, 5)
        row2, col2 = divmod(pos2, 5)
        return abs(row1 - row2) + abs(col1 - col2)