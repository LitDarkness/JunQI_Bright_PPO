"""
JunQi environment wrapper for PPO training.
"""

import sys
import numpy as np
from typing import List, Tuple, Optional

# Import JunqiEnv
try:
    import JunqiEnv
    from JunqiEnv.junqi import PlayerId, CombatResult
except ImportError:
    print("Warning: JunqiEnv not found. Make sure JunqiEnv.cp310-win_amd64.pyd is in current directory.")
    raise


class JunqiWrapper:
    """Wrapper for JunQi environment."""
    
    def __init__(self, use_perfect_info: bool = True):
        """
        Initialize environment wrapper.
        
        Args:
            use_perfect_info: If True, use perfect information (Teacher mode)
        """
        self.env = JunqiEnv.JunqiEnvironment()
        self.use_perfect_info = use_perfect_info
        self.encoder = None  # Will be set separately
        
        # Hard constraint parameters
        self.max_no_capture_turns = 35   # Force draw after N turns without capture
        self.max_turns = 200             # Maximum turns before forced draw
        
        # Virtual mode flag (to protect counters during MCTS search)
        self.is_virtual = False
        
        # Counters for hard constraints
        self.turn_count = 0                  # Track real turns only (not virtual search)
        self.no_capture_counter = 0
        self.piece_count_before_step = 0
    
    def reset(self) -> Tuple[np.ndarray, int]:
        """
        Reset environment with random setup.
        
        Returns:
            Tuple of (state, current_player)
        """
        self.env.reset_random()
        
        # Exit virtual mode and reset counters
        self.is_virtual = False
        self.turn_count = 0
        self.no_capture_counter = 0
        self.piece_count_before_step = self._count_pieces()
        
        return self.get_state()
    
    def reset_with_setups(self, red_setup: List[int], black_setup: List[int]) -> Tuple[np.ndarray, int]:
        """
        Reset environment with custom setups.
        
        Args:
            red_setup: Red player setup (30 positions)
            black_setup: Black player setup (30 positions)
            
        Returns:
            Tuple of (state, current_player)
        """
        self.env.reset(red_setup, black_setup)
        
        # Exit virtual mode and reset counters
        self.is_virtual = False
        self.turn_count = 0
        self.no_capture_counter = 0
        self.piece_count_before_step = self._count_pieces()
        
        return self.get_state()
    
    def step(self, from_pos: int, to_pos: int) -> Tuple[np.ndarray, int, int, bool]:
        """
        Execute a step in the environment.
        
        Args:
            from_pos: Starting position (0-59)
            to_pos: Target position (0-59)
            
        Returns:
            Tuple of (state, current_player, result, done)
        """
        # Execute move
        result = self.env.step(from_pos, to_pos)
        
        # Only update counters in real mode (not during MCTS virtual search)
        if not self.is_virtual:
            # Increment turn counter
            self.turn_count += 1
            
            # Check if a piece was captured
            current_piece_count = self._count_pieces()
            if current_piece_count < self.piece_count_before_step:
                # Piece captured, reset counter
                self.no_capture_counter = 0
            else:
                # No piece captured, increment counter
                self.no_capture_counter += 1
            
            # Update piece count
            self.piece_count_before_step = current_piece_count
        
        # Check if game is over (including hard constraints)
        done = self._is_game_over()
        
        state, current_player = self.get_state()
        
        return state, current_player, result, done
    
    def get_state(self) -> Tuple[np.ndarray, int]:
        """
        Get current state.
        
        Returns:
            Tuple of (state, current_player)
        """
        if self.use_perfect_info:
            state = np.array(self.env.get_perfect_state(), dtype=np.int32)
        else:
            # For partial information (future Student model)
            state = np.array(self.env.get_perfect_state(), dtype=np.int32)
        
        current_player = self.env.get_current_player()
        
        return state, current_player
    
    def get_legal_actions(self, player: int = None) -> List[Tuple[int, int]]:
        """
        Get list of legal actions.
        
        Args:
            player: Player ID (default: current player)
            
        Returns:
            List of (from_pos, to_pos) tuples
        """
        if player is None:
            player = self.env.get_current_player()
        
        mask = self.env.get_legal_action_mask(player)
        legal_actions = []
        
        for from_pos in range(60):
            for to_pos in range(60):
                action_idx = from_pos * 60 + to_pos
                if mask[action_idx]:
                    legal_actions.append((from_pos, to_pos))
        
        return legal_actions
    
    def get_legal_action_mask(self, player: int = None) -> np.ndarray:
        """
        Get legal action mask.
        
        Args:
            player: Player ID (default: current player)
            
        Returns:
            Boolean mask of shape [3600]
        """
        if player is None:
            player = self.env.get_current_player()
        
        return np.array(self.env.get_legal_action_mask(player), dtype=bool)
    
    def is_game_over(self) -> bool:
        """Check if game is over."""
        return self._is_game_over()
    
    def get_winner(self) -> int:
        """
        Get winner of the game.
        
        Returns:
            1 for RED, -1 for BLACK, 0 for draw or not finished
        """
        # Check natural game ending FIRST
        natural_winner = self.env.get_winner()
        if natural_winner != 0:
            # Game ended naturally (flag captured, marshal died, etc.)
            return natural_winner
        
        # Check for forced draw (hard constraint 1)
        if self.no_capture_counter >= self.max_no_capture_turns:
            return 0  # Draw due to no captures
        
        # Check for forced draw (hard constraint 2)
        if self.turn_count >= self.max_turns:
            return 0  # Draw due to max turns exceeded
        
        # Game not finished
        return self.env.get_winner()
    
    def get_current_player(self) -> int:
        """Get current player."""
        return self.env.get_current_player()
    
    def get_turn_count(self) -> int:
        """Get current turn count (real turns only)."""
        return self.turn_count
    
    def render(self) -> str:
        """Render current board state."""
        return self.env.render()
    
    def load_board_state(self, board_state: List[int], current_player: int):
        """
        Load a specific board state.
        Useful for MCTS virtual search.
        
        Args:
            board_state: 60-dimensional board state
            current_player: Current player (1 or -1)
        """
        self.env.load_board_state(board_state, current_player)
        # Enter virtual mode (don't update counters)
        self.is_virtual = True
    
    def get_board_state(self) -> List[int]:
        """Get current board state."""
        return self.env.get_perfect_state()
    
    def get_perfect_state(self) -> List[int]:
        """Get perfect state (all pieces visible)."""
        return self.env.get_perfect_state()
    
    def get_piece_at(self, pos: int):
        """Get piece information at position."""
        return self.env.get_piece_at(pos)
    
    def get_possible_moves(self, from_pos: int) -> List[int]:
        """Get possible moves from a position."""
        return self.env.get_possible_moves(from_pos)
    
    def can_move(self, from_pos: int, to_pos: int) -> bool:
        """Check if a move is valid."""
        return self.env.can_move(from_pos, to_pos)
    
    def _count_pieces(self) -> int:
        """
        Count total pieces on the board.
        
        Returns:
            Number of pieces on the board
        """
        count = 0
        for pos in range(60):
            piece = self.env.get_piece_at(pos)
            if piece.owner != 0:
                count += 1
        return count
    
    def _is_game_over(self) -> bool:
        """
        Check if game is over (including hard constraints).
        
        Returns:
            True if game is over
        """
        # Check natural game ending
        if self.env.is_game_over():
            return True
        
        # Check hard constraint 1: no captures for N turns
        if self.no_capture_counter >= self.max_no_capture_turns:
            return True
        
        # Check hard constraint 2: maximum turns exceeded
        if self.turn_count >= self.max_turns:
            return True
        
        return False