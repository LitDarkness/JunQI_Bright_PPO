"""
Game engine for JunQi GUI.
Handles game logic, history management, and JunqiEnv integration.
"""

from typing import List, Tuple, Optional, Dict
import sys
sys.path.insert(0, '.')

from env.junqi_wrapper import JunqiWrapper
import JunqiEnv
from JunqiEnv.junqi import PlayerId, CombatResult


class HistoryManager:
    """Manages game history for undo/redo functionality."""
    
    def __init__(self):
        """Initialize history manager."""
        self.history: List[Tuple[List[int], int]] = []  # List of (state, player)
        self.current_idx: int = -1
    
    def save_state(self, state: List[int], player: int) -> None:
        """
        Save current state to history.
        
        Args:
            state: Board state
            player: Current player
        """
        # Remove any future history if we're not at the end
        if self.current_idx < len(self.history) - 1:
            self.history = self.history[:self.current_idx + 1]
        
        # Save state
        self.history.append((state.copy(), player))
        self.current_idx = len(self.history) - 1
    
    def undo(self) -> Optional[Tuple[List[int], int]]:
        """
        Undo to previous state.
        
        Returns:
            Tuple of (state, player) or None if at beginning
        """
        if self.current_idx > 0:
            self.current_idx -= 1
            return self.history[self.current_idx]
        return None
    
    def redo(self) -> Optional[Tuple[List[int], int]]:
        """
        Redo to next state.
        
        Returns:
            Tuple of (state, player) or None if at end
        """
        if self.current_idx < len(self.history) - 1:
            self.current_idx += 1
            return self.history[self.current_idx]
        return None
    
    def can_undo(self) -> bool:
        """Check if undo is possible."""
        return self.current_idx > 0
    
    def can_redo(self) -> bool:
        """Check if redo is possible."""
        return self.current_idx < len(self.history) - 1
    
    def clear(self) -> None:
        """Clear all history."""
        self.history = []
        self.current_idx = -1
    
    def get_current_step(self) -> int:
        """Get current step number (1-indexed)."""
        return self.current_idx + 1
    
    def get_total_steps(self) -> int:
        """Get total number of steps."""
        return len(self.history)


class GameEngine:
    """Game engine for JunQi GUI."""
    
    def __init__(self, use_perfect_info: bool = True):
        """
        Initialize game engine.
        
        Args:
            use_perfect_info: Whether to use perfect information (all pieces visible)
        """
        # CRITICAL FIX: Use JunqiWrapper instead of raw C++ environment
        # This ensures proper game over detection and draw conditions
        self.env = JunqiWrapper(use_perfect_info=use_perfect_info)
        self.use_perfect_info = use_perfect_info
        
        # Game state
        self.current_player: int = PlayerId.RED
        self.turn_count: int = 0
        self.game_over: bool = False
        self.winner: int = 0
        
        # Selection state
        self.selected_pos: Optional[int] = None
        
        # History
        self.history = HistoryManager()
        
        # Initialize
        self.reset()
    
    def reset(self) -> None:
        """Reset game with random setup."""
        state, player = self.env.reset()
        self.current_player = player
        self.turn_count = self.env.get_turn_count()
        self.game_over = self.env.is_game_over()
        self.winner = self.env.get_winner()
        self.selected_pos = None
        self.history.clear()
        
        # Save initial state
        board_state = self.get_state()
        self.history.save_state(board_state, self.current_player)
    
    def get_state(self) -> List[int]:
        """
        Get current board state by reconstructing from piece information.
        
        Returns:
            List of 60 integers representing board state
        """
        state = []
        for pos in range(60):
            piece = self.env.get_piece_at(pos)
            if piece.owner == 0:
                state.append(0)
            else:
                # Combine owner and type: owner (1/-1) * type (1-90)
                state.append(piece.owner * piece.type)
        return state
    
    def get_legal_moves(self) -> List[Tuple[int, int]]:
        """
        Get list of legal moves.
        
        Returns:
            List of (from_pos, to_pos) tuples
        """
        legal_moves = []
        legal_mask = self.env.get_legal_action_mask(self.current_player)
        
        for from_pos in range(60):
            for to_pos in range(60):
                action_idx = from_pos * 60 + to_pos
                if legal_mask[action_idx]:
                    legal_moves.append((from_pos, to_pos))
        
        return legal_moves
    
    def get_possible_moves(self, from_pos: int) -> List[int]:
        """
        Get possible moves from a position.
        
        Args:
            from_pos: Starting position
            
        Returns:
            List of possible target positions
        """
        return self.env.get_possible_moves(from_pos)
    
    def is_valid_move(self, from_pos: int, to_pos: int) -> bool:
        """
        Check if a move is valid.
        
        Args:
            from_pos: Starting position
            to_pos: Target position
            
        Returns:
            True if move is valid
        """
        return self.env.can_move(from_pos, to_pos)
    
    def make_move(self, from_pos: int, to_pos: int) -> bool:
        """
        Make a move.
        
        Args:
            from_pos: Starting position
            to_pos: Target position
            
        Returns:
            True if move was successful
        """
        if not self.is_valid_move(from_pos, to_pos):
            return False
        
        # Execute move (JunqiWrapper returns (state, current_player, result, done))
        state, player, result, done = self.env.step(from_pos, to_pos)
        
        # Update state
        self.current_player = player
        self.turn_count = self.env.get_turn_count()
        self.game_over = done or self.env.is_game_over()
        self.winner = self.env.get_winner()
        self.selected_pos = None
        
        # Save to history
        board_state = self.get_state()
        self.history.save_state(board_state, self.current_player)
        
        return True
    
    def select_piece(self, pos: int) -> bool:
        """
        Select a piece at position.
        
        Args:
            pos: Position to select
            
        Returns:
            True if piece was selected
        """
        state = self.get_state()
        piece = state[pos]
        
        # Check if piece belongs to current player
        if self.use_perfect_info:
            # Perfect info: check if piece is owned by current player
            if piece == 0:
                return False
            is_own = (piece > 0 and self.current_player == 1) or (piece < 0 and self.current_player == -1)
        else:
            # Imperfect info: can only select own pieces (positive values)
            is_own = piece > 0
        
        if not is_own:
            return False
        
        # Check if piece can move
        possible_moves = self.get_possible_moves(pos)
        if len(possible_moves) == 0:
            return False
        
        self.selected_pos = pos
        return True
    
    def deselect(self) -> None:
        """Deselect current piece."""
        self.selected_pos = None
    
    def get_piece_info(self, pos: int) -> Optional[Dict]:
        """
        Get information about a piece.
        
        Args:
            pos: Position
            
        Returns:
            Dict with piece info or None
        """
        piece = self.env.get_piece_at(pos)
        if piece.owner == 0:
            return None
        
        return {
            'type': piece.type,
            'owner': piece.owner,
            'pos': pos
        }
    
    def undo_move(self) -> bool:
        """
        Undo to previous state.
        
        Returns:
            True if undo was successful
        """
        if not self.history.can_undo():
            return False
        
        # Get previous state
        state, player = self.history.undo()
        
        # Load state
        self.env.load_board_state(state, player)
        self.current_player = player
        self.turn_count = self.history.get_current_step() // 2
        # Let the environment determine game_over and winner
        self.game_over = self.env.is_game_over()
        self.winner = self.env.get_winner()
        self.selected_pos = None
        
        return True
    
    def redo_move(self) -> bool:
        """
        Redo to next state.
        
        Returns:
            True if redo was successful
        """
        if not self.history.can_redo():
            return False
        
        # Get next state
        state, player = self.history.redo()
        
        # Load state
        self.env.load_board_state(state, player)
        self.current_player = player
        self.turn_count = self.history.get_current_step() // 2
        # Let the environment determine game_over and winner
        self.game_over = self.env.is_game_over()
        self.winner = self.env.get_winner()
        self.selected_pos = None
        
        return True
    
    def get_last_move(self) -> Optional[Dict]:
        """
        Get last move information.
        
        Returns:
            Dict with move info or None
        """
        # JunqiWrapper doesn't have get_last_move, so we need to track it ourselves
        # For now, return None (not used in current implementation)
        return None
    
    def get_game_info(self) -> Dict:
        """
        Get current game information.
        
        Returns:
            Dict with game info
        """
        return {
            'current_player': self.current_player,
            'turn_count': self.turn_count,
            'game_over': self.game_over,
            'winner': self.winner,
            'current_step': self.history.get_current_step(),
            'total_steps': self.history.get_total_steps()
        }
    
    def can_undo(self) -> bool:
        """Check if undo is possible."""
        return self.history.can_undo()
    
    def can_redo(self) -> bool:
        """Check if redo is possible."""
        return self.history.can_redo()