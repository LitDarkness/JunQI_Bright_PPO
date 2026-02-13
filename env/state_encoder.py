"""
State encoder for JunQi PPO training.
Converts 60-dimensional board state to 19×12×5 tensor.
"""

import numpy as np
from typing import List, Tuple


class StateEncoder:
    """Encode JunQi state to tensor for neural network."""
    
    def __init__(self):
        """Initialize state encoder."""
        # Camp positions (from API documentation)
        self.camp_positions = {11, 13, 17, 21, 23,  # Red camps
                               41, 43, 47, 51, 53}  # Black camps
        
        # Railway positions (simplified - main railway lines)
        self.railway_positions = set()
        # Row 0-5 and 10-11 have railway
        for row in [0, 1, 2, 3, 4, 5, 10, 11]:
            for col in range(5):
                self.railway_positions.add(row * 5 + col)
    
    def encode_state(self, state: List[int], current_player: int, 
                    history: List[List[int]] = None) -> np.ndarray:
        """
        Encode board state to tensor.
        
        Args:
            state: 60-dimensional board state (from env.get_perfect_state())
            current_player: Current player (1 for RED, -1 for BLACK)
            history: List of historical board states (last 4 steps)
            
        Returns:
            Tensor of shape [19, 12, 5]
        """
        tensor = np.zeros((19, 12, 5), dtype=np.float32)
        
        # Encode current state
        for pos in range(60):
            piece = state[pos]
            if piece == 0:
                continue
            
            row, col = pos // 5, pos % 5
            is_red = piece > 0
            piece_type = abs(piece)
            
            # Determine which plane to encode
            plane = self._get_piece_plane(piece_type, is_red)
            if plane is not None:
                tensor[plane, row, col] = 1.0
        
        # Plane 12: Current player (1 if RED starts, 0 if BLACK starts)
        # For PPO, we encode relative to current player
        tensor[12, :, :] = 1.0 if current_player == 1 else 0.0
        
        # Plane 13: Camp positions
        for pos in self.camp_positions:
            row, col = pos // 5, pos % 5
            tensor[13, row, col] = 1.0
        
        # Plane 14: Railway positions
        for pos in self.railway_positions:
            row, col = pos // 5, pos % 5
            tensor[14, row, col] = 1.0
        
        # Planes 15-18: History (last 4 steps)
        if history is not None:
            for i, hist_state in enumerate(history[-4:]):
                plane = 15 + i
                for pos in range(60):
                    piece = hist_state[pos]
                    if piece != 0:
                        row, col = pos // 5, pos % 5
                        tensor[plane, row, col] = 1.0
        
        return tensor
    
    def _get_piece_plane(self, piece_type: int, is_red: bool) -> int:
        """
        Get plane index for piece type.
        
        Args:
            piece_type: Piece type (1-90)
            is_red: Whether piece is red
            
        Returns:
            Plane index (0-17) or None if empty
        """
        if is_red:
            # Planes 0-5: Red pieces
            offset = 0
        else:
            # Planes 6-11: Black pieces
            offset = 6
        
        # Piece type categorization
        if piece_type in [90, 80, 70]:  # 司令/军长/师长 (高阶)
            return offset + 0
        elif piece_type in [60, 50, 40]:  # 旅长/团长/营长 (中阶)
            return offset + 1
        elif piece_type in [30, 20]:  # 连长/排长 (低阶)
            return offset + 2
        elif piece_type == 10:  # 工兵
            return offset + 3
        elif piece_type == 2:  # 炸弹
            return offset + 4
        elif piece_type in [1, 3]:  # 地雷/军旗 (不动产)
            return offset + 5
        
        return None
    
    def encode_batch(self, states: List[List[int]], 
                    current_players: List[int],
                    histories: List[List[List[int]]] = None) -> np.ndarray:
        """
        Encode a batch of states.
        
        Args:
            states: List of 60-dimensional board states
            current_players: List of current players
            histories: List of historical states
            
        Returns:
            Tensor of shape [batch_size, 19, 12, 5]
        """
        batch_size = len(states)
        batch = np.zeros((batch_size, 19, 12, 5), dtype=np.float32)
        
        for i in range(batch_size):
            hist = histories[i] if histories else None
            batch[i] = self.encode_state(states[i], current_players[i], hist)
        
        return batch
    
    def decode_action(self, action_idx: int) -> Tuple[int, int]:
        """
        Decode action index to (from_pos, to_pos).
        
        Args:
            action_idx: Action index (0-3599)
            
        Returns:
            Tuple of (from_pos, to_pos)
        """
        from_pos = action_idx // 60
        to_pos = action_idx % 60
        return from_pos, to_pos
    
    def encode_action(self, from_pos: int, to_pos: int) -> int:
        """
        Encode (from_pos, to_pos) to action index.
        
        Args:
            from_pos: Starting position (0-59)
            to_pos: Target position (0-59)
            
        Returns:
            Action index (0-3599)
        """
        return from_pos * 60 + to_pos