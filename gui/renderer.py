"""
Board renderer for JunQi game.
Handles drawing of board, pieces, and highlights.
"""

import pygame
import math
from typing import List, Tuple, Optional
import sys
sys.path.insert(0, '.')
import JunqiEnv
from JunqiEnv.junqi import BOARD_ROWS, BOARD_COLS


# Colors
COLORS = {
    'board_bg': (210, 180, 140),      # Wood color
    'cell_bg': (240, 220, 180),      # Light cell
    'camp_bg': (230, 200, 150),       # Camp (safe zone)
    'hq_bg': (220, 160, 100),        # Headquarters
    'red_piece': (220, 50, 50),      # Red piece
    'black_piece': (50, 50, 50),     # Black piece
    'selected': (255, 255, 0),       # Selected (yellow)
    'valid_move': (50, 200, 50),     # Valid move (green)
    'highlight': (100, 150, 255),    # Highlight (blue)
    'text': (0, 0, 0),             # Black text
    'text_red': (255, 255, 255),     # White text for red
    'text_black': (255, 255, 255),   # White text for black
    'railway': (100, 100, 100),      # Railway line
    'border': (139, 69, 19),        # Border color
}

# Piece names
PIECE_NAMES = {
    0: '',           # Empty
    1: '地雷',       # Mine
    2: '炸弹',       # Bomb
    3: '军旗',       # Flag
    10: '工兵',      # Sapper
    20: '排长',      # Lieutenant
    30: '连长',      # Captain
    40: '营长',      # Major
    50: '团长',      # Colonel
    60: '旅长',      # Brigadier
    70: '师长',      # General
    80: '军长',      # Army Commander
    90: '司令',      # Field Marshal
}


# Camp positions (safe zones)
# Red camps: (2,1)=11, (2,3)=13, (3,2)=17, (4,1)=21, (4,3)=23
# Black camps: (7,1)=36, (7,3)=38, (8,2)=42, (9,1)=46, (9,3)=48
CAMPS = [11, 13, 17, 21, 23,  # Red camps
         36, 38, 42, 46, 48]   # Black camps

# Headquarters positions
# Red HQ: (0,1)=1, (0,3)=3
# Black HQ: (11,1)=56, (11,3)=58
HQ_RED = [1, 3]
HQ_BLACK = [56, 58]


class BoardRenderer:
    """Renderer for JunQi board."""
    
    def __init__(self, width: int = 800, height: int = 800):
        """
        Initialize renderer.
        
        Args:
            width: Window width
            height: Window height
        """
        self.width = width
        self.height = height
        self.margin = 50
        self.cell_size = 50
        self.gap = 5
        
        # Calculate board dimensions
        board_width = BOARD_COLS * self.cell_size + (BOARD_COLS - 1) * self.gap
        board_height = BOARD_ROWS * self.cell_size + (BOARD_ROWS - 1) * self.gap
        
        print(f"Board dimensions: {board_width}x{board_height}")
        
        # Center board
        self.offset_x = (self.width - board_width) // 2
        self.offset_y = (self.height - board_height) // 2 + 25
        
        print(f"Offset: ({self.offset_x}, {self.offset_y})")
        
        # Fonts
        self.piece_font = None
        self.small_font = None
        self.info_font = None
        
        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("明棋对战系统")
        
        # Initialize fonts after pygame.init()
        self.piece_font = pygame.font.SysFont('SimHei', 20, bold=True)
        self.small_font = pygame.font.SysFont('Arial', 12)
        self.info_font = pygame.font.SysFont('SimHei', 18)
        
        print(f"Screen size: {self.width}x{self.height}")
    
    def get_cell_rect(self, row: int, col: int) -> pygame.Rect:
        """
        Get rectangle for a cell.
        
        Args:
            row: Row index (0-11), where 0=top, 11=bottom
            col: Column index (0-4)
            
        Returns:
            pygame.Rect for the cell
            
        Note: 
            - In API: Row 0 is at top, Row 11 is at bottom
            - We want: Black (top) first, Red (bottom) last
            - So we use row directly without flipping
        """
        x = self.offset_x + col * (self.cell_size + self.gap)
        y = self.offset_y + row * (self.cell_size + self.gap)
        return pygame.Rect(x, y, self.cell_size, self.cell_size)
    
    def get_pos_from_coords(self, x: int, y: int) -> Optional[int]:
        """
        Convert screen coordinates to board position.
        
        Args:
            x: Screen x coordinate
            y: Screen y coordinate
            
        Returns:
            Board index (0-59) or None if outside
        """
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                rect = self.get_cell_rect(row, col)
                if rect.collidepoint(x, y):
                    return row * BOARD_COLS + col
        return None
    
    def draw_board(self, state: List[int]) -> None:
        """
        Draw board background and grid.
        
        Args:
            state: Board state (list of 60 ints)
        """
        self.screen.fill(COLORS['board_bg'])
        
        # Draw cells
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                pos = row * BOARD_COLS + col
                rect = self.get_cell_rect(row, col)
                
                # Determine cell color
                if pos in CAMPS:
                    color = COLORS['camp_bg']
                elif pos in HQ_RED or pos in HQ_BLACK:
                    color = COLORS['hq_bg']
                else:
                    color = COLORS['cell_bg']
                
                # Draw cell
                pygame.draw.rect(self.screen, color, rect, border_radius=5)
                pygame.draw.rect(self.screen, COLORS['border'], rect, 2, border_radius=5)
        
        # Draw railway lines
        self.draw_railways()
        
        # Draw pieces
        self.draw_pieces(state)
    
    def draw_railways(self) -> None:
        """Draw railway lines on the board."""
        # Horizontal railways (rows 1, 5, 6, 10)
        for row in [1, 5, 6, 10]:
            y = self.offset_y + row * (self.cell_size + self.gap) + self.cell_size // 2
            start_x = self.offset_x
            end_x = self.offset_x + BOARD_COLS * (self.cell_size + self.gap) - self.gap
            pygame.draw.line(self.screen, COLORS['railway'], (start_x, y), (end_x, y), 2)
        
        # Vertical railways
        for col in [0, 4]:
            x = self.offset_x + col * (self.cell_size + self.gap) + self.cell_size // 2
            # Draw from Row 0 (top) to Row 11 (bottom)
            start_y = self.offset_y + 0 * (self.cell_size + self.gap) + self.cell_size // 2
            end_y = self.offset_y + 11 * (self.cell_size + self.gap) + self.cell_size // 2
            pygame.draw.line(self.screen, COLORS['railway'], (x, start_y), (x, end_y), 2)
        
        # Draw special connection at Col 2 (middle column)
        # This connects Row 5 and Row 6 through the mountain border
        # Only Col 1 and Col 3 are blocked by mountains at the border
        col = 2
        x = self.offset_x + col * (self.cell_size + self.gap) + self.cell_size // 2
        # Draw from Row 5 to Row 6
        y5 = self.offset_y + 5 * (self.cell_size + self.gap) + self.cell_size // 2
        y6 = self.offset_y + 6 * (self.cell_size + self.gap) + self.cell_size // 2
        pygame.draw.line(self.screen, COLORS['railway'], (x, y5), (x, y6), 2)
    
    def draw_pieces(self, state: List[int]) -> None:
        """
        Draw pieces on the board.
        
        Args:
            state: Board state (list of 60 ints)
        """
        for pos, piece in enumerate(state):
            if piece == 0:
                continue  # Empty cell
            
            row = pos // BOARD_COLS
            col = pos % BOARD_COLS
            rect = self.get_cell_rect(row, col)
            
            # Determine piece color and text color
            if piece > 0:
                piece_color = COLORS['red_piece']
                text_color = COLORS['text_red']
            else:
                piece_color = COLORS['black_piece']
                text_color = COLORS['text_black']
            
            piece_type = abs(piece)
            piece_name = PIECE_NAMES.get(piece_type, str(piece_type))
            
            # Draw piece circle
            center = rect.center
            radius = min(rect.width, rect.height) // 2 - 5
            pygame.draw.circle(self.screen, piece_color, center, radius)
            pygame.draw.circle(self.screen, (255, 255, 255), center, radius - 2, 2)
            
            # Draw piece name
            if piece_name:
                text = self.piece_font.render(piece_name, True, text_color)
                text_rect = text.get_rect(center=center)
                self.screen.blit(text, text_rect)
    
    def draw_highlight(self, pos: int, highlight_type: str = 'selected') -> None:
        """
        Draw highlight on a position.
        
        Args:
            pos: Board position (0-59)
            highlight_type: Type of highlight ('selected', 'valid_move', 'highlight')
        """
        row = pos // BOARD_COLS
        col = pos % BOARD_COLS
        rect = self.get_cell_rect(row, col)
        
        if highlight_type == 'selected':
            color = COLORS['selected']
            thickness = 4
        elif highlight_type == 'valid_move':
            # Draw green dot in center
            center = rect.center
            radius = 8
            pygame.draw.circle(self.screen, COLORS['valid_move'], center, radius)
            return
        else:  # highlight
            color = COLORS['highlight']
            thickness = 3
        
        pygame.draw.rect(self.screen, color, rect, thickness, border_radius=5)
    
    def draw_highlights(self, positions: List[int], highlight_type: str = 'selected') -> None:
        """
        Draw highlights on multiple positions.
        
        Args:
            positions: List of board positions
            highlight_type: Type of highlight
        """
        for pos in positions:
            self.draw_highlight(pos, highlight_type)
    
    def draw_info_panel(self, current_player: int, turn_count: int, 
                     game_over: bool, winner: int = 0) -> None:
        """
        Draw information panel.
        
        Args:
            current_player: Current player (1=red, -1=black)
            turn_count: Current turn number
            game_over: Whether game is over
            winner: Winner (0=draw, 1=red, -1=black)
        """
        # Background
        panel_rect = pygame.Rect(50, 10, self.width - 100, 25)
        pygame.draw.rect(self.screen, (255, 255, 255), panel_rect, border_radius=5)
        pygame.draw.rect(self.screen, COLORS['border'], panel_rect, 2, border_radius=5)
        
        # Text
        player_text = "红方" if current_player == 1 else "黑方"
        text = f"回合: {turn_count} | 当前: {player_text}"
        
        if game_over:
            if winner == 0:
                text += " | 平局"
            elif winner == 1:
                text += " | 红方获胜!"
            else:
                text += " | 黑方获胜!"
        
        text_surface = self.info_font.render(text, True, COLORS['text'])
        text_rect = text_surface.get_rect(center=panel_rect.center)
        self.screen.blit(text_surface, text_rect)
    
    def update(self) -> None:
        """Update the display."""
        pygame.display.flip()
    
    def quit(self) -> None:
        """Quit pygame."""
        pygame.quit()