"""
Main window for JunQi GUI.
Handles user interface, controls, and game modes.
"""

import pygame
import sys
import time
from typing import Optional, Tuple
from enum import Enum
import torch

from .renderer import BoardRenderer
from .game import GameEngine
from .ai_player import AIPlayer


class GameMode(Enum):
    """Game modes."""
    TWO_PLAYER = "双人手动"
    PLAYER_VS_AI = "人机对战"
    AI_VS_AI = "AI对战"


class MainWindow:
    """Main window for JunQi GUI."""
    
    def __init__(self):
        """Initialize main window."""
        # Initialize renderer
        self.renderer = BoardRenderer()
        
        # Initialize game engine
        self.game = GameEngine(use_perfect_info=True)
        
        # AI players
        self.ai_red = None
        self.ai_black = None
        self.player_as_red = True  # Player plays as red in player vs AI mode
        
        # Game mode
        self.game_mode = GameMode.TWO_PLAYER
        
        # Animation state
        self.animating = False
        self.animation_start = 0
        self.animation_duration = 0.3  # seconds
        self.anim_from_pos = None
        self.anim_to_pos = None
        self.anim_piece = None
        
        # Auto-play for AI mode
        self.auto_play_delay = 1.0  # seconds between AI moves
        self.last_ai_move = 0
        
        # UI elements
        self.buttons = []
        self._init_buttons()
        
        # Running state
        self.running = True
        
        print("GUI initialized successfully")
        print(f"Game mode: {self.game_mode.value}")
        print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    
    def _init_buttons(self):
        """Initialize control buttons."""
        button_y = self.renderer.height - 60
        button_width = 100
        button_height = 35
        button_gap = 10
        start_x = 50
        
        # Button definitions
        self.buttons = [
            {'name': 'reset', 'text': '重新开始', 'rect': pygame.Rect(start_x, button_y, button_width, button_height)},
            {'name': 'undo', 'text': '上一步', 'rect': pygame.Rect(start_x + (button_width + button_gap) * 1, button_y, button_width, button_height)},
            {'name': 'redo', 'text': '下一步', 'rect': pygame.Rect(start_x + (button_width + button_gap) * 2, button_y, button_width, button_height)},
            {'name': 'mode', 'text': '模式: 双人', 'rect': pygame.Rect(start_x + (button_width + button_gap) * 3, button_y, 150, button_height)},
        ]
    
    def _draw_button(self, button: dict, enabled: bool = True):
        """
        Draw a button.
        
        Args:
            button: Button dictionary
            enabled: Whether button is enabled
        """
        rect = button['rect']
        
        # Button color based on enabled state
        if enabled:
            color = (70, 130, 180)
            text_color = (255, 255, 255)
        else:
            color = (150, 150, 150)
            text_color = (200, 200, 200)
        
        # Draw button
        pygame.draw.rect(self.renderer.screen, color, rect, border_radius=5)
        pygame.draw.rect(self.renderer.screen, (50, 50, 50), rect, 2, border_radius=5)
        
        # Draw text
        text = self.renderer.info_font.render(button['text'], True, text_color)
        text_rect = text.get_rect(center=rect.center)
        self.renderer.screen.blit(text, text_rect)
    
    def _draw_buttons(self):
        """Draw all control buttons."""
        game_info = self.game.get_game_info()
        
        for button in self.buttons:
            if button['name'] == 'undo':
                enabled = self.game.can_undo()
            elif button['name'] == 'redo':
                enabled = self.game.can_redo()
            elif button['name'] == 'mode':
                enabled = not self.animating and not self.game.game_over
            else:  # reset
                enabled = not self.animating
            
            self._draw_button(button, enabled)
    
    def _draw_ai_info(self):
        """Draw AI information."""
        if self.game_mode == GameMode.AI_VS_AI:
            info_text = "AI对战模式 (自动进行中...)"
        elif self.game_mode == GameMode.PLAYER_VS_AI:
            if self.player_as_red:
                ai_info = self.ai_black.get_model_info() if self.ai_black else None
            else:
                ai_info = self.ai_red.get_model_info() if self.ai_red else None
            
            if ai_info and ai_info['using_model']:
                info_text = f"AI: 神经网络 ({ai_info['num_parameters']:,}参数)"
            else:
                info_text = "AI: 随机策略"
        else:
            info_text = ""
        
        if info_text:
            text = self.renderer.small_font.render(info_text, True, (100, 100, 100))
            text_rect = text.get_rect(bottomleft=(50, self.renderer.height - 70))
            self.renderer.screen.blit(text, text_rect)
    
    def _handle_click(self, pos: Tuple[int, int]):
        """
        Handle mouse click.
        
        Args:
            pos: Mouse (x, y) position
        """
        # Check button clicks
        for button in self.buttons:
            if button['rect'].collidepoint(pos):
                self._handle_button_click(button['name'])
                return
        
        # Check board clicks
        board_pos = self.renderer.get_pos_from_coords(pos[0], pos[1])
        if board_pos is not None:
            self._handle_board_click(board_pos)
    
    def _handle_button_click(self, button_name: str):
        """
        Handle button click.
        
        Args:
            button_name: Name of button clicked
        """
        if button_name == 'reset':
            self.game.reset()
            print("Game reset")
        
        elif button_name == 'undo':
            if self.game.undo_move():
                print("Undo successful")
            else:
                print("Cannot undo")
        
        elif button_name == 'redo':
            if self.game.redo_move():
                print("Redo successful")
            else:
                print("Cannot redo")
        
        elif button_name == 'mode':
            self._cycle_game_mode()
    
    def _cycle_game_mode(self):
        """Cycle through game modes."""
        modes = list(GameMode)
        current_idx = modes.index(self.game_mode)
        next_idx = (current_idx + 1) % len(modes)
        self.game_mode = modes[next_idx]
        
        # Update mode button text
        mode_text = f"模式: {self.game_mode.value}"
        self.buttons[3]['text'] = mode_text
        
        # Update AI players based on mode
        self._update_ai_players()
        
        # Reset game
        self.game.reset()
        
        print(f"Game mode changed to: {self.game_mode.value}")
    
    def _update_ai_players(self):
        """Update AI players based on current mode."""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if self.game_mode == GameMode.TWO_PLAYER:
            self.ai_red = None
            self.ai_black = None
        
        elif self.game_mode == GameMode.PLAYER_VS_AI:
            # Player vs AI: initialize one AI
            # For simplicity, use random AI (can load model later)
            self.ai_black = AIPlayer(model_path=None, device=device)
            self.ai_red = None
            print(f"Player vs AI mode: Player as {'Red' if self.player_as_red else 'Black'}")
        
        elif self.game_mode == GameMode.AI_VS_AI:
            # AI vs AI: initialize both AIs
            self.ai_red = AIPlayer(model_path=None, device=device)
            self.ai_black = AIPlayer(model_path=None, device=device)
            print("AI vs AI mode initialized")
    
    def _handle_board_click(self, pos: int):
        """
        Handle click on board position.
        
        Args:
            pos: Board position (0-59)
        """
        # Ignore clicks during animation
        if self.animating:
            return
        
        # Ignore clicks if game over
        if self.game.game_over:
            return
        
        # Ignore AI moves
        if self.game_mode == GameMode.AI_VS_AI:
            return
        if self.game_mode == GameMode.PLAYER_VS_AI:
            # Check if it's player's turn
            current_player = self.game.current_player
            is_player_turn = (self.player_as_red and current_player == 1) or (not self.player_as_red and current_player == -1)
            if not is_player_turn:
                return
        
        # Handle selection
        if self.game.selected_pos is None:
            # Try to select piece
            if self.game.select_piece(pos):
                print(f"Selected piece at position {pos}")
        else:
            # Try to move
            if pos == self.game.selected_pos:
                # Clicked same piece: deselect
                self.game.deselect()
                print("Deselected piece")
            else:
                # Try to move to this position
                temp_move = self.game.selected_pos
                if self.game.make_move(self.game.selected_pos, pos):
                    print(f"Moved from {temp_move} to {pos}")
                else:
                    # Invalid move: try to select new piece
                    if self.game.select_piece(pos):
                        print(f"Selected piece at position {pos}")
                    else:
                        self.game.deselect()
    
    def _start_animation(self, from_pos: int, to_pos: int, piece: int):
        """
        Start move animation.
        
        Args:
            from_pos: Starting position
            to_pos: Target position
            piece: Piece type
        """
        self.animating = True
        self.animation_start = time.time()
        self.anim_from_pos = from_pos
        self.anim_to_pos = to_pos
        self.anim_piece = piece
    
    def _update_animation(self):
        """Update animation state."""
        if not self.animating:
            return False
        
        elapsed = time.time() - self.animation_start
        
        if elapsed >= self.animation_duration:
            # Animation complete
            self.animating = False
            return True
        
        return False
    
    def _draw_animation(self):
        """Draw moving piece during animation."""
        if not self.animating:
            return
        
        elapsed = time.time() - self.animation_start
        progress = min(elapsed / self.animation_duration, 1.0)
        
        # Get positions
        from_row = self.anim_from_pos // 5
        from_col = self.anim_from_pos % 5
        to_row = self.anim_to_pos // 5
        to_col = self.anim_to_pos % 5
        
        from_rect = self.renderer.get_cell_rect(from_row, from_col)
        to_rect = self.renderer.get_cell_rect(to_row, to_col)
        
        # Interpolate position
        current_x = from_rect.centerx + (to_rect.centerx - from_rect.centerx) * progress
        current_y = from_rect.centery + (to_rect.centery - from_rect.centery) * progress
        
        # Draw moving piece
        radius = 20
        if self.anim_piece > 0:
            color = (220, 50, 50)
            text_color = (255, 255, 255)
        else:
            color = (50, 50, 50)
            text_color = (255, 255, 255)
        
        pygame.draw.circle(self.renderer.screen, color, (int(current_x), int(current_y)), radius)
        pygame.draw.circle(self.renderer.screen, (255, 255, 255), (int(current_x), int(current_y)), radius - 2, 2)
    
    def _handle_ai_move(self):
        """Handle AI move in appropriate modes."""
        current_time = time.time()
        
        # Check if it's AI's turn
        if self.game.game_over:
            return
        
        current_player = self.game.current_player
        
        # Player vs AI mode
        if self.game_mode == GameMode.PLAYER_VS_AI:
            is_player_turn = (self.player_as_red and current_player == 1) or (not self.player_as_red and current_player == -1)
            
            if not is_player_turn:
                # AI's turn
                if current_time - self.last_ai_move >= self.auto_play_delay and not self.animating:
                    ai = self.ai_black if self.player_as_red else self.ai_red
                    from_pos, to_pos = ai.get_action(self.game.env)
                    
                    if from_pos is not None and to_pos is not None:
                        print(f"AI moves: {from_pos} -> {to_pos}")
                        if self.game.make_move(from_pos, to_pos):
                            piece = self.game.get_state()[to_pos]
                            self._start_animation(from_pos, to_pos, piece)
                        self.last_ai_move = current_time
        
        # AI vs AI mode
        elif self.game_mode == GameMode.AI_VS_AI:
            if current_time - self.last_ai_move >= self.auto_play_delay and not self.animating:
                ai = self.ai_red if current_player == 1 else self.ai_black
                from_pos, to_pos = ai.get_action(self.game.env)
                
                if from_pos is not None and to_pos is not None:
                    print(f"AI {('Red' if current_player == 1 else 'Black')} moves: {from_pos} -> {to_pos}")
                    if self.game.make_move(from_pos, to_pos):
                        piece = self.game.get_state()[to_pos]
                        self._start_animation(from_pos, to_pos, piece)
                    self.last_ai_move = current_time
    
    def run(self):
        """Main game loop."""
        print("Starting main game loop...")
        
        while self.running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        self._handle_click(event.pos)
                    elif event.button == 3:  # Right click
                        # Deselect on right click
                        if self.game.selected_pos is not None:
                            self.game.deselect()
                            print("Deselected piece (right click)")
            
            # Update AI moves
            self._handle_ai_move()
            
            # Update animation
            self._update_animation()
            
            # Get game info
            game_info = self.game.get_game_info()
            
            # Draw board
            self.renderer.draw_board(self.game.get_state())
            
            # Draw highlights
            if not self.animating:
                # Show selected piece
                if self.game.selected_pos is not None:
                    self.renderer.draw_highlight(self.game.selected_pos, 'selected')
                    
                    # Show valid moves
                    valid_moves = self.game.get_possible_moves(self.game.selected_pos)
                    for move_pos in valid_moves:
                        self.renderer.draw_highlight(move_pos, 'valid_move')
            
            # Draw animation if active
            if self.animating:
                self._draw_animation()
            
            # Draw info panel
            self.renderer.draw_info_panel(
                game_info['current_player'],
                game_info['turn_count'],
                game_info['game_over'],
                game_info['winner']
            )
            
            # Draw buttons
            self._draw_buttons()
            
            # Draw AI info
            self._draw_ai_info()
            
            # Update display
            self.renderer.update()
            
            # Cap framerate
            pygame.time.Clock().tick(60)
        
        print("Game loop ended")
    
    def quit(self):
        """Quit the GUI."""
        self.running = False
        self.renderer.quit()
        print("GUI quit successfully")


def main():
    """Main entry point."""
    window = MainWindow()
    
    try:
        window.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    finally:
        window.quit()


if __name__ == "__main__":
    main()