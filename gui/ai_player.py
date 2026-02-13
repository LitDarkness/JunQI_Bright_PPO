"""
AI player for JunQi GUI.
Supports random strategy and neural network + MCTS.
"""

import torch
import numpy as np
import random
from typing import Tuple, Optional
import sys
sys.path.insert(0, '.')
import JunqiEnv

from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from utils.config import QuickRunConfig


class AIPlayer:
    """AI player for JunQi."""
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'cpu'):
        """
        Initialize AI player.
        
        Args:
            model_path: Path to trained model checkpoint (None for random)
            device: Device to run model on
        """
        self.model_path = model_path
        self.device = device
        self.use_model = model_path is not None
        
        # Load model if path provided
        if self.use_model:
            from models.junqi_resnet import JunqiResNet
            self.model = JunqiResNet(
                num_channels=19,
                num_filters=64,
                num_res_blocks=2,
                num_actions=3600
            )
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model.to(device)
            
            # Initialize MCTS
            self.encoder = StateEncoder()
            self.config = QuickRunConfig()
            self.mcts = MCTSEngine(self.model, self.encoder, self.config, device)
            
            print(f"AI Model loaded from: {model_path}")
        else:
            self.model = None
            self.encoder = None
            self.config = None
            self.mcts = None
            print("AI using random strategy")
    
    def get_action(self, env: JunqiEnv.JunqiEnvironment) -> Tuple[int, int]:
        """
        Get action from AI.
        
        Args:
            env: Game environment
            
        Returns:
            Tuple of (from_pos, to_pos)
        """
        if self.use_model and self.mcts is not None:
            return self._get_model_action(env)
        else:
            return self._get_random_action(env)
    
    def _get_random_action(self, env: JunqiEnv.JunqiEnvironment) -> Tuple[int, int]:
        """
        Get random action.
        
        Args:
            env: Game environment
            
        Returns:
            Tuple of (from_pos, to_pos)
        """
        current_player = env.get_current_player()
        legal_mask = env.get_legal_action_mask(current_player)
        
        # Get legal actions
        legal_indices = [i for i, m in enumerate(legal_mask) if m]
        
        if not legal_indices:
            return None, None
        
        # Random choice
        action_idx = random.choice(legal_indices)
        from_pos = action_idx // 60
        to_pos = action_idx % 60
        
        return from_pos, to_pos
    
    def _get_model_action(self, env: JunqiEnv.JunqiEnvironment) -> Tuple[int, int]:
        """
        Get action from model + MCTS.
        
        Args:
            env: Game environment
            
        Returns:
            Tuple of (from_pos, to_pos)
        """
        current_player = env.get_current_player()
        state = env.get_perfect_state()
        legal_mask = env.get_legal_action_mask(current_player)
        legal_mask_np = np.array(legal_mask)
        
        # Check if there are legal moves
        if legal_mask_np.sum() == 0:
            return None, None
        
        # Use MCTS to select action
        turn_count = env.get_turn_count()
        action, from_pos, to_pos = self.mcts.select_action(
            env, state, current_player, legal_mask_np, turn_count
        )
        
        return from_pos, to_pos
    
    def is_using_model(self) -> bool:
        """Check if AI is using a trained model."""
        return self.use_model
    
    def get_model_info(self) -> dict:
        """
        Get information about the AI model.
        
        Returns:
            Dict with model info
        """
        if not self.use_model:
            return {
                'using_model': False,
                'strategy': 'random'
            }
        
        num_params = sum(p.numel() for p in self.model.parameters())
        return {
            'using_model': True,
            'model_path': self.model_path,
            'device': self.device,
            'num_parameters': num_params,
            'strategy': 'neural_network + mcts'
        }