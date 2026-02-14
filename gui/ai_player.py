"""
AI player for JunQi GUI.
Supports random strategy, neural network + MCTS, and heuristic bot.
"""

import torch
import numpy as np
import random
from typing import Tuple, Optional
from enum import Enum
import sys
sys.path.insert(0, '.')
import JunqiEnv

from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from utils.config import QuickRunConfig
from heuristic_bot import HeuristicBot, create_balanced_bot, create_aggressive_bot


class AIStrategy(Enum):
    """AI strategy types."""
    RANDOM = "random"
    NEURAL = "neural"
    HEURISTIC = "heuristic"


class AIPlayer:
    """AI player for JunQi."""
    
    def __init__(self, 
                 model_path: Optional[str] = None, 
                 device: str = 'cpu',
                 strategy: AIStrategy = AIStrategy.RANDOM):
        """
        Initialize AI player.
        
        Args:
            model_path: Path to trained model checkpoint (None for random)
            device: Device to run model on
            strategy: AI strategy to use
        """
        self.model_path = model_path
        self.device = device
        self.strategy = strategy
        self.use_model = (strategy == AIStrategy.NEURAL) and model_path is not None
        self.use_rule_bot = False  # Deprecated: use HEURISTIC instead
        self.use_heuristic_bot = (strategy == AIStrategy.HEURISTIC)
        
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
        elif self.use_heuristic_bot:
            # Initialize heuristic bot
            self.heuristic_bot = create_balanced_bot(num_simulations=200)
            self.model = None
            self.mcts = None
            self.encoder = None
            self.rule_bot = None
            print("AI using heuristic MCTS strategy")
        else:
            # Random strategy
            self.model = None
            self.encoder = None
            self.config = None
            self.mcts = None
            self.heuristic_bot = None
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
        elif self.use_heuristic_bot:
            return self._get_heuristic_action(env)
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
    
    def _get_heuristic_action(self, env: JunqiEnv.JunqiEnvironment) -> Tuple[int, int]:
        """
        Get action from heuristic bot.
        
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
        
        # Use heuristic bot to select action
        turn_count = env.get_turn_count()
        action, from_pos, to_pos = self.heuristic_bot.select_action(
            env, state, current_player, legal_mask_np, turn_count
        )
        
        return from_pos, to_pos
    
    
    def is_using_model(self) -> bool:
        """Check if AI is using a trained model."""
        return self.use_model
    
    def get_model_info(self) -> dict:
        """
        Get information about AI model.
        
        Returns:
            Dict with model info
        """
        if self.use_heuristic_bot:
            return {
                'using_model': False,
                'strategy': 'heuristic',
                'strategy_name': '启发式 MCTS Bot',
                'num_simulations': self.heuristic_bot.num_simulations,
                'c_puct': self.heuristic_bot.c_puct
            }
        elif not self.use_model:
            return {
                'using_model': False,
                'strategy': 'random',
                'strategy_name': '随机策略'
            }
        
        num_params = sum(p.numel() for p in self.model.parameters())
        return {
            'using_model': True,
            'model_path': self.model_path,
            'device': self.device,
            'num_parameters': num_params,
            'strategy': 'neural_network + mcts',
            'strategy_name': f'神经网络 ({num_params:,}参数)'
        }
