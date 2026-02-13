"""
Arena for comparing two checkpoints.
Supports head-to-head battles between different model versions.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
from pathlib import Path

from models.junqi_resnet import JunqiResNet
from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from utils.config import TrainingConfig
from utils.logger import Logger


class Arena:
    """
    Arena for comparing two checkpoints.
    Plays games between two models and tracks statistics.
    """
    
    def __init__(self,
                 model1_path: str,
                 model2_path: str,
                 config: TrainingConfig = None,
                 device: str = 'cuda',
                 logger: Logger = None):
        """
        Initialize Arena.
        
        Args:
            model1_path: Path to first model checkpoint
            model2_path: Path to second model checkpoint
            config: Training configuration
            device: Device to run models on
            logger: Logger instance
        """
        self.model1_path = model1_path
        self.model2_path = model2_path
        self.config = config or TrainingConfig()
        self.device = device
        self.logger = logger
        
        # Initialize encoder
        self.encoder = StateEncoder()
        
        # Load models
        self.model1, self.model1_info = self._load_model(model1_path)
        self.model2, self.model2_info = self._load_model(model2_path)
        
        # Create MCTS engines for both models
        self.mcts1 = MCTSEngine(self.model1, self.encoder, self.config, self.device)
        self.mcts2 = MCTSEngine(self.model2, self.encoder, self.config, self.device)
        
        # Statistics
        self.model1_wins = 0
        self.model2_wins = 0
        self.draws = 0
        self.total_turns = 0
        self.game_history = []
        
        if self.logger:
            self.logger.info(f"Arena initialized:")
            self.logger.info(f"  Model 1: {model1_path}")
            self.logger.info(f"  Model 2: {model2_path}")
            self.logger.info(f"  Device: {device}")
    
    def _load_model(self, checkpoint_path: str) -> Tuple[JunqiResNet, Dict]:
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Tuple of (model, info_dict)
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Get model configuration from checkpoint
        if 'config' in checkpoint:
            config = checkpoint['config']
            num_channels = config.NUM_CHANNELS
            num_filters = config.NUM_FILTERS
            num_res_blocks = config.NUM_RES_BLOCKS
            num_actions = config.NUM_ACTIONS
        else:
            # Use default configuration
            num_channels = 19
            num_filters = 128
            num_res_blocks = 4
            num_actions = 3600
        
        # Create model
        model = JunqiResNet(
            num_channels=num_channels,
            num_filters=num_filters,
            num_res_blocks=num_res_blocks,
            num_actions=num_actions
        )
        
        # Load state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(self.device)
        
        # Extract info
        info = {
            'epoch': checkpoint.get('epoch', 0),
            'iteration': checkpoint.get('iteration', 0),
            'best_win_rate': checkpoint.get('best_win_rate', None),
            'path': checkpoint_path
        }
        
        return model, info
    
    def battle(self,
               num_games: int = 20,
               max_turns: int = 500,
               verbose: bool = True) -> Dict:
        """
        Run battle between two models.
        
        Args:
            num_games: Number of games to play
            max_turns: Maximum turns per game
            verbose: Print progress
            
        Returns:
            Dictionary with battle statistics
        """
        if verbose and self.logger:
            self.logger.info(f"\nStarting battle: {num_games} games")
            self.logger.info(f"Model 1 (RED first): {self.model1_path}")
            self.logger.info(f"Model 2 (BLACK first): {self.model2_path}")
            self.logger.info("=" * 60)
        
        for game_idx in range(num_games):
            # Alternate who goes first
            if game_idx % 2 == 0:
                # Model 1 is RED (first), Model 2 is BLACK (second)
                result, turns = self._play_game(
                    self.mcts1, self.mcts2,
                    player1_model=self.model1,
                    player2_model=self.model2,
                    max_turns=max_turns
                )
                # Result from Model 1's perspective
                if result == 1:
                    self.model1_wins += 1
                elif result == -1:
                    self.model2_wins += 1
                else:
                    self.draws += 1
            else:
                # Model 2 is RED (first), Model 1 is BLACK (second)
                result, turns = self._play_game(
                    self.mcts2, self.mcts1,
                    player1_model=self.model2,
                    player2_model=self.model1,
                    max_turns=max_turns
                )
                # Result from Model 1's perspective (inverse)
                if result == 1:
                    self.model2_wins += 1
                elif result == -1:
                    self.model1_wins += 1
                else:
                    self.draws += 1
            
            self.total_turns += turns
            self.game_history.append({
                'game': game_idx + 1,
                'result': result,
                'turns': turns,
                'model1_first': (game_idx % 2 == 0)
            })
            
            # Print progress
            if verbose and self.logger and (game_idx + 1) % 5 == 0:
                self.logger.info(
                    f"  Game {game_idx + 1}/{num_games}: "
                    f"M1={self.model1_wins}, M2={self.model2_wins}, D={self.draws}"
                )
        
        # Calculate statistics
        stats = self._calculate_stats(num_games)
        
        if verbose and self.logger:
            self._print_stats(stats)
        
        return stats
    
    def _play_game(self,
                   mcts1: MCTSEngine,
                   mcts2: MCTSEngine,
                   player1_model,
                   player2_model,
                   max_turns: int = 500) -> Tuple[int, int]:
        """
        Play a single game between two models.
        
        Args:
            mcts1: MCTS engine for player 1 (RED, goes first)
            mcts2: MCTS engine for player 2 (BLACK, goes second)
            player1_model: Neural network for player 1
            player2_model: Neural network for player 2
            max_turns: Maximum turns
            
        Returns:
            Tuple of (result, turns) where result is 1, 0, or -1
        """
        env = JunqiWrapper(use_perfect_info=True)
        state, current_player = env.reset()
        
        turns = 0
        
        while not env.is_game_over() and turns < max_turns:
            legal_mask = env.get_legal_action_mask(current_player)
            
            if current_player == 1:
                # RED player
                action, from_pos, to_pos, _ = mcts1.select_action(
                    env, state, current_player, legal_mask, turns
                )
            else:
                # BLACK player
                action, from_pos, to_pos, _ = mcts2.select_action(
                    env, state, current_player, legal_mask, turns
                )
            
            if action is None:
                break
            
            # Execute action
            state, current_player, result, done = env.step(from_pos, to_pos)
            turns += 1
        
        # Get winner
        winner = env.get_winner()
        
        # Return result: 1 (RED wins), 0 (draw), -1 (BLACK wins)
        if winner == 0:
            result = 0  # Draw
        else:
            result = winner
        
        return result, turns
    
    def _calculate_stats(self, num_games: int) -> Dict:
        """
        Calculate battle statistics.
        
        Args:
            num_games: Total number of games played
            
        Returns:
            Dictionary with statistics
        """
        total_games = num_games
        model1_win_rate = self.model1_wins / total_games if total_games > 0 else 0
        model2_win_rate = self.model2_wins / total_games if total_games > 0 else 0
        draw_rate = self.draws / total_games if total_games > 0 else 0
        avg_turns = self.total_turns / total_games if total_games > 0 else 0
        
        # Win rate when playing first
        m1_wins_as_first = sum(1 for g in self.game_history 
                               if g['result'] == 1 and g['model1_first'])
        m1_wins_as_second = sum(1 for g in self.game_history 
                                if g['result'] == 1 and not g['model1_first'])
        
        m2_wins_as_first = sum(1 for g in self.game_history 
                               if g['result'] == -1 and not g['model1_first'])
        m2_wins_as_second = sum(1 for g in self.game_history 
                                if g['result'] == -1 and g['model1_first'])
        
        stats = {
            'total_games': total_games,
            'model1_wins': self.model1_wins,
            'model2_wins': self.model2_wins,
            'draws': self.draws,
            'model1_win_rate': model1_win_rate,
            'model2_win_rate': model2_win_rate,
            'draw_rate': draw_rate,
            'avg_turns': avg_turns,
            'model1_info': self.model1_info,
            'model2_info': self.model2_info,
            'model1_wins_as_first': m1_wins_as_first,
            'model1_wins_as_second': m1_wins_as_second,
            'model2_wins_as_first': m2_wins_as_first,
            'model2_wins_as_second': m2_wins_as_second,
            'winner': self._determine_winner(model1_win_rate, model2_win_rate)
        }
        
        return stats
    
    def _determine_winner(self, m1_rate: float, m2_rate: float) -> str:
        """
        Determine which model is better.
        
        Args:
            m1_rate: Model 1 win rate
            m2_rate: Model 2 win rate
            
        Returns:
            String indicating winner
        """
        threshold = 0.55  # Need 55% win rate to be considered better
        
        if m1_rate >= threshold:
            return "Model 1"
        elif m2_rate >= threshold:
            return "Model 2"
        elif m1_rate > m2_rate:
            return "Model 1 (slight edge)"
        elif m2_rate > m1_rate:
            return "Model 2 (slight edge)"
        else:
            return "Tie"
    
    def _print_stats(self, stats: Dict):
        """
        Print battle statistics.
        
        Args:
            stats: Statistics dictionary
        """
        if not self.logger:
            return
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("BATTLE RESULTS")
        self.logger.info("=" * 60)
        self.logger.info(f"\nModel 1: {self.model1_path}")
        if self.model1_info['epoch']:
            self.logger.info(f"  Epoch: {self.model1_info['epoch']}")
        if self.model1_info['iteration']:
            self.logger.info(f"  Iteration: {self.model1_info['iteration']}")
        
        self.logger.info(f"\nModel 2: {self.model2_path}")
        if self.model2_info['epoch']:
            self.logger.info(f"  Epoch: {self.model2_info['epoch']}")
        if self.model2_info['iteration']:
            self.logger.info(f"  Iteration: {self.model2_info['iteration']}")
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info("STATISTICS")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Total Games: {stats['total_games']}")
        self.logger.info(f"\nModel 1: {stats['model1_wins']} wins ({stats['model1_win_rate']:.2%})")
        self.logger.info(f"  Wins as RED (first): {stats['model1_wins_as_first']}")
        self.logger.info(f"  Wins as BLACK (second): {stats['model1_wins_as_second']}")
        
        self.logger.info(f"\nModel 2: {stats['model2_wins']} wins ({stats['model2_win_rate']:.2%})")
        self.logger.info(f"  Wins as RED (first): {stats['model2_wins_as_first']}")
        self.logger.info(f"  Wins as BLACK (second): {stats['model2_wins_as_second']}")
        
        self.logger.info(f"\nDraws: {stats['draws']} ({stats['draw_rate']:.2%})")
        self.logger.info(f"Average Turns: {stats['avg_turns']:.1f}")
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"WINNER: {stats['winner']}")
        self.logger.info(f"{'='*60}\n")
    
    def save_results(self, path: str):
        """
        Save battle results to file.
        
        Args:
            path: Path to save results
        """
        import json
        
        stats = self._calculate_stats(len(self.game_history))
        
        # Convert numpy types to Python types for JSON serialization
        stats_serializable = {}
        for key, value in stats.items():
            if isinstance(value, np.floating):
                stats_serializable[key] = float(value)
            elif isinstance(value, np.integer):
                stats_serializable[key] = int(value)
            else:
                stats_serializable[key] = value
        
        with open(path, 'w') as f:
            json.dump({
                'stats': stats_serializable,
                'game_history': self.game_history,
                'model1_path': self.model1_path,
                'model2_path': self.model2_path
            }, f, indent=2)
        
        if self.logger:
            self.logger.info(f"Results saved to {path}")


def run_arena(model1_path: str,
              model2_path: str,
              num_games: int = 20,
              device: str = 'cuda',
              save_results: bool = True,
              results_dir: str = 'arena_results'):
    """
    Run arena comparison between two models.
    
    Args:
        model1_path: Path to first model checkpoint
        model2_path: Path to second model checkpoint
        num_games: Number of games to play
        device: Device to run on
        save_results: Whether to save results to file
        results_dir: Directory to save results
        
    Returns:
        Dictionary with battle statistics
    """
    # Setup logger
    logger = Logger(name='arena', log_dir='logs/arena')
    
    # Create Arena
    arena = Arena(
        model1_path=model1_path,
        model2_path=model2_path,
        device=device,
        logger=logger
    )
    
    # Run battle
    stats = arena.battle(num_games=num_games, verbose=True)
    
    # Save results
    if save_results:
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = f"{results_dir}/arena_{timestamp}.json"
        arena.save_results(results_path)
    
    return stats


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description='Run arena battle between two checkpoints')
    parser.add_argument('--model1', type=str, required=True,
                       help='Path to first model checkpoint')
    parser.add_argument('--model2', type=str, required=True,
                       help='Path to second model checkpoint')
    parser.add_argument('--games', type=int, default=20,
                       help='Number of games to play (default: 20)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to run on (default: cuda)')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save results to file')
    
    args = parser.parse_args()
    
    stats = run_arena(
        model1_path=args.model1,
        model2_path=args.model2,
        num_games=args.games,
        device=args.device,
        save_results=not args.no_save
    )