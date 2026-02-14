"""
Mixed Arena: Heuristic Bot vs Neural Network AI battles.
Supports various combinations of heuristic and neural players.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple, Optional
from abc import ABC, abstractmethod

import torch
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from models.junqi_resnet import JunqiResNet
from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from utils.config import TrainingConfig
from utils.logger import Logger
from heuristic_bot import HeuristicBot, create_balanced_bot, create_aggressive_bot, create_cautious_bot


class Player(ABC):
    """Abstract base class for players."""
    
    @abstractmethod
    def get_action(self, env, state, current_player: int,
                 legal_mask: np.ndarray, turn_count: int = 0) -> Tuple[int, int, int]:
        """
        Get action for current state.
        
        Args:
            env: JunQi environment
            state: Current board state
            current_player: Current player (1=RED, -1=BLACK)
            legal_mask: Legal action mask
            turn_count: Current turn number
            
        Returns:
            Tuple of (action, from_pos, to_pos)
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Get player name for display."""
        pass


class NeuralPlayer(Player):
    """Neural network player using MCTS."""
    
    def __init__(self, model_path: str, device: str = 'cuda',
                 config: TrainingConfig = None, logger: Logger = None):
        """
        Initialize neural player.
        
        Args:
            model_path: Path to model checkpoint
            device: Device to run on
            config: Training configuration
            logger: Logger instance
        """
        self.model_path = model_path
        self.device = device
        self.config = config or TrainingConfig()
        self.logger = logger
        
        # Initialize encoder
        self.encoder = StateEncoder()
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Create MCTS engine
        self.mcts = MCTSEngine(self.model, self.encoder, self.config, device)
        
        if self.logger:
            self.logger.info(f"NeuralPlayer loaded: {model_path}")
    
    def _load_model(self, checkpoint_path: str) -> JunqiResNet:
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        # Get model configuration from checkpoint
        if 'config' in checkpoint:
            config = checkpoint['config']
            num_channels = config.NUM_CHANNELS
            num_filters = config.NUM_FILTERS
            num_res_blocks = config.NUM_RES_BLOCKS
            num_actions = config.NUM_ACTIONS
        else:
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
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        model.to(self.device)
        
        return model
    
    def get_action(self, env, state, current_player: int,
                 legal_mask: np.ndarray, turn_count: int = 0) -> Tuple[int, int, int]:
        """Get action using MCTS."""
        action, from_pos, to_pos, _ = self.mcts.select_action(
            env, state, current_player, legal_mask, turn_count
        )
        return action, from_pos, to_pos
    
    def get_name(self) -> str:
        """Get player name."""
        return f"Neural ({Path(self.model_path).name})"


class HeuristicPlayer(Player):
    """Heuristic player using MCTS + domain knowledge."""
    
    def __init__(self, heuristic_type: str = 'balanced',
                 num_simulations: int = 200, logger: Logger = None):
        """
        Initialize heuristic player.
        
        Args:
            heuristic_type: Type of heuristic bot (balanced/aggressive/cautious/fast)
            num_simulations: Number of MCTS simulations
            logger: Logger instance
        """
        self.heuristic_type = heuristic_type
        self.num_simulations = num_simulations
        self.logger = logger
        
        # Create heuristic bot
        if heuristic_type == 'balanced':
            self.bot = create_balanced_bot(num_simulations=num_simulations)
        elif heuristic_type == 'aggressive':
            self.bot = create_aggressive_bot(num_simulations=num_simulations)
        elif heuristic_type == 'cautious':
            self.bot = create_cautious_bot(num_simulations=num_simulations)
        elif heuristic_type == 'fast':
            self.bot = HeuristicBot(num_simulations=num_simulations)
        else:
            self.bot = create_balanced_bot(num_simulations=num_simulations)
        
        if self.logger:
            self.logger.info(f"HeuristicPlayer created: {heuristic_type} ({num_simulations} sims)")
    
    def get_action(self, env, state, current_player: int,
                 legal_mask: np.ndarray, turn_count: int = 0) -> Tuple[int, int, int]:
        """Get action using heuristic bot."""
        action, from_pos, to_pos = self.bot.select_action(
            env, state, current_player, legal_mask, turn_count
        )
        return action, from_pos, to_pos
    
    def get_name(self) -> str:
        """Get player name."""
        return f"Heuristic ({self.heuristic_type})"


class MixedArena:
    """
    Arena for mixed battles (Heuristic vs Neural).
    Supports various combinations of player types.
    """
    
    def __init__(self, player1: Player, player2: Player,
                 max_turns: int = 500, logger: Logger = None):
        """
        Initialize Mixed Arena.
        
        Args:
            player1: First player
            player2: Second player
            max_turns: Maximum turns per game
            logger: Logger instance
        """
        self.player1 = player1
        self.player2 = player2
        self.max_turns = max_turns
        self.logger = logger
        
        # Statistics
        self.player1_wins = 0
        self.player2_wins = 0
        self.draws = 0
        self.total_turns = 0
        self.game_history = []
        
        if self.logger:
            self.logger.info(f"Mixed Arena initialized:")
            self.logger.info(f"  Player 1: {player1.get_name()}")
            self.logger.info(f"  Player 2: {player2.get_name()}")
            self.logger.info(f"  Max Turns: {max_turns}")
    
    def battle(self, num_games: int = 20, verbose: bool = True) -> Dict:
        """
        Run battle between two players.
        
        Args:
            num_games: Number of games to play
            verbose: Print progress
            
        Returns:
            Dictionary with battle statistics
        """
        if verbose and self.logger:
            self.logger.info(f"\nStarting battle: {num_games} games")
            self.logger.info(f"Player 1 (RED first): {self.player1.get_name()}")
            self.logger.info(f"Player 2 (BLACK first): {self.player2.get_name()}")
            self.logger.info("=" * 60)
        
        for game_idx in range(num_games):
            # Alternate who goes first
            if game_idx % 2 == 0:
                # Player 1 is RED, Player 2 is BLACK
                result, turns = self._play_game(
                    self.player1, self.player2,
                    player1_first=True
                )
                # Result from Player 1's perspective
                if result == 1:
                    self.player1_wins += 1
                elif result == -1:
                    self.player2_wins += 1
                else:
                    self.draws += 1
            else:
                # Player 2 is RED, Player 1 is BLACK
                result, turns = self._play_game(
                    self.player2, self.player1,
                    player1_first=False
                )
                # Result from Player 1's perspective (inverse)
                if result == 1:
                    self.player2_wins += 1
                elif result == -1:
                    self.player1_wins += 1
                else:
                    self.draws += 1
            
            self.total_turns += turns
            self.game_history.append({
                'game': game_idx + 1,
                'result': result,
                'turns': turns,
                'player1_first': (game_idx % 2 == 0)
            })
            
            # Print progress
            if verbose and self.logger and (game_idx + 1) % 5 == 0:
                self.logger.info(
                    f"  Game {game_idx + 1}/{num_games}: "
                    f"P1={self.player1_wins}, P2={self.player2_wins}, D={self.draws}"
                )
        
        # Calculate statistics
        stats = self._calculate_stats(num_games)
        
        if verbose and self.logger:
            self._print_stats(stats)
        
        return stats
    
    def _play_game(self, player1: Player, player2: Player,
                   player1_first: bool) -> Tuple[int, int]:
        """
        Play a single game between two players.
        
        Args:
            player1: First player
            player2: Second player
            player1_first: If True, player1 is RED; if False, player2 is RED
            
        Returns:
            Tuple of (result, turns) where result is 1, 0, or -1
        """
        env = JunqiWrapper(use_perfect_info=True)
        state, current_player = env.reset()
        
        turns = 0
        
        while not env.is_game_over() and turns < self.max_turns:
            legal_mask = env.get_legal_action_mask(current_player)
            
            if current_player == 1:
                # RED player
                action, from_pos, to_pos = player1.get_action(
                    env, state, current_player, legal_mask, turns
                )
            else:
                # BLACK player
                action, from_pos, to_pos = player2.get_action(
                    env, state, current_player, legal_mask, turns
                )
            
            if action == -1:
                break
            
            # Execute action
            state, current_player, result, done = env.step(from_pos, to_pos)
            turns += 1
        
        # Get winner
        winner = env.get_winner()
        
        # Return result: 1 (RED wins), 0 (draw), -1 (BLACK wins)
        if winner == 0:
            result = 0
        else:
            result = winner
        
        return result, turns
    
    def _calculate_stats(self, num_games: int) -> Dict:
        """Calculate battle statistics."""
        total_games = num_games
        player1_win_rate = self.player1_wins / total_games if total_games > 0 else 0
        player2_win_rate = self.player2_wins / total_games if total_games > 0 else 0
        draw_rate = self.draws / total_games if total_games > 0 else 0
        avg_turns = self.total_turns / total_games if total_games > 0 else 0
        
        # Win rate when playing first
        p1_wins_as_first = sum(1 for g in self.game_history 
                               if g['result'] == 1 and g['player1_first'])
        p1_wins_as_second = sum(1 for g in self.game_history 
                                if g['result'] == 1 and not g['player1_first'])
        
        p2_wins_as_first = sum(1 for g in self.game_history 
                               if g['result'] == -1 and not g['player1_first'])
        p2_wins_as_second = sum(1 for g in self.game_history 
                                if g['result'] == -1 and g['player1_first'])
        
        stats = {
            'total_games': total_games,
            'player1_wins': self.player1_wins,
            'player2_wins': self.player2_wins,
            'draws': self.draws,
            'player1_win_rate': player1_win_rate,
            'player2_win_rate': player2_win_rate,
            'draw_rate': draw_rate,
            'avg_turns': avg_turns,
            'player1_name': self.player1.get_name(),
            'player2_name': self.player2.get_name(),
            'player1_wins_as_first': p1_wins_as_first,
            'player1_wins_as_second': p1_wins_as_second,
            'player2_wins_as_first': p2_wins_as_first,
            'player2_wins_as_second': p2_wins_as_second,
            'winner': self._determine_winner(player1_win_rate, player2_win_rate)
        }
        
        return stats
    
    def _determine_winner(self, p1_rate: float, p2_rate: float) -> str:
        """Determine which player is better."""
        threshold = 0.55  # Need 55% win rate to be considered better
        
        if p1_rate >= threshold:
            return self.player1.get_name()
        elif p2_rate >= threshold:
            return self.player2.get_name()
        elif p1_rate > p2_rate:
            return f"{self.player1.get_name()} (slight edge)"
        elif p2_rate > p1_rate:
            return f"{self.player2.get_name()} (slight edge)"
        else:
            return "Tie"
    
    def _print_stats(self, stats: Dict):
        """Print battle statistics."""
        if not self.logger:
            return
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("BATTLE RESULTS")
        self.logger.info("=" * 60)
        self.logger.info(f"\nPlayer 1: {stats['player1_name']}")
        self.logger.info(f"Player 2: {stats['player2_name']}")
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info("STATISTICS")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Total Games: {stats['total_games']}")
        self.logger.info(f"\nPlayer 1: {stats['player1_wins']} wins ({stats['player1_win_rate']:.2%})")
        self.logger.info(f"  Wins as RED (first): {stats['player1_wins_as_first']}")
        self.logger.info(f"  Wins as BLACK (second): {stats['player1_wins_as_second']}")
        
        self.logger.info(f"\nPlayer 2: {stats['player2_wins']} wins ({stats['player2_win_rate']:.2%})")
        self.logger.info(f"  Wins as RED (first): {stats['player2_wins_as_first']}")
        self.logger.info(f"  Wins as BLACK (second): {stats['player2_wins_as_second']}")
        
        self.logger.info(f"\nDraws: {stats['draws']} ({stats['draw_rate']:.2%})")
        self.logger.info(f"Average Turns: {stats['avg_turns']:.1f}")
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"WINNER: {stats['winner']}")
        self.logger.info(f"{'='*60}\n")
    
    def save_results(self, path: str):
        """Save battle results to file."""
        import json
        
        stats = self._calculate_stats(len(self.game_history))
        
        # Convert to serializable format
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
                'game_history': self.game_history
            }, f, indent=2)
        
        if self.logger:
            self.logger.info(f"Results saved to {path}")


def run_mixed_arena(player1_type: str, player2_type: str,
                  player1_model: str = None, player2_model: str = None,
                  heuristic1_type: str = 'balanced', heuristic2_type: str = 'balanced',
                  num_simulations: int = 200, num_games: int = 20,
                  device: str = 'cuda', save_results: bool = True,
                  results_dir: str = 'arena_mixed_results'):
    """
    Run mixed arena battle.
    
    Args:
        player1_type: Type of player 1 ('neural' or 'heuristic')
        player2_type: Type of player 2 ('neural' or 'heuristic')
        player1_model: Path to model checkpoint (if neural)
        player2_model: Path to model checkpoint (if neural)
        heuristic1_type: Type of heuristic bot (if heuristic)
        heuristic2_type: Type of heuristic bot (if heuristic)
        num_simulations: Number of MCTS simulations for heuristic bots
        num_games: Number of games to play
        device: Device to run on
        save_results: Whether to save results to file
        results_dir: Directory to save results
        
    Returns:
        Dictionary with battle statistics
    """
    # Setup logger
    logger = Logger(name='arena_mixed', log_dir='logs/arena_mixed')
    
    # Validate inputs
    if player1_type == 'neural' and not player1_model:
        raise ValueError("player1_type is 'neural' but player1_model not specified")
    if player2_type == 'neural' and not player2_model:
        raise ValueError("player2_type is 'neural' but player2_model not specified")
    
    # Create players
    if player1_type == 'neural':
        player1 = NeuralPlayer(player1_model, device, logger=logger)
    else:
        player1 = HeuristicPlayer(heuristic1_type, num_simulations, logger=logger)
    
    if player2_type == 'neural':
        player2 = NeuralPlayer(player2_model, device, logger=logger)
    else:
        player2 = HeuristicPlayer(heuristic2_type, num_simulations, logger=logger)
    
    # Create arena
    arena = MixedArena(player1, player2, logger=logger)
    
    # Run battle
    stats = arena.battle(num_games=num_games, verbose=True)
    
    # Save results
    if save_results:
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        timestamp = __import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')
        results_path = f"{results_dir}/arena_mixed_{timestamp}.json"
        arena.save_results(results_path)
    
    return stats


def main():
    """Main entry point for mixed arena."""
    parser = argparse.ArgumentParser(
        description='Mixed Arena: Heuristic Bot vs Neural Network AI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Heuristic Bot vs Neural Network
  python arena_mixed.py --player1-type heuristic --player2-type neural --player2-model checkpoints/LTY.pth
  
  # Neural Network vs Heuristic Bot
  python arena_mixed.py --player1-type neural --player1-model checkpoints/LTY.pth --player2-type heuristic
  
  # Two Heuristic Bots
  python arena_mixed.py --player1-type heuristic --player2-type heuristic --heuristic1-type balanced --heuristic2-type aggressive
  
  # Two Neural Networks (same as arena.py)
  python arena_mixed.py --player1-type neural --player1-model model1.pth --player2-type neural --player2-model model2.pth
        """
    )
    
    # Player types
    parser.add_argument(
        '--player1-type', '-p1t',
        type=str,
        required=True,
        choices=['neural', 'heuristic'],
        help='Type of player 1'
    )
    
    parser.add_argument(
        '--player2-type', '-p2t',
        type=str,
        required=True,
        choices=['neural', 'heuristic'],
        help='Type of player 2'
    )
    
    # Model paths (required for neural players)
    parser.add_argument(
        '--player1-model', '-p1m',
        type=str,
        help='Path to model checkpoint for player 1 (if neural)'
    )
    
    parser.add_argument(
        '--player2-model', '-p2m',
        type=str,
        help='Path to model checkpoint for player 2 (if neural)'
    )
    
    # Heuristic types (for heuristic players)
    parser.add_argument(
        '--heuristic1-type',
        type=str,
        default='balanced',
        choices=['balanced', 'aggressive', 'cautious', 'fast'],
        help='Type of heuristic bot for player 1 (default: balanced)'
    )
    
    parser.add_argument(
        '--heuristic2-type',
        type=str,
        default='balanced',
        choices=['balanced', 'aggressive', 'cautious', 'fast'],
        help='Type of heuristic bot for player 2 (default: balanced)'
    )
    
    # MCTS settings
    parser.add_argument(
        '--num-simulations', '-ns',
        type=int,
        default=200,
        help='Number of MCTS simulations for heuristic bots (default: 200)'
    )
    
    # Battle settings
    parser.add_argument(
        '--games', '-g',
        type=int,
        default=20,
        help='Number of games to play (default: 20)'
    )
    
    parser.add_argument(
        '--device', '-d',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run on (default: cuda)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to file'
    )
    
    parser.add_argument(
        '--results-dir',
        type=str,
        default='arena_mixed_results',
        help='Directory to save results (default: arena_mixed_results)'
    )
    
    parser.add_argument(
        '--max-turns',
        type=int,
        default=500,
        help='Maximum turns per game (default: 500)'
    )
    
    args = parser.parse_args()
    
    # Validate model paths
    if args.player1_type == 'neural' and not Path(args.player1_model).exists():
        print(f"Error: Player 1 model not found: {args.player1_model}")
        sys.exit(1)
    
    if args.player2_type == 'neural' and not Path(args.player2_model).exists():
        print(f"Error: Player 2 model not found: {args.player2_model}")
        sys.exit(1)
    
    # Print configuration
    print("=" * 70)
    print("MIXED ARENA: HEURISTIC VS NEURAL")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Player 1: {args.player1_type}", end='')
    if args.player1_type == 'neural':
        print(f" ({args.player1_model})", end='')
    else:
        print(f" ({args.heuristic1_type})", end='')
    print()
    
    print(f"  Player 2: {args.player2_type}", end='')
    if args.player2_type == 'neural':
        print(f" ({args.player2_model})", end='')
    else:
        print(f" ({args.heuristic2_type})", end='')
    print()
    
    print(f"  Games: {args.games}")
    print(f"  Device: {args.device}")
    if args.player1_type == 'heuristic' or args.player2_type == 'heuristic':
        print(f"  Num Simulations: {args.num_simulations}")
    print(f"  Max Turns: {args.max_turns}")
    print(f"  Save Results: {'Yes' if not args.no_save else 'No'}")
    print(f"  Results Dir: {args.results_dir}")
    print("\n" + "=" * 70 + "\n")
    
    # Run arena battle
    try:
        stats = run_mixed_arena(
            player1_type=args.player1_type,
            player2_type=args.player2_type,
            player1_model=args.player1_model,
            player2_model=args.player2_model,
            heuristic1_type=args.heuristic1_type,
            heuristic2_type=args.heuristic2_type,
            num_simulations=args.num_simulations,
            num_games=args.games,
            device=args.device,
            save_results=not args.no_save,
            results_dir=args.results_dir
        )
        
        # Print summary
        print("\n" + "=" * 70)
        print("BATTLE SUMMARY")
        print("=" * 70)
        print(f"\nWinner: {stats['winner']}")
        print(f"\nPlayer 1 ({stats['player1_name']}): {stats['player1_wins']}/{stats['total_games']} wins ({stats['player1_win_rate']:.2%})")
        print(f"Player 2 ({stats['player2_name']}): {stats['player2_wins']}/{stats['total_games']} wins ({stats['player2_win_rate']:.2%})")
        print(f"Draws: {stats['draws']}/{stats['total_games']} ({stats['draw_rate']:.2%})")
        print(f"\nAverage Turns: {stats['avg_turns']:.1f}")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError during arena battle: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()