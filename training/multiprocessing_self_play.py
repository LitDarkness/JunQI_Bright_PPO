"""
Multiprocessing self-play worker for parallel game generation.
"""

import os
import numpy as np
from typing import Dict, List
import multiprocessing as mp
from functools import partial

from env.junqi_wrapper import JunqiWrapper
from env.state_encoder import StateEncoder
from mcts.mcts_engine import MCTSEngine
from models.junqi_resnet import JunqiResNet
from training.replay_buffer import Transition


def worker_init(config):
    """Initialize worker process."""
    # Import config as global variable
    global worker_config
    worker_config = config
    
    # Set seed based on process ID for diversity
    worker_pid = os.getpid()
    np.random.seed(worker_pid)


def play_single_game(game_idx: int, 
                    device: str = 'cpu',
                    model_state_dict: dict = None,
                    config_dict: dict = None) -> Dict:
    """
    Play a single game in a worker process.
    
    Args:
        game_idx: Game index
        device: Device to use
        model_state_dict: Model state dictionary
        config_dict: Configuration dictionary
        
    Returns:
        Dictionary with game statistics
    """
    try:
        # Create model
        model = JunqiResNet(
            num_channels=config_dict['NUM_CHANNELS'],
            num_filters=config_dict['NUM_FILTERS'],
            num_res_blocks=config_dict['NUM_RES_BLOCKS'],
            num_actions=config_dict['NUM_ACTIONS']
        )
        
        # Load model weights
        if model_state_dict is not None:
            model.load_state_dict(model_state_dict)
        
        model.eval()
        model.to(device)
        
        # Create encoder
        encoder = StateEncoder()
        
        # Create environment
        env = JunqiWrapper(use_perfect_info=True)
        
        # Create a simple config object for MCTS
        from types import SimpleNamespace
        config = SimpleNamespace(**config_dict)
        
        # Create MCTS engine
        mcts = MCTSEngine(model, encoder, config, device)
        
        # Play game
        state, current_player = env.reset()
        transitions = []
        turn_count = 0
        
        red_moves = 0
        black_moves = 0
        
        while not env.is_game_over():
            # Get legal actions
            legal_mask = env.get_legal_action_mask(current_player)
            
            # Get action from MCTS
            action, from_pos, to_pos, visit_counts = mcts.select_action(
                env, state, current_player, legal_mask, turn_count
            )
            
            if action is None:
                break
            
            # Convert visit_counts to probabilities
            total_visits = sum(visit_counts.values())
            action_probs = np.zeros(3600)
            for a, count in visit_counts.items():
                action_probs[a] = count / total_visits
            
            # Encode state
            state_tensor = encoder.encode_state(state, current_player)
            
            # Store transition (will compute value later)
            transitions.append({
                'state': state_tensor,
                'action_probs': action_probs,
                'player': current_player
            })
            
            # Track moves
            if current_player == 1:
                red_moves += 1
            else:
                black_moves += 1
            
            # Execute action
            state, current_player, result, done = env.step(from_pos, to_pos)
            turn_count += 1
        
        # Get winner
        winner = env.get_winner()
        
        # Debug: Log game ending type
        game_end_type = "unknown"
        if winner == 1:
            game_end_type = "RED_WIN"
        elif winner == -1:
            game_end_type = "BLACK_WIN"
        else:
            # Check which type of draw
            if env.no_capture_counter >= 35:
                game_end_type = "FORCED_DRAW_NO_CAPTURE"
            elif env.turn_count >= 200:
                game_end_type = "FORCED_DRAW_MAX_TURNS"
            else:
                game_end_type = "NATURAL_DRAW"
        
        print(f"  [GAME {game_idx}] {game_end_type} | "
              f"Winner: {winner} | Turns: {turn_count} | "
              f"No-capture: {env.no_capture_counter} | Red moves: {red_moves} | Black moves: {black_moves}")
        
        # Compute values for transitions (z = 1 if current player won, -1 if lost, -0.2 if draw)
        # Draw penalty of -0.2 encourages active play instead of passive defense
        transition_list = []
        for trans in transitions:
            if winner == trans['player']:
                value = 1.0  # Victory
            elif winner == 0:
                value = -0.2  # Draw penalty (was 0.0, encourages aggression)
            else:
                value = -1.0  # Defeat
            transition_list.append(Transition(
                state=trans['state'],
                action_probs=trans['action_probs'],
                value=value
            ))
        
        return {
            'game_idx': game_idx,
            'transitions': transition_list,
            'turns': turn_count,
            'red_moves': red_moves,
            'black_moves': black_moves,
            'winner': winner,
            'num_transitions': len(transition_list)
        }
    
    except Exception as e:
        # Return error information
        return {
            'game_idx': game_idx,
            'error': str(e),
            'transitions': [],
            'turns': 0,
            'red_moves': 0,
            'black_moves': 0,
            'winner': 0,
            'num_transitions': 0
        }


class MultiprocessingSelfPlay:
    """Multiprocessing self-play manager."""
    
    def __init__(self, 
                 model,
                 config,
                 num_workers: int = 4,
                 device: str = 'cpu'):
        """
        Initialize multiprocessing self-play.
        
        Args:
            model: Neural network model
            config: Configuration object
            num_workers: Number of worker processes
            device: Device to use for workers
        """
        self.model = model
        self.config = config
        self.num_workers = num_workers
        self.device = device
        
        # Get model state dict (for sharing with workers)
        self.model_state_dict = self.model.state_dict()
        
        # Convert config to dict for pickling
        self.config_dict = {
            'NUM_CHANNELS': config.NUM_CHANNELS,
            'NUM_FILTERS': config.NUM_FILTERS,
            'NUM_RES_BLOCKS': config.NUM_RES_BLOCKS,
            'NUM_ACTIONS': config.NUM_ACTIONS,
            'NUM_SIMULATIONS': config.NUM_SIMULATIONS,
            'C_PUCT': config.C_PUCT,
            'TEMP_THRESHOLD': config.TEMP_THRESHOLD
        }
    
    def play_games(self, num_games: int) -> List[Transition]:
        """
        Play multiple games in parallel.
        
        Args:
            num_games: Number of games to play
            
        Returns:
            List of all transitions
        """
        if self.num_workers == 1:
            # Single process mode (no multiprocessing)
            return self._play_games_single_process(num_games)
        else:
            # Multi-process mode
            return self._play_games_multiprocess(num_games)
    
    def _play_games_single_process(self, num_games: int) -> List[Transition]:
        """Play games in single process mode."""
        from training.self_play import SelfPlayWorker
        
        worker = SelfPlayWorker(self.model, None, self.config, self.device)
        return worker.play_games(num_games)
    
    def _play_games_multiprocess(self, num_games: int) -> List[Transition]:
        """Play games using multiprocessing."""
        import concurrent.futures
        
        all_transitions = []
        
        # Use ProcessPoolExecutor
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.num_workers
        ) as executor:
            # Submit all games
            futures = []
            for game_idx in range(num_games):
                future = executor.submit(
                    play_single_game,
                    game_idx=game_idx,
                    device=self.device,
                    model_state_dict=self.model_state_dict,
                    config_dict=self.config_dict
                )
                futures.append(future)
            
            # Collect results as they complete
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                
                # Check for errors
                if 'error' in result:
                    print(f"Game {result['game_idx']} failed: {result['error']}")
                    continue
                
                # Add transitions
                all_transitions.extend(result['transitions'])
        
        return all_transitions
    
    def play_games_with_stats(self, num_games: int, 
                         progress_interval: int = 4,
                         progress_callback = None) -> Dict:
        """
        Play games and return statistics.
        
        Args:
            num_games: Number of games to play
            progress_interval: Report progress every N games
            progress_callback: Callback function for progress updates
                Signature: callback(completed, total, elapsed, speed, eta, recent_stats)
            
        Returns:
            Dictionary with statistics
        """
        import concurrent.futures
        import time
        
        all_transitions = []
        total_turns = 0
        total_red_moves = 0
        total_black_moves = 0
        wins = 0
        losses = 0
        draws = 0
        completed = 0
        
        start_time = time.time()
        
        # Use ProcessPoolExecutor
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=self.num_workers
        ) as executor:
            # Submit all games
            futures = []
            for game_idx in range(num_games):
                future = executor.submit(
                    play_single_game,
                    game_idx=game_idx,
                    device=self.device,
                    model_state_dict=self.model_state_dict,
                    config_dict=self.config_dict
                )
                futures.append(future)
            
            # Collect results
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                
                # Check for errors
                if 'error' in result:
                    print(f"Game {result['game_idx']} failed: {result['error']}")
                    completed += 1
                    continue
                
                # Collect statistics
                all_transitions.extend(result['transitions'])
                total_turns += result['turns']
                total_red_moves += result['red_moves']
                total_black_moves += result['black_moves']
                
                if result['winner'] == 1:
                    wins += 1
                elif result['winner'] == -1:
                    losses += 1
                else:
                    draws += 1
                
                completed += 1
                
                # Report progress
                if progress_callback and (completed % progress_interval == 0 or completed == num_games):
                    elapsed = time.time() - start_time
                    speed = completed / elapsed if elapsed > 0 else 0
                    eta = (num_games - completed) / speed if speed > 0 else 0
                    
                    recent_stats = {
                        'wins': wins,
                        'losses': losses,
                        'draws': draws,
                        'avg_turns': total_turns / completed if completed > 0 else 0
                    }
                    
                    progress_callback(
                        completed=completed,
                        total=num_games,
                        elapsed=elapsed,
                        speed=speed,
                        eta=eta,
                        recent_stats=recent_stats
                    )
        
        return {
            'transitions': all_transitions,
            'total_turns': total_turns,
            'avg_turns': total_turns / num_games,
            'total_red_moves': total_red_moves,
            'total_black_moves': total_black_moves,
            'wins': wins,
            'losses': losses,
            'draws': draws,
            'num_games': num_games
        }