"""
Debug script to trace is_virtual state changes during training.
This helps identify where the counter is being polluted.
"""

from env.junqi_wrapper import JunqiWrapper
from mcts.mcts_engine import MCTSEngine
from models.junqi_resnet import JunqiResNet
from env.state_encoder import StateEncoder
from utils.config import TrainingConfig
import torch


def trace_virtual_mode():
    """Trace is_virtual state throughout a game."""
    print("=" * 70)
    print("开始追踪 is_virtual 状态变化")
    print("=" * 70)
    
    # Initialize
    config = TrainingConfig()
    model = JunqiResNet(
        num_channels=config.NUM_CHANNELS,
        num_filters=config.NUM_FILTERS,
        num_res_blocks=config.NUM_RES_BLOCKS,
        num_actions=config.NUM_ACTIONS
    )
    encoder = StateEncoder()
    env = JunqiWrapper(use_perfect_info=True)
    mcts = MCTSEngine(model, encoder, config, device='cpu')
    
    # Reset
    state, player = env.reset()
    print(f"\n1. reset() 后:")
    print(f"   is_virtual = {env.is_virtual}")
    print(f"   no_capture_counter = {env.no_capture_counter}")
    print(f"   piece_count = {env.piece_count_before_step}")
    
    # Game loop
    for turn in range(5):
        print(f"\n{'=' * 70}")
        print(f"Turn {turn + 1}")
        print(f"{'=' * 70}")
        
        # Before MCTS
        print(f"\nA. 游戏状态:")
        print(f"   is_virtual = {env.is_virtual}")
        print(f"   no_capture_counter = {env.no_capture_counter}")
        print(f"   turn_count = {env.get_turn_count()}")
        
        # Get legal actions
        legal_mask = env.get_legal_action_mask(player)
        print(f"\nB. 获取合法动作:")
        print(f"   is_virtual = {env.is_virtual}")
        print(f"   legal_actions = {legal_mask.sum()}")
        
        # MCTS search
        print(f"\nC. MCTS 搜索:")
        print(f"   搜索前 is_virtual = {env.is_virtual}")
        print(f"   搜索前 no_capture_counter = {env.no_capture_counter}")
        
        action, from_pos, to_pos = mcts.select_action(
            env, state, player, legal_mask, turn
        )
        
        print(f"   搜索后 is_virtual = {env.is_virtual}")
        print(f"   搜索后 no_capture_counter = {env.no_capture_counter}")
        print(f"   选择的动作: {action} (from {from_pos} to {to_pos})")
        
        if action is None:
            print("\n   无合法动作，游戏结束")
            break
        
        # Execute action
        print(f"\nD. 执行真实动作:")
        print(f"   执行前 is_virtual = {env.is_virtual}")
        print(f"   执行前 no_capture_counter = {env.no_capture_counter}")
        
        old_piece_count = env.piece_count_before_step
        state, player, result, done = env.step(from_pos, to_pos)
        new_piece_count = env.piece_count_before_step
        
        print(f"   执行后 is_virtual = {env.is_virtual}")
        print(f"   执行后 no_capture_counter = {env.no_capture_counter}")
        print(f"   棋子数量: {old_piece_count} -> {new_piece_count}")
        
        if new_piece_count < old_piece_count:
            print(f"   ⚠️ 吃子了！计数器应该重置")
        else:
            print(f"   ❌ 没吃子，计数器+1")
        
        print(f"\nE. 游戏状态更新:")
        print(f"   turn_count = {env.get_turn_count()}")
        print(f"   is_game_over = {env.is_game_over()}")
        
        if env.is_game_over():
            print(f"   游戏结束！")
            print(f"   Winner: {env.get_winner()}")
            print(f"   游戏结束原因检查:")
            if env.env.is_game_over():
                print(f"   - 自然结束")
            if env.no_capture_counter >= env.max_no_capture_turns:
                print(f"   - 50回合不吃子")
            if env.get_turn_count() >= env.max_turns:
                print(f"   - 超过500回合")
            break
    
    print(f"\n{'=' * 70}")
    print("最终状态:")
    print(f"{'=' * 70}")
    print(f"is_virtual = {env.is_virtual}")
    print(f"no_capture_counter = {env.no_capture_counter}")
    print(f"turn_count = {env.get_turn_count()}")
    print(f"piece_count = {env.piece_count_before_step}")


if __name__ == "__main__":
    trace_virtual_mode()