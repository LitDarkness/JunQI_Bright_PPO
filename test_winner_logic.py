"""Test game over and winner logic."""
import JunqiEnv
from JunqiEnv.junqi import PlayerId, CombatResult

env = JunqiEnv.JunqiEnvironment()
env.reset_random()

print("=" * 70)
print("测试游戏结束和胜利判断逻辑:")
print("=" * 70)

# Check initial state
print("\n初始状态:")
print(f"  is_game_over(): {env.is_game_over()}")
print(f"  get_winner(): {env.get_winner()}")
print(f"  get_current_player(): {env.get_current_player()}")

# Try to make a quick game by moving pieces aggressively
print("\n模拟一局游戏...")
move_count = 0
max_moves = 50

while not env.is_game_over() and move_count < max_moves:
    current_player = env.get_current_player()
    legal_mask = env.get_legal_action_mask(current_player)
    
    # Find a random legal move
    legal_moves = []
    for from_pos in range(60):
        for to_pos in range(60):
            action_idx = from_pos * 60 + to_pos
            if legal_mask[action_idx]:
                legal_moves.append((from_pos, to_pos))
    
    if legal_moves:
        from_pos, to_pos = legal_moves[0]
        result = env.step(from_pos, to_pos)
        move_count += 1
        print(f"  Move {move_count}: {from_pos}->{to_pos}, Result: {result}")
    else:
        print("  No legal moves available!")
        break

print("\n游戏结束状态:")
print(f"  is_game_over(): {env.is_game_over()}")
print(f"  get_winner(): {env.get_winner()}")
print(f"  Total moves: {move_count}")

winner = env.get_winner()
if winner == 0:
    print("  结果: 平局")
elif winner == 1:
    print("  结果: 红方获胜")
elif winner == -1:
    print("  结果: 黑方获胜")
else:
    print(f"  结果: 未知 ({winner})")