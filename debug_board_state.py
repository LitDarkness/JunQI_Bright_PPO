"""Debug board state to understand the issue."""
import JunqiEnv

env = JunqiEnv.JunqiEnvironment()
env.reset_random()

state = env.get_perfect_state()

print("=" * 70)
print("完整的棋盘状态 (按Row显示):")
print("=" * 70)

for row in range(12):
    print(f"\nRow {row:2d}: ", end="")
    for col in range(5):
        idx = row * 5 + col
        piece = state[idx]
        if piece == 0:
            print("  .  ", end="")
        elif piece > 0:
            print(f" R{abs(piece):2d} ", end="")
        else:
            print(f" B{abs(piece):2d} ", end="")

print("\n")
print("=" * 70)
print("\n棋子统计:")
red_count = sum(1 for p in state if p > 0)
black_count = sum(1 for p in state if p < 0)
print(f"红方棋子: {red_count}")
print(f"黑方棋子: {black_count}")

print("\n各行棋子数量:")
for row in range(12):
    row_pieces = sum(1 for col in range(5) if state[row*5+col] != 0)
    print(f"  Row {row:2d}: {row_pieces} 个棋子")