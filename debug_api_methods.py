"""Debug API methods to find correct state retrieval."""
import JunqiEnv

env = JunqiEnv.JunqiEnvironment()
env.reset_random()

print("=" * 70)
print("尝试不同的API方法获取状态:")
print("=" * 70)

# Method 1: get_perfect_state
print("\n1. env.get_perfect_state():")
state1 = env.get_perfect_state()
print(f"   Length: {len(state1)}")
print(f"   Non-zero count: {sum(1 for p in state1 if p != 0)}")

# Method 2: Check if env.render() returns something
print("\n2. env.render():")
try:
    render_str = env.render()
    print(f"   Length: {len(render_str)}")
    print(f"   First 500 chars: {render_str[:500]}")
except Exception as e:
    print(f"   Error: {e}")

# Method 3: Try to iterate through positions
print("\n3. 遍历所有位置:")
non_zero_positions = []
for pos in range(60):
    piece = env.get_piece_at(pos)
    if piece.owner != 0:
        non_zero_positions.append(pos)
        piece_name = {
            1: "地雷", 2: "炸弹", 3: "军旗",
            10: "工兵", 20: "排长", 30: "连长",
            40: "营长", 50: "团长", 60: "旅长",
            70: "师长", 80: "军长", 90: "司令"
        }.get(piece.type, str(piece.type))
        owner = "红方" if piece.owner == 1 else "黑方"
        row = pos // 5
        col = pos % 5
        print(f"   Pos {pos:2d} (row={row:2d}, col={col}): {piece_name} - {owner}")

print(f"\n总共有 {len(non_zero_positions)} 个棋子")
print(f"期望: 50 个棋子（25红 + 25黑）")