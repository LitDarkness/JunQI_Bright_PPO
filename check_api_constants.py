"""Check API constants."""
import JunqiEnv
from JunqiEnv.junqi import BOARD_ROWS, BOARD_COLS

print(f"BOARD_ROWS: {BOARD_ROWS}")
print(f"BOARD_COLS: {BOARD_COLS}")
print(f"Total cells: {BOARD_ROWS * BOARD_COLS}")

# Test environment
env = JunqiEnv.JunqiEnvironment()
env.reset_random()

state = env.get_perfect_state()

print(f"\nState length: {len(state)}")
print(f"\nState non-zero positions (first 20):")
count = 0
for i, val in enumerate(state):
    if val != 0:
        row = i // BOARD_COLS
        col = i % BOARD_COLS
        print(f"  Position {i} (row={row}, col={col}): {val}")
        count += 1
        if count >= 20:
            print(f"  ... (showing first 20 of {sum(1 for v in state if v != 0)} non-zero)")
            break

# Test position conversions
print("\n\nPosition conversion tests:")
for row, col in [(0, 0), (0, 1), (5, 2), (6, 2), (11, 4)]:
    idx = JunqiEnv.JunqiEnvironment.pos_to_index(row, col)
    print(f"  ({row}, {col}) -> index {idx}")
