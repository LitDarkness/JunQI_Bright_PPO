"""
JunQi GUI - Main entry point.
Run this script to launch the graphical user interface.
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gui.main import main as gui_main

if __name__ == "__main__":
    print("=" * 60)
    print("明棋对战系统 - GUI")
    print("=" * 60)
    print()
    print("操作说明:")
    print("  - 左键点击棋子: 选择棋子")
    print("  - 左键点击目标: 移动棋子")
    print("  - 右键点击: 取消选择")
    print("  - 重新开始: 重置游戏")
    print("  - 上一步: 悔棋（回退一步）")
    print("  - 下一步: 前进（恢复撤销的操作）")
    print("  - 模式切换: 双人/人机/AI对战")
    print()
    print("=" * 60)
    print()
    
    try:
        gui_main()
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        input("按回车键退出...")