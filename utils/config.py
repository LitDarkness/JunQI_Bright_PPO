"""
Configuration for JunQi PPO training.
Optimized for RTX 5060 (8GB VRAM).
"""

import torch
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Training configuration optimized for 8GB VRAM."""
    
    # ==================== Model Configuration ====================
    NUM_CHANNELS: int = 19          # Input channels (state representation)
    NUM_FILTERS: int = 128          # Reduced from 256 for 8GB VRAM
    NUM_RES_BLOCKS: int = 4          # Reduced from 10 for 8GB VRAM
    NUM_ACTIONS: int = 3600         # 60 x 60 = 3600 possible moves
    
    # ==================== Training Configuration ====================
    BATCH_SIZE: int = 64            # Actual batch size
    GRADIENT_ACCUMULATION_STEPS: int = 8  # Effective batch = 64 * 8 = 512
    LEARNING_RATE: float = 2e-3
    WEIGHT_DECAY: float = 1e-4
    MOMENTUM: float = 0.9
    NUM_EPOCHS: int = 200           # Validation iterations
    WARMUP_STEPS: int = 1000        # Learning rate warmup
    
    # ==================== MCTS Configuration ====================
    NUM_SIMULATIONS: int = 50      # Reduced from 400 for speed
    C_PUCT: float = 1.4
    TEMP_THRESHOLD: int = 30        # Use temperature for first 30 moves
    VIRTUAL_BATCH_SIZE: int = 4      # Parallel inference for MCTS
    
    # ==================== Self-Play Configuration ====================
    NUM_WORKERS: int = 4            # Reduced from 8 for 8GB VRAM
    NUM_GAMES_PER_ITER: int = 50    # Games per training iteration
    
    # ==================== Evaluation Configuration ====================
    EVAL_GAMES: int = 20            # Number of games for evaluation
    WIN_RATE_THRESHOLD: float = 0.55  # Update best model if win rate > 55%
    EVAL_INTERVAL: int = 50         # Evaluate every N iterations
    
    # ==================== Memory Optimization ====================
    USE_MIXED_PRECISION: bool = True  # Use FP16 training
    USE_GRADIENT_CHECKPOINTING: bool = True  # Trade compute for memory
    MAX_REPLAY_SIZE: int = 200000   # Maximum samples in replay buffer
    
    # ==================== Paths ====================
    CHECKPOINT_DIR: str = "checkpoints"
    LOG_DIR: str = "logs"
    DATA_DIR: str = "data"
    BEST_MODEL_PATH: str = "checkpoints/best_model.pth"
    LATEST_MODEL_PATH: str = "checkpoints/latest_model.pth"
    
    # ==================== Logging ====================
    LOG_INTERVAL: int = 10          # Log every N steps
    SAVE_INTERVAL: int = 5         # Save checkpoint every N iterations
    TENSORBOARD: bool = True        # Use TensorBoard
    
    # ==================== Device ====================
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_GPUS: int = torch.cuda.device_count() if torch.cuda.is_available() else 0
    PIN_MEMORY: bool = True        # Use pinned memory for faster data transfer
    
    # ==================== Random Seed ====================
    SEED: int = 42
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.DEVICE == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.DEVICE = "cpu"
        
        if self.NUM_WORKERS == 0:
            self.NUM_WORKERS = 1


@dataclass
class QuickRunConfig:
    """Configuration for quick validation run."""
    
    # Minimal configuration for quick testing
    NUM_CHANNELS: int = 19
    NUM_FILTERS: int = 64          # Even smaller
    NUM_RES_BLOCKS: int = 2       # Minimal depth
    NUM_ACTIONS: int = 3600
    
    BATCH_SIZE: int = 32
    GRADIENT_ACCUMULATION_STEPS: int = 2
    LEARNING_RATE: float = 1e-3
    NUM_EPOCHS: int = 10
    
    NUM_SIMULATIONS: int = 20      # Reduced
    C_PUCT: float = 1.4
    TEMP_THRESHOLD: int = 30        # Use temperature for first 30 moves
    VIRTUAL_BATCH_SIZE: int = 2    # Parallel inference for MCTS
    
    NUM_WORKERS: int = 1           # Single worker for simplicity
    NUM_GAMES_PER_ITER: int = 5    # Minimal games
    
    EVAL_GAMES: int = 5            # Minimal evaluation games
    WIN_RATE_THRESHOLD: float = 0.55
    EVAL_INTERVAL: int = 5
    WEIGHT_DECAY: float = 1e-4
    MOMENTUM: float = 0.9
    WARMUP_STEPS: int = 100
    
    USE_MIXED_PRECISION: bool = False
    USE_GRADIENT_CHECKPOINTING: bool = False
    MAX_REPLAY_SIZE: int = 1000
    
    CHECKPOINT_DIR: str = "checkpoints/quick_run"
    LOG_DIR: str = "logs/quick_run"
    DATA_DIR: str = "data/quick_run"
    
    LOG_INTERVAL: int = 1
    SAVE_INTERVAL: int = 2
    TENSORBOARD: bool = False
    
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    SEED: int = 42


# Default configuration instances
config = TrainingConfig()
quick_config = QuickRunConfig()