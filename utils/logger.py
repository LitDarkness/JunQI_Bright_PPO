"""
Logging utilities for JunQi PPO training.
"""

import logging
import os
from datetime import datetime
from typing import Optional


class Logger:
    """Custom logger for training."""
    
    def __init__(self, name: str, log_dir: str = "logs", level: int = logging.INFO):
        """
        Initialize logger.
        
        Args:
            name: Logger name
            log_dir: Directory to save logs
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Clear existing handlers
        self.logger.handlers = []
        
        # Create log directory if not exists
        os.makedirs(log_dir, exist_ok=True)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_format)
        self.logger.addHandler(console_handler)
        
        # File handler
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)
        self.logger.addHandler(file_handler)
        
        self.log_file = log_file
    
    def info(self, msg: str):
        """Log info message."""
        self.logger.info(msg)
    
    def warning(self, msg: str):
        """Log warning message."""
        self.logger.warning(msg)
    
    def error(self, msg: str):
        """Log error message."""
        self.logger.error(msg)
    
    def debug(self, msg: str):
        """Log debug message."""
        self.logger.debug(msg)


# Global logger instances
_loggers: dict = {}


def get_logger(name: str = "junqi_ppo", log_dir: str = "logs", level: int = logging.INFO) -> Logger:
    """
    Get or create a logger instance.
    
    Args:
        name: Logger name
        log_dir: Directory to save logs
        level: Logging level
        
    Returns:
        Logger instance
    """
    if name not in _loggers:
        _loggers[name] = Logger(name, log_dir, level)
    return _loggers[name]