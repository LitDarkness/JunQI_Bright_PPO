"""
Trainer for JunQi PPO training.
Supports gradient accumulation and mixed precision.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Optional
from torch.cuda.amp import autocast, GradScaler

from models.junqi_resnet import JunqiResNet
from training.replay_buffer import ReplayBuffer, Transition
from utils.logger import Logger


class Trainer:
    """Trainer for PPO-style learning."""
    
    def __init__(self,
                 model: JunqiResNet,
                 config,
                 logger: Logger = None,
                 device: str = 'cuda'):
        """
        Initialize trainer.
        
        Args:
            model: Neural network model
            config: Configuration object
            logger: Logger instance
            device: Device to train on
        """
        self.model = model
        self.config = config
        self.logger = logger
        self.device = device
        
        # Move model to device
        self.model.to(device)
        
        # Setup optimizer
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=config.LEARNING_RATE,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Setup learning rate scheduler
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=[100000, 300000, 900000],
            gamma=0.7
        )
        
        # Mixed precision training
        self.use_amp = config.USE_MIXED_PRECISION
        self.scaler = GradScaler() if self.use_amp else None
        
        # Training statistics
        self.epoch = 0
        self.best_loss = float('inf')
    
    def train_step(self, 
                  transitions: List[Transition],
                  step: int) -> Dict[str, float]:
        """
        Perform a single training step.
        
        Args:
            transitions: List of transitions
            step: Current training step
            
        Returns:
            Dictionary with training statistics
        """
        # Prepare batch
        states = []
        target_pis = []
        target_vs = []
        
        for trans in transitions:
            states.append(trans.state)
            target_pis.append(trans.action_probs)
            target_vs.append(trans.value)
        
        # Convert to tensors
        states = np.stack(states)  # [batch, 19, 12, 5]
        target_pis = np.stack(target_pis)  # [batch, 3600]
        target_vs = np.array(target_vs, dtype=np.float32)  # [batch]
        
        states = torch.from_numpy(states).float().to(self.device)
        target_pis = torch.from_numpy(target_pis).float().to(self.device)
        target_vs = torch.from_numpy(target_vs).float().to(self.device).unsqueeze(1)
        
        # Train with gradient accumulation
        total_loss = 0.0
        total_value_loss = 0.0
        total_policy_loss = 0.0
        
        self.optimizer.zero_grad()
        
        for i in range(0, len(states), self.config.BATCH_SIZE):
            batch_end = min(i + self.config.BATCH_SIZE, len(states))
            
            batch_states = states[i:batch_end]
            batch_target_pis = target_pis[i:batch_end]
            batch_target_vs = target_vs[i:batch_end]
            
            # Forward pass
            with autocast(enabled=self.use_amp):
                pred_logits, pred_v = self.model(batch_states)
                
                # Policy loss: Cross-entropy
                # Mask out illegal actions (set to -inf in model.forward)
                pred_p = torch.softmax(pred_logits, dim=-1)
                policy_loss = -torch.sum(batch_target_pis * torch.log(pred_p + 1e-8), dim=-1).mean()
                
                # Value loss: MSE
                value_loss = nn.MSELoss()(pred_v, batch_target_vs)
                
                # Total loss
                loss = value_loss + policy_loss
            
            # Backward pass with gradient scaling
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Accumulate losses
            total_loss += loss.item()
            total_value_loss += value_loss.item()
            total_policy_loss += policy_loss.item()
        
        # Gradient clipping
        if self.config.USE_MIXED_PRECISION:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        # Optimizer step with gradient accumulation
        if self.use_amp:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        # Calculate average losses
        num_batches = (len(states) + self.config.BATCH_SIZE - 1) // self.config.BATCH_SIZE
        avg_loss = total_loss / num_batches
        avg_value_loss = total_value_loss / num_batches
        avg_policy_loss = total_policy_loss / num_batches
        
        # Update learning rate
        self.scheduler.step()
        
        # Update statistics
        self.epoch += 1
        
        stats = {
            'loss': avg_loss,
            'value_loss': avg_value_loss,
            'policy_loss': avg_policy_loss,
            'lr': self.optimizer.param_groups[0]['lr'],
            'epoch': self.epoch
        }
        
        return stats
    
    def train_epoch(self,
                   replay_buffer: ReplayBuffer,
                   num_batches: int = 100) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            replay_buffer: Replay buffer
            num_batches: Number of batches to train
            
        Returns:
            Dictionary with epoch statistics
        """
        self.model.train()
        
        epoch_losses = []
        epoch_value_losses = []
        epoch_policy_losses = []
        
        for batch_idx in range(num_batches):
            # Sample batch
            batch_size = self.config.BATCH_SIZE
            transitions = replay_buffer.sample(batch_size)
            
            # Train step
            stats = self.train_step(transitions, batch_idx)
            
            epoch_losses.append(stats['loss'])
            epoch_value_losses.append(stats['value_loss'])
            epoch_policy_losses.append(stats['policy_loss'])
            
            # Log progress
            if (batch_idx + 1) % self.config.LOG_INTERVAL == 0:
                if self.logger:
                    self.logger.info(
                        f"Batch {batch_idx + 1}/{num_batches} | "
                        f"Loss: {stats['loss']:.4f} | "
                        f"V-Loss: {stats['value_loss']:.4f} | "
                        f"P-Loss: {stats['policy_loss']:.4f} | "
                        f"LR: {stats['lr']:.6f}"
                    )
        
        # Calculate epoch statistics
        epoch_stats = {
            'epoch_loss': np.mean(epoch_losses),
            'epoch_value_loss': np.mean(epoch_value_losses),
            'epoch_policy_loss': np.mean(epoch_policy_losses),
            'epoch_std_loss': np.std(epoch_losses)
        }
        
        return epoch_stats
    
    def save_checkpoint(self, path: str, is_best: bool = False, iteration: int = None, best_win_rate: float = None):
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
            is_best: Whether this is the best model so far
            iteration: Current training iteration
            best_win_rate: Best win rate so far
        """
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }
        
        if self.use_amp and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        if iteration is not None:
            checkpoint['iteration'] = iteration
        if best_win_rate is not None:
            checkpoint['best_win_rate'] = best_win_rate
        
        torch.save(checkpoint, path)
        
        if self.logger:
            status = "BEST" if is_best else "latest"
            self.logger.info(f"Saved {status} checkpoint to {path}")
    
    def load_checkpoint(self, path: str) -> Dict:
        """
        Load model checkpoint.
        
        Args:
            path: Path to checkpoint
            
        Returns:
            Checkpoint dictionary
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        
        if self.use_amp and 'scaler_state_dict' in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        if self.logger:
            self.logger.info(f"Loaded checkpoint from {path} (epoch {self.epoch})")
        
        return checkpoint
