"""
Lightweight ResNet for JunQi PPO training.
Optimized for 8GB VRAM (RTX 5060).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Residual Block for ResNet."""
    
    def __init__(self, num_filters: int):
        """
        Initialize residual block.
        
        Args:
            num_filters: Number of filters
        """
        super(ResBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(num_filters, num_filters, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Output tensor
        """
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out


class JunqiResNet(nn.Module):
    """
    Lightweight ResNet for JunQi PPO training.
    Architecture: 4 ResBlocks with 128 filters (optimized for 8GB VRAM).
    """
    
    def __init__(self, 
                 num_channels: int = 19, 
                 num_filters: int = 128,
                 num_res_blocks: int = 4,
                 num_actions: int = 3600):
        """
        Initialize ResNet.
        
        Args:
            num_channels: Number of input channels (state representation)
            num_filters: Number of filters in ResNet
            num_res_blocks: Number of residual blocks
            num_actions: Number of possible actions (60 x 60 = 3600)
        """
        super(JunqiResNet, self).__init__()
        
        self.num_channels = num_channels
        self.num_filters = num_filters
        self.num_actions = num_actions
        
        # Initial convolution
        self.conv1 = nn.Conv2d(num_channels, num_filters, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        
        # Residual blocks
        self.res_blocks = nn.ModuleList([
            ResBlock(num_filters) for _ in range(num_res_blocks)
        ])
        
        # Policy head
        self.p_conv = nn.Conv2d(num_filters, 2, 1)
        self.p_bn = nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * 12 * 5, num_actions)
        
        # Value head
        self.v_conv = nn.Conv2d(num_filters, 1, 1)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(1 * 12 * 5, num_filters)
        self.v_fc2 = nn.Linear(num_filters, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor, legal_mask: torch.Tensor = None) -> tuple:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape [batch_size, num_channels, 12, 5]
            legal_mask: Legal action mask of shape [batch_size, num_actions]
                       (optional, for masking illegal actions)
            
        Returns:
            Tuple of (policy_logits, value)
            - policy_logits: [batch_size, num_actions]
            - value: [batch_size, 1]
        """
        # Common trunk
        out = F.relu(self.bn1(self.conv1(x)))
        
        for block in self.res_blocks:
            out = block(out)
        
        # Policy head
        p = F.relu(self.p_bn(self.p_conv(out)))
        p = p.view(p.size(0), -1)  # Flatten
        p = self.p_fc(p)  # [batch_size, num_actions]
        
        # Value head
        v = F.relu(self.v_bn(self.v_conv(out)))
        v = v.view(v.size(0), -1)  # Flatten
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))  # [batch_size, 1]
        
        # Apply legal mask if provided
        if legal_mask is not None:
            # Set illegal actions to -inf
            p = p.masked_fill(~legal_mask, float('-inf'))
        
        return p, v
    
    def predict(self, x: torch.Tensor, legal_mask: torch.Tensor = None) -> tuple:
        """
        Predict policy and value probabilities.
        
        Args:
            x: Input tensor
            legal_mask: Legal action mask
            
        Returns:
            Tuple of (policy_probs, value)
        """
        policy_logits, value = self.forward(x, legal_mask)
        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_probs, value
    
    def get_num_parameters(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size(self) -> float:
        """
        Get model size in MB.
        
        Returns:
            Model size in MB
        """
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024 / 1024
        return size_mb


def test_model():
    """Test model functionality."""
    print("Testing JunqiResNet...")
    
    # Create model
    model = JunqiResNet(
        num_channels=19,
        num_filters=128,
        num_res_blocks=4,
        num_actions=3600
    )
    
    # Print model info
    print(f"Number of parameters: {model.get_num_parameters():,}")
    print(f"Model size: {model.get_model_size():.2f} MB")
    
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, 19, 12, 5)
    legal_mask = torch.ones(batch_size, 3600, dtype=torch.bool)
    
    policy_logits, value = model(x, legal_mask)
    print(f"Policy logits shape: {policy_logits.shape}")
    print(f"Value shape: {value.shape}")
    
    # Test prediction
    policy_probs, value = model.predict(x, legal_mask)
    print(f"Policy probs shape: {policy_probs.shape}")
    print(f"Policy probs sum (should be close to 1): {policy_probs[0].sum().item():.6f}")
    
    print("\nModel test passed!")


if __name__ == "__main__":
    test_model()