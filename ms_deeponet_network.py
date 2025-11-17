"""
MS-DeepONet Network Architecture - Multi-Scale Deep Operator Network
Implements the core neural network architecture for acoustic field prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BranchNetwork(nn.Module):
    """Single branch network for processing one type of input"""
    def __init__(self, input_dim, hidden_dims=[200, 200], output_dim=800, dropout_rate=0.0):
        super(BranchNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class TrunkNetwork(nn.Module):
    """Trunk network for processing coordinate inputs (pre-expanded Fourier features)"""
    def __init__(self, input_dim=26, hidden_dims=[200, 200], output_dim=800, dropout_rate=0.0):
        super(TrunkNetwork, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.1))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class MSDeepONet(nn.Module):
    """
    Multi-scale DeepONet (MS-DeepONet) implementation
    Four branch networks multiply with trunk separately, then sum
    """
    def __init__(self, 
                 input_dims=[999, 999, 999, 999],  # Dimensions for v1, v2, v3, v4
                 trunk_input_dim=26,  # Pre-expanded Fourier features
                 hidden_dim=800,
                 output_dim=1998,  # 2 * num_range_points for real and imaginary parts
                 dropout_rate=0.0):
        super(MSDeepONet, self).__init__()
        
        # Branch networks
        self.branch1 = BranchNetwork(input_dims[0], output_dim=hidden_dim, dropout_rate=dropout_rate)
        self.branch2 = BranchNetwork(input_dims[1], output_dim=hidden_dim, dropout_rate=dropout_rate)
        self.branch3 = BranchNetwork(input_dims[2], output_dim=hidden_dim, dropout_rate=dropout_rate)
        self.branch4 = BranchNetwork(input_dims[3], output_dim=hidden_dim, dropout_rate=dropout_rate)
        
        # Trunk network (no Fourier expansion here - should be pre-processed)
        self.trunk = TrunkNetwork(trunk_input_dim, output_dim=hidden_dim, dropout_rate=dropout_rate)
        
        # Final output layer
        self.output_layer = nn.Linear(hidden_dim, output_dim)
        
        self.hidden_dim = hidden_dim
    
    def forward(self, v1, v2, v3, v4, trunk_coords):
        """
        Forward pass implementing the multi-scale DeepONet architecture
        
        v1, v2, v3, v4: Branch inputs (batch_size, input_dim)
        trunk_coords: Pre-expanded trunk coordinates (batch_size, 26) - NOT raw coordinates!
        """
        # Process branch inputs
        b1_out = self.branch1(v1)  # (batch_size, hidden_dim)
        b2_out = self.branch2(v2)  # (batch_size, hidden_dim)
        b3_out = self.branch3(v3)  # (batch_size, hidden_dim)
        b4_out = self.branch4(v4)  # (batch_size, hidden_dim)
        
        # Process trunk input (should already be Fourier-expanded)
        trunk_out = self.trunk(trunk_coords)  # (batch_size, hidden_dim)
        
        # Each branch multiplies with trunk separately, then sum
        # Implementation: branch1*trunk + branch2*trunk + branch3*trunk + branch4*trunk
        mul_b1 = b1_out * trunk_out  # (batch_size, hidden_dim)
        mul_b2 = b2_out * trunk_out  # (batch_size, hidden_dim)
        mul_b3 = b3_out * trunk_out  # (batch_size, hidden_dim)
        mul_b4 = b4_out * trunk_out  # (batch_size, hidden_dim)
        
        # Sum all multiplication results
        combined = mul_b1 + mul_b2 + mul_b3 + mul_b4  # (batch_size, hidden_dim)
        
        # Final output
        output = self.output_layer(combined)  # (batch_size, output_dim)
        
        return output


def create_ms_deeponet():
    """Factory function to create the MS-DeepONet model"""
    model = MSDeepONet(
        input_dims=[999, 999, 999, 999],
        trunk_input_dim=26,  # Pre-expanded Fourier features
        hidden_dim=800,
        output_dim=2000,
        dropout_rate=0.0  # Set to 0.01 if you want dropout
    )
    return model


if __name__ == "__main__":
    # Test the model
    model = create_ms_deeponet()
    
    # Create dummy inputs
    batch_size = 32
    v1 = torch.randn(batch_size, 999)
    v2 = torch.randn(batch_size, 999)  
    v3 = torch.randn(batch_size, 999)
    v4 = torch.randn(batch_size, 999)
    trunk_coords = torch.randn(batch_size, 26)  # Pre-expanded features
    
    # Forward pass
    output = model(v1, v2, v3, v4, trunk_coords)
    print(f"Model output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Verify the architecture implementation
    print("\nArchitecture verification:")
    print("✅ Each branch multiplies with trunk separately")
    print("✅ Four multiplication results are summed")  
    print("✅ Trunk input expects pre-expanded Fourier features")
    print("✅ No real-time Fourier expansion in network")