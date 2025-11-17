# ==================== utils.py ====================
"""
Utility configuration file for MS-DeepONet training
Contains common configuration classes and helper functions
"""

import os
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class NetworkConfig:
    """Network architecture configuration"""
    input_dims: List[int] = None  # Default dimensions for four branch networks
    trunk_input_dim: int = 26
    hidden_dim: int = 800
    output_dim: int = 2000
    dropout_rate: float = 0.0
    fourier_frequencies: List[int] = None  # Frequency coefficients for Fourier expansion
    
    def __post_init__(self):
        if self.input_dims is None:
            self.input_dims = [999, 999, 999, 999]
        if self.fourier_frequencies is None:
            self.fourier_frequencies = [1, 3, 5, 2, 4, 6]


@dataclass
class TrainingConfig:
    """Training configuration"""
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-10
    gradient_threshold: float = 1.0
    max_epochs: int = 1000000
    early_stopping_patience: int = 1000
    checkpoint_frequency: int = 100
    validation_split: float = 0.0  # No validation split by default


@dataclass
class DataConfig:
    """Data processing configuration"""
    mat_file_path: str = ""
    freq_range: Tuple[int, int] = (302, 308)
    n_samples_per_freq: int = 999
    sensor_count: int = 999  # Number of sensors (m parameter)
    prediction_points: int = 999  # Number of prediction points (p parameter)
    delta_r_candidates: List[float] = None
    
    def __post_init__(self):
        if self.delta_r_candidates is None:
            self.delta_r_candidates = [0.1]


@dataclass
class PhysicsConfig:
    """Physics parameters configuration"""
    c0: float = 1500.0  # Reference sound speed
    I_value: float = 1.0  # Reference intensity
    
    # Piecewise medium parameters
    depth_boundaries: List[float] = None
    sound_speeds: List[float] = None  
    densities: List[float] = None
    
    def __post_init__(self):
        if self.depth_boundaries is None:
            self.depth_boundaries = [100, 200, 250, float('inf')]
        if self.sound_speeds is None:
            self.sound_speeds = [1500, 1700, 1800, 1800]
        if self.densities is None:
            self.densities = [1000, 1500, 1500, 1500]


@dataclass
class SystemConfig:
    """System configuration"""
    device: str = "auto"  # auto, cpu, cuda
    num_workers: int = 4
    pin_memory: bool = True
    checkpoint_dir: str = "saved_models2"
    results_dir: str = "results"
    random_seed: int = 42
    
    def get_device(self):
        if self.device == "auto":
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device


class Config:
    """Main configuration class"""
    
    def __init__(self):
        self.network = NetworkConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.physics = PhysicsConfig()
        self.system = SystemConfig()
        
        # Create directories
        os.makedirs(self.system.checkpoint_dir, exist_ok=True)
        os.makedirs(self.system.results_dir, exist_ok=True)
    
    def update_from_args(self, args):
        """Update configuration from command line arguments"""
        if hasattr(args, 'mat_file') and args.mat_file:
            self.data.mat_file_path = args.mat_file
        if hasattr(args, 'batch_size'):
            self.training.batch_size = args.batch_size
        if hasattr(args, 'lr'):
            self.training.learning_rate = args.lr
        if hasattr(args, 'epochs'):
            self.training.max_epochs = args.epochs
        if hasattr(args, 'device'):
            self.system.device = args.device
        if hasattr(args, 'checkpoint_dir'):
            self.system.checkpoint_dir = args.checkpoint_dir
        if hasattr(args, 'freq_start') and hasattr(args, 'freq_end'):
            self.data.freq_range = (args.freq_start, args.freq_end)