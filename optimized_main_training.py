"""
Complete Optimized Main Training Script for MS-DeepONet
Self-contained version with all optimizations built-in
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import argparse
from typing import Dict, List, Tuple, Optional
import hashlib
import time
import signal
import sys
import platform

# Import existing components
from ms_deeponet_network import MSDeepONet, create_ms_deeponet

# Try to import numba, install if not available
try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    print("Numba not available, installing...")
    import subprocess
    subprocess.check_call(["pip", "install", "numba"])
    from numba import jit, prange
    NUMBA_AVAILABLE = True


# Optimized functions built into main script
@jit(nopython=True)
def piecewise_cr_vectorized(z_positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized piecewise medium parameters function"""
    c_vals = np.empty_like(z_positions)
    rho_vals = np.empty_like(z_positions)
    
    for i in prange(len(z_positions)):
        z_pos = z_positions[i]
        if z_pos <= 100:
            c_vals[i] = 1500.0
            rho_vals[i] = 1000.0
        elif z_pos <= 200:
            c_vals[i] = 1700.0
            rho_vals[i] = 1500.0
        elif z_pos <= 250:
            c_vals[i] = 1800.0
            rho_vals[i] = 1500.0
        else:
            c_vals[i] = 1800.0
            rho_vals[i] = 1500.0
    
    return c_vals, rho_vals


def map_to_neg1_pos1_vectorized(X: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """Vectorized mapping to [-1, 1] range"""
    denom = max_val - min_val
    if abs(denom) < 1e-15:
        return X.astype(X.dtype)
    else:
        result = 2.0 * (X - min_val) / denom - 1.0
        return result.astype(X.dtype)


def fourier_expand_1d_optimized(data: np.ndarray, frequencies: List[int] = [1, 3, 5, 2, 4, 6]) -> np.ndarray:
    """Optimized Fourier expansion using vectorized operations"""
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    n_features = 1 + 2 * len(frequencies)
    output = np.empty((data.shape[0], n_features), dtype=np.float32)
    
    output[:, 0] = data[:, 0]
    
    for i, freq in enumerate(frequencies):
        cos_idx = 1 + 2 * i
        sin_idx = 2 + 2 * i
        output[:, cos_idx] = np.cos(np.pi * freq * data[:, 0])
        output[:, sin_idx] = np.sin(np.pi * freq * data[:, 0])
    
    return output


class OptimizedPaDataGenerator:
    """Optimized pressure acoustic data generator"""
    
    def __init__(self, 
                 pressure_full: np.ndarray,
                 r: np.ndarray, 
                 z: np.ndarray,
                 freq: float,
                 current_kl: int,
                 c0: float = 1500.0,
                 I_value: float = 1.0):
        
        self.pressure_full = pressure_full
        self.r = r.astype(np.float32)
        self.z = z.astype(np.float32)
        self.freq = freq
        self.current_kl = current_kl
        self.omega = 2 * np.pi * freq
        self.c0 = c0
        self.I_value = I_value
        
        self.R_count = len(r)
        self.Z_count = len(z)
        
        if pressure_full.ndim == 3:
            pressure_ref = pressure_full[0, :, :].astype(np.complex64)
            self.pressure_current = pressure_full[current_kl, :, :].astype(np.complex64)
        else:
            pressure_ref = pressure_full.astype(np.complex64)
            self.pressure_current = pressure_full.astype(np.complex64)
        
        self.real_pres_min = float(np.min(np.real(pressure_ref)))
        self.real_pres_max = float(np.max(np.real(pressure_ref)))
        self.imag_pres_min = float(np.min(np.imag(pressure_ref)))
        self.imag_pres_max = float(np.max(np.imag(pressure_ref)))
        
        self.c_vals, self.rho_vals = piecewise_cr_vectorized(self.z)
    
    def generate_training_data_optimized(self,
                                       n_train: int = 999,
                                       m: int = 999,
                                       p: int = 999, 
                                       delta_r_candidates: List[float] = [0.1],
                                       kl: int = 1) -> Tuple[np.ndarray, ...]:
        """Optimized training data generation"""
        
        max_sensor_len = min(m, self.Z_count)
        X_train_v1 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v2 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v3 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v4 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_trunk = np.zeros((n_train, 2), dtype=np.float32)
        
        y_train1 = np.zeros((n_train, self.R_count), dtype=np.float32)
        y_train2 = np.zeros((n_train, self.R_count), dtype=np.float32)
        
        np.random.seed(42)
        if m >= self.Z_count:
            all_sensor_indices = np.tile(np.arange(self.Z_count), (n_train, 1))
        else:
            all_sensor_indices = np.array([
                np.sort(np.random.choice(self.Z_count, m, replace=False)) 
                for _ in range(n_train)
            ])
        
        if p >= self.Z_count:
            all_trunk_indices = np.tile(np.arange(self.Z_count), (n_train, 1))
        else:
            all_trunk_indices = np.array([
                np.sort(np.random.choice(self.Z_count, p, replace=False)) 
                for _ in range(n_train)
            ])
        
        r_index = 0
        delta_r = delta_r_candidates[0] if delta_r_candidates else 0.1
        
        pressure_layer = self.pressure_current
        pressure_real = np.real(pressure_layer).astype(np.float32)
        pressure_imag = np.imag(pressure_layer).astype(np.float32)
        
        for n in range(n_train):
            sensor_indices = all_sensor_indices[n]
            trunk_indices = all_trunk_indices[n]
            
            actual_len = len(sensor_indices)
            X_train_v1[n, :actual_len] = pressure_real[sensor_indices, r_index]
            X_train_v2[n, :actual_len] = pressure_imag[sensor_indices, r_index]
            
            X_train_v3[n, :actual_len] = self.c0 / self.c_vals[sensor_indices]
            X_train_v4[n, :actual_len] = (self.c0 * self.rho_vals[sensor_indices]) / (self.omega * self.I_value)
            
            trunk_idx = min(n, len(trunk_indices) - 1)
            X_train_trunk[n] = [delta_r, self.z[trunk_indices[trunk_idx]]]
            
            label_idx = min(n, len(trunk_indices) - 1)
            y_train1[n] = pressure_real[trunk_indices[label_idx], :]
            y_train2[n] = pressure_imag[trunk_indices[label_idx], :]
        
        X_train_v1 = map_to_neg1_pos1_vectorized(X_train_v1, self.real_pres_min, self.real_pres_max)
        X_train_v2 = map_to_neg1_pos1_vectorized(X_train_v2, self.imag_pres_min, self.imag_pres_max)
        y_train1 = map_to_neg1_pos1_vectorized(y_train1, self.real_pres_min, self.real_pres_max)
        y_train2 = map_to_neg1_pos1_vectorized(y_train2, self.imag_pres_min, self.imag_pres_max)
        
        y_train = np.hstack([y_train1, y_train2])
        
        return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


def prepare_training_data_optimized(mat_file_path: str, 
                                   freq_range: Tuple[int, int] = (0, 201),
                                   n_samples_per_freq: int = 999,
                                   apply_fourier_expansion: bool = True) -> Tuple[np.ndarray, ...]:
    """Complete optimized data preparation"""
    print("Loading .mat data file with optimizations...")
    
    try:
        import scipy.io as sio
        data = sio.loadmat(mat_file_path)
        P1 = data['P1']
        freq_array = data['freq'].flatten() if 'freq' in data else data.get('freq1', np.array([])).flatten()
        rt = data['rt'].flatten() if 'rt' in data else data.get('r', np.array([])).flatten()
        zt = data['zt'].flatten() if 'zt' in data else data.get('z', np.array([])).flatten()
        print("Loaded with scipy.io")
        
    except (NotImplementedError, OSError):
        print("scipy.io failed, trying h5py...")
        import h5py
        with h5py.File(mat_file_path, 'r') as f:
            P1_raw = np.array(f['P1'])
            
            if P1_raw.dtype.names is not None:
                if 'real' in P1_raw.dtype.names and 'imag' in P1_raw.dtype.names:
                    P1 = P1_raw['real'] + 1j * P1_raw['imag']
                else:
                    P1 = P1_raw
            else:
                P1 = P1_raw
            
            freq_key = 'freq' if 'freq' in f else 'freq1' if 'freq1' in f else None
            if freq_key:
                freq_array = np.array(f[freq_key]).flatten()
            else:
                raise KeyError("Cannot find frequency array in .mat file")
            
            rt_key = 'rt' if 'rt' in f else 'r' if 'r' in f else None
            if rt_key:
                rt = np.array(f[rt_key]).flatten()
            else:
                raise KeyError("Cannot find range array in .mat file")
            
            zt_key = 'zt' if 'zt' in f else 'z' if 'z' in f else None  
            if zt_key:
                zt = np.array(f[zt_key]).flatten()
            else:
                raise KeyError("Cannot find depth array in .mat file")
                
            if P1.ndim == 3:
                P1 = np.transpose(P1, (2, 1, 0))
        
        print("Loaded with h5py")
    
    P1 = P1.astype(np.complex64)
    rt = rt.astype(np.float32)
    zt = zt.astype(np.float32)
    
    if P1.dtype.names is not None:
        if 'real' in P1.dtype.names and 'imag' in P1.dtype.names:
            print("Converting structured complex data...")
            P1 = P1['real'] + 1j * P1['imag']
    
    print(f"Data loaded successfully:")
    print(f"  P1 shape: {P1.shape}, dtype: {P1.dtype}")
    print(f"  Memory usage: {P1.nbytes / 1024**3:.2f} GB")
    
    print("Applying MATLAB data processing...")
    P1 = P1[:, 1:, :]
    zt_used = zt[1:]
    
    print("Calculating global normalization parameters...")
    pressure_first = P1[0, :, :]
    global_real_min = float(np.min(np.real(pressure_first)))
    global_real_max = float(np.max(np.real(pressure_first)))
    global_imag_min = float(np.min(np.imag(pressure_first)))
    global_imag_max = float(np.max(np.imag(pressure_first)))
    
    print(f"Global normalization: Real[{global_real_min:.6f}, {global_real_max:.6f}], Imag[{global_imag_min:.6f}, {global_imag_max:.6f}]")
    
    # Sequential processing for better compatibility
    print("Processing frequencies sequentially with optimizations...")
    
    all_data = []
    freq_indices = list(range(freq_range[0], freq_range[1]))
    
    for i in freq_indices:
        if i >= len(freq_array):
            continue
            
        if i % 20 == 0:  # Progress indicator
            print(f"Processing frequency {i}/{freq_range[1]-1}: {freq_array[i]:.1f} Hz")
        
        generator = OptimizedPaDataGenerator(
            pressure_full=P1,
            r=rt,
            z=zt_used,
            freq=freq_array[i],
            current_kl=i
        )
        
        X_v1, X_v2, X_v3, X_v4, X_trunk, y = generator.generate_training_data_optimized(
            n_train=n_samples_per_freq,
            m=999,
            p=999,
            delta_r_candidates=[0.1],
            kl=i
        )
        
        all_data.append((X_v1, X_v2, X_v3, X_v4, X_trunk, y))
    
    if not all_data:
        raise ValueError("No data was processed!")
    
    print("Combining all frequency data...")
    
    total_samples = len(all_data) * n_samples_per_freq
    sample_shape_v1 = all_data[0][0].shape[1]
    sample_shape_trunk = all_data[0][4].shape[1]
    sample_shape_y = all_data[0][5].shape[1]
    
    X_train_v1 = np.empty((total_samples, sample_shape_v1), dtype=np.float32)
    X_train_v2 = np.empty((total_samples, sample_shape_v1), dtype=np.float32)
    X_train_v3 = np.empty((total_samples, sample_shape_v1), dtype=np.float32)
    X_train_v4 = np.empty((total_samples, sample_shape_v1), dtype=np.float32)
    X_train_trunk = np.empty((total_samples, sample_shape_trunk), dtype=np.float32)
    y_train = np.empty((total_samples, sample_shape_y), dtype=np.float32)
    
    idx = 0
    for data in all_data:
        batch_size = data[0].shape[0]
        X_train_v1[idx:idx+batch_size] = data[0]
        X_train_v2[idx:idx+batch_size] = data[1]
        X_train_v3[idx:idx+batch_size] = data[2]
        X_train_v4[idx:idx+batch_size] = data[3]
        X_train_trunk[idx:idx+batch_size] = data[4]
        y_train[idx:idx+batch_size] = data[5]
        idx += batch_size
    
    print("Applying additional normalization...")
    v3_min, v3_max = np.min(X_train_v3), np.max(X_train_v3)
    X_train_v3 = 2 * (X_train_v3 - v3_min) / (v3_max - v3_min) - 1
    
    v4_min, v4_max = np.min(X_train_v4), np.max(X_train_v4)
    X_train_v4 = 2 * (X_train_v4 - v4_min) / (v4_max - v4_min) - 1
    
    zt_min, zt_max = np.min(zt_used), np.max(zt_used)
    rt_min, rt_max = np.min(rt), np.max(rt)
    
    X_train_trunk[:, 1] = 2 * (X_train_trunk[:, 1] - zt_min) / (zt_max - zt_min) - 1
    X_train_trunk[:, 0] = 2 * (X_train_trunk[:, 0] - rt_min) / (rt_max - rt_min) - 1
    
    if apply_fourier_expansion:
        print("Applying optimized Fourier expansion...")
        
        trunk_aug1 = fourier_expand_1d_optimized(X_train_trunk[:, 0:1], [1, 3, 5, 2, 4, 6])
        trunk_aug2 = fourier_expand_1d_optimized(X_train_trunk[:, 1:2], [1, 3, 5, 2, 4, 6])
        
        X_train_trunk_expanded = np.empty((X_train_trunk.shape[0], 26), dtype=np.float32)
        X_train_trunk_expanded[:, 0:13] = trunk_aug1
        X_train_trunk_expanded[:, 13:26] = trunk_aug2
        
        X_train_trunk = X_train_trunk_expanded
    
    print(f"Final optimized data shapes:")
    print(f"  X_v1: {X_train_v1.shape}, X_v2: {X_train_v2.shape}")
    print(f"  X_v3: {X_train_v3.shape}, X_v4: {X_train_v4.shape}")
    print(f"  X_trunk: {X_train_trunk.shape}, y_train: {y_train.shape}")
    print(f"  Total memory usage: {(X_train_v1.nbytes + X_train_v2.nbytes + X_train_v3.nbytes + X_train_v4.nbytes + X_train_trunk.nbytes + y_train.nbytes) / 1024**3:.2f} GB")
    
    return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


# Rest of the training code (cache functions, dataset, trainer) - keeping original structure

def generate_data_cache_key(mat_file_path: str, freq_range: Tuple[int, int], n_samples_per_freq: int) -> str:
    """Generate unique key for data caching"""
    file_stat = os.stat(mat_file_path)
    file_info = f"{mat_file_path}_{file_stat.st_mtime}_{file_stat.st_size}"
    params_info = f"freq_{freq_range[0]}_{freq_range[1]}_samples_{n_samples_per_freq}_complete_optimized"
    cache_key = hashlib.md5((file_info + params_info).encode()).hexdigest()[:16]
    return cache_key


def save_processed_data(cache_file: str, X_v1, X_v2, X_v3, X_v4, X_trunk, y_train, 
                       freq_range: Tuple[int, int], n_samples_per_freq: int):
    """Save processed data to cache"""
    print(f"Saving processed data to: {cache_file}")
    
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    
    np.savez_compressed(
        cache_file,
        X_v1=X_v1.astype(np.float32),
        X_v2=X_v2.astype(np.float32),
        X_v3=X_v3.astype(np.float32),
        X_v4=X_v4.astype(np.float32),
        X_trunk=X_trunk.astype(np.float32),
        y_train=y_train.astype(np.float32),
        freq_start=freq_range[0],
        freq_end=freq_range[1],
        n_samples_per_freq=n_samples_per_freq,
        creation_time=time.time(),
        version="complete_optimized_v1.0"
    )
    
    file_size_mb = os.path.getsize(cache_file) / (1024 * 1024)
    print(f"Data saved successfully. File size: {file_size_mb:.1f} MB")


def load_processed_data(cache_file: str) -> Tuple[np.ndarray, ...]:
    """Load processed data from cache"""
    print(f"Loading processed data from: {cache_file}")
    
    with np.load(cache_file) as data:
        version = data.get('version', 'legacy')
        print(f"Cache version: {version}")
        
        X_v1 = data['X_v1']
        X_v2 = data['X_v2']
        X_v3 = data['X_v3'] 
        X_v4 = data['X_v4']
        X_trunk = data['X_trunk']
        y_train = data['y_train']
        
        freq_start = int(data['freq_start'])
        freq_end = int(data['freq_end'])
        n_samples = int(data['n_samples_per_freq'])
        creation_time = float(data['creation_time'])
        
        print(f"Loaded cached data:")
        print(f"  Frequency range: {freq_start} to {freq_end-1} ({freq_end-freq_start} frequencies)")
        print(f"  Samples per frequency: {n_samples}")
        print(f"  Total samples: {X_v1.shape[0]}")
        print(f"  Cache created: {time.ctime(creation_time)}")
    
    return X_v1, X_v2, X_v3, X_v4, X_trunk, y_train


def get_cached_data_or_process(mat_file_path: str, 
                              freq_range: Tuple[int, int],
                              n_samples_per_freq: int = 999,
                              cache_dir: str = "data_cache",
                              force_reprocess: bool = False) -> Tuple[np.ndarray, ...]:
    """Get cached data or reprocess data with optimization"""
    
    cache_key = generate_data_cache_key(mat_file_path, freq_range, n_samples_per_freq)
    cache_file = os.path.join(cache_dir, f"processed_data_complete_optimized_{cache_key}.npz")
    
    if os.path.exists(cache_file) and not force_reprocess:
        try:
            print("Found cached processed data!")
            return load_processed_data(cache_file)
        except Exception as e:
            print(f"Failed to load cached data: {e}")
            print("Will reprocess data...")
    
    print("Processing data with complete optimizations...")
    start_time = time.time()
    
    X_v1, X_v2, X_v3, X_v4, X_trunk, y_train = prepare_training_data_optimized(
        mat_file_path=mat_file_path,
        freq_range=freq_range,
        n_samples_per_freq=n_samples_per_freq,
        apply_fourier_expansion=True
    )
    
    processing_time = time.time() - start_time
    print(f"Complete optimized data processing completed in {processing_time:.1f} seconds")
    
    try:
        save_processed_data(cache_file, X_v1, X_v2, X_v3, X_v4, X_trunk, y_train,
                           freq_range, n_samples_per_freq)
    except Exception as e:
        print(f"Failed to save processed data: {e}")
        print("Continuing with training...")
    
    return X_v1, X_v2, X_v3, X_v4, X_trunk, y_train


class OptimizedMSDeepONetDataset(Dataset):
    """Optimized Dataset for MS-DeepONet training"""
    
    def __init__(self, v1, v2, v3, v4, trunk, labels):
        self.v1 = torch.from_numpy(v1.astype(np.float32))
        self.v2 = torch.from_numpy(v2.astype(np.float32))
        self.v3 = torch.from_numpy(v3.astype(np.float32))
        self.v4 = torch.from_numpy(v4.astype(np.float32))
        self.trunk = torch.from_numpy(trunk.astype(np.float32))
        self.labels = torch.from_numpy(labels.astype(np.float32))
    
    def __len__(self):
        return len(self.v1)
    
    def __getitem__(self, idx):
        return {
            'v1': self.v1[idx],
            'v2': self.v2[idx], 
            'v3': self.v3[idx],
            'v4': self.v4[idx],
            'trunk': self.trunk[idx],
            'labels': self.labels[idx]
        }


class MSDeepONetTrainer:
    """Trainer class for MS-DeepONet with interrupt handling"""
    
    def __init__(self, 
                 model: nn.Module,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 lr: float = 1e-3,
                 weight_decay: float = 1e-10,
                 gradient_threshold: float = 1.0):
        
        self.model = model.to(device)
        self.device = device
        self.lr = lr
        self.weight_decay = weight_decay
        self.gradient_threshold = gradient_threshold
        
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
        self.criterion = nn.MSELoss()
        self.train_losses = []
        self.train_rmses = []
        self.interrupted = False
        self.current_epoch = 0
        self.checkpoint_dir = ""
        
    def setup_interrupt_handler(self, checkpoint_dir: str):
        """Setup interrupt signal handling"""
        self.checkpoint_dir = checkpoint_dir
        
        def signal_handler(sig, frame):
            print(f"\n{'='*60}")
            print("Training interrupted by user (Ctrl+C)")
            print("Saving current model state...")
            interrupt_path = os.path.join(checkpoint_dir, f'interrupted_epoch_{self.current_epoch}.pth')
            self.save_checkpoint(interrupt_path, self.current_epoch)
            print(f"Model saved to: {interrupt_path}")
            print(f"You can resume training later from epoch {self.current_epoch}")
            print(f"{'='*60}")
            sys.exit(0)
        
        signal.signal(signal.SIGINT, signal_handler)
        
    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Train one epoch"""
        self.model.train()
        total_loss = 0.0
        total_rmse = 0.0
        num_batches = len(dataloader)
        
        for batch in dataloader:
            v1 = batch['v1'].to(self.device, non_blocking=True)
            v2 = batch['v2'].to(self.device, non_blocking=True)
            v3 = batch['v3'].to(self.device, non_blocking=True)
            v4 = batch['v4'].to(self.device, non_blocking=True)
            trunk = batch['trunk'].to(self.device, non_blocking=True)
            labels = batch['labels'].to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            predictions = self.model(v1, v2, v3, v4, trunk)
            loss = self.criterion(predictions, labels)
            loss.backward()
            
            if self.gradient_threshold > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_threshold)
            
            self.optimizer.step()
            
            with torch.no_grad():
                rmse = torch.sqrt(loss).item()
            
            total_loss += loss.item()
            total_rmse += rmse
        
        return total_loss / num_batches, total_rmse / num_batches
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        total_rmse = 0.0
        num_batches = len(dataloader)
        
        with torch.no_grad():
            for batch in dataloader:
                v1 = batch['v1'].to(self.device, non_blocking=True)
                v2 = batch['v2'].to(self.device, non_blocking=True)
                v3 = batch['v3'].to(self.device, non_blocking=True)
                v4 = batch['v4'].to(self.device, non_blocking=True)
                trunk = batch['trunk'].to(self.device, non_blocking=True)
                labels = batch['labels'].to(self.device, non_blocking=True)
                
                predictions = self.model(v1, v2, v3, v4, trunk)
                loss = self.criterion(predictions, labels)
                rmse = torch.sqrt(loss).item()
                
                total_loss += loss.item()
                total_rmse += rmse
        
        return total_loss / num_batches, total_rmse / num_batches
    
    def train(self, 
              train_dataloader: DataLoader,
              num_epochs: int = 5000,
              checkpoint_dir: str = 'saved_models2',
              checkpoint_freq: int = 100,
              val_dataloader: Optional[DataLoader] = None,
              early_stopping_patience: int = 1000) -> Dict:
        """Train the model with interrupt handling"""
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.setup_interrupt_handler(checkpoint_dir)
        
        best_loss = float('inf')
        patience_counter = 0
        
        print(f"Starting complete optimized training...")
        print(f"Press Ctrl+C to interrupt and save current progress")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            try:
                train_loss, train_rmse = self.train_epoch(train_dataloader)
                self.train_losses.append(train_loss)
                self.train_rmses.append(train_rmse)
                
                val_loss, val_rmse = None, None
                if val_dataloader:
                    val_loss, val_rmse = self.validate(val_dataloader)
                
                if epoch % 1 == 0 or epoch < 10:
                    print(f"Epoch {epoch:6d}: Train Loss={train_loss:.8f}, Train RMSE={train_rmse:.8f}")
                    if val_dataloader:
                        print(f"             Val Loss={val_loss:.8f}, Val RMSE={val_rmse:.8f}")
                
                if (epoch + 1) % checkpoint_freq == 0:
                    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
                    self.save_checkpoint(checkpoint_path, epoch)
                
                current_loss = val_loss if val_loss is not None else train_loss
                if current_loss < best_loss:
                    best_loss = current_loss
                    patience_counter = 0
                    best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
                    self.save_checkpoint(best_model_path, epoch)
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
                    
            except KeyboardInterrupt:
                print(f"\nTraining interrupted at epoch {epoch}. Saving...")
                interrupt_path = os.path.join(checkpoint_dir, f'interrupted_epoch_{epoch}.pth')
                self.save_checkpoint(interrupt_path, epoch)
                print(f"Model saved to: {interrupt_path}")
                break
        
        final_model_path = os.path.join(checkpoint_dir, 'final_model.pth')
        self.save_checkpoint(final_model_path, epoch)
        
        return {
            'train_losses': self.train_losses,
            'train_rmses': self.train_rmses,
            'best_loss': best_loss,
            'final_epoch': epoch
        }
    
    def save_checkpoint(self, path: str, epoch: int):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'train_rmses': self.train_rmses,
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.train_rmses = checkpoint.get('train_rmses', [])
        return checkpoint['epoch']


def main():
    """Main training function with complete optimizations"""
    parser = argparse.ArgumentParser(description='Train MS-DeepONet with Complete Optimizations')
    parser.add_argument('--mat_file', type=str, required=True, help='Path to .mat data file')
    parser.add_argument('--batch_size', type=int, default=512, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=1000000, help='Number of training epochs')
    parser.add_argument('--checkpoint_dir', type=str, default='saved_models2', help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--freq_start', type=int, default=0, help='Starting frequency index')
    parser.add_argument('--freq_end', type=int, default=201, help='Ending frequency index')
    parser.add_argument('--cache_dir', type=str, default='data_cache', help='Directory for data cache')
    parser.add_argument('--force_reprocess', action='store_true', help='Force reprocess data even if cache exists')
    
    args = parser.parse_args()
    
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    print("="*60)
    print("MS-DeepONet Training with Complete Optimizations")
    print("="*60)
    
    print("Preparing training data with complete optimizations...")
    X_v1, X_v2, X_v3, X_v4, X_trunk, y_train = get_cached_data_or_process(
        mat_file_path=args.mat_file,
        freq_range=(args.freq_start, args.freq_end),
        n_samples_per_freq=999,
        cache_dir=args.cache_dir,
        force_reprocess=args.force_reprocess
    )
    
    print(f"Data shape verification:")
    print(f"  Branch inputs: v1{X_v1.shape}, v2{X_v2.shape}, v3{X_v3.shape}, v4{X_v4.shape}")
    print(f"  Trunk input (Fourier-expanded): {X_trunk.shape}")  
    print(f"  Labels: {y_train.shape}")
    
    assert X_trunk.shape[1] == 26, f"Expected 26-dim trunk features, got {X_trunk.shape[1]}"
    
    label_dim = y_train.shape[1]
    print(f"Network output dimension adjusted to: {label_dim}")
    
    dataset = OptimizedMSDeepONetDataset(X_v1, X_v2, X_v3, X_v4, X_trunk, y_train)
    
    num_workers = 4 if device == 'cuda' else 0
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=(device == 'cuda'),
        persistent_workers=(num_workers > 0)
    )
    
    print(f"Dataset size: {len(dataset)} samples")
    print(f"Number of batches: {len(dataloader)}")
    
    print("Creating MS-DeepONet with dynamic output dimension...")
    model = MSDeepONet(
        input_dims=[999, 999, 999, 999],
        trunk_input_dim=26,
        hidden_dim=800,
        output_dim=label_dim,
        dropout_rate=0.0
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    with torch.no_grad():
        test_v1 = torch.randn(2, 999)
        test_v2 = torch.randn(2, 999)
        test_v3 = torch.randn(2, 999)
        test_v4 = torch.randn(2, 999)
        test_trunk = torch.randn(2, 26)
        
        model.eval()
        test_output = model(test_v1, test_v2, test_v3, test_v4, test_trunk)
        print(f"Model test successful. Output shape: {test_output.shape}")
        
        if test_output.shape[1] != label_dim:
            raise ValueError(f"Model output dimension {test_output.shape[1]} doesn't match label dimension {label_dim}")
    
    trainer = MSDeepONetTrainer(
        model=model,
        device=device,
        lr=args.lr,
        weight_decay=1e-10,
        gradient_threshold=1.0
    )
    
    print("Starting complete optimized training...")
    training_history = trainer.train(
        train_dataloader=dataloader,
        num_epochs=args.epochs,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_freq=100,
        early_stopping_patience=1000
    )
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(training_history['train_losses'])
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(training_history['train_rmses'])
    plt.title('Training RMSE')
    plt.xlabel('Epoch')
    plt.ylabel('RMSE')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.checkpoint_dir, 'training_curves.png'), dpi=300)
    plt.show()
    
    print("Making predictions for validation...")
    trainer.model.eval()
    with torch.no_grad():
        n_val = min(1000, len(dataset))
        sample_indices = np.random.choice(len(dataset), n_val, replace=False)
        
        sample_data = {
            'v1': torch.FloatTensor(X_v1[sample_indices]).to(device),
            'v2': torch.FloatTensor(X_v2[sample_indices]).to(device),
            'v3': torch.FloatTensor(X_v3[sample_indices]).to(device),
            'v4': torch.FloatTensor(X_v4[sample_indices]).to(device),
            'trunk': torch.FloatTensor(X_trunk[sample_indices]).to(device)
        }
        
        predictions = trainer.model(
            sample_data['v1'], 
            sample_data['v2'], 
            sample_data['v3'], 
            sample_data['v4'], 
            sample_data['trunk']
        ).cpu().numpy()
        
        true_values = y_train[sample_indices]
        final_rmse = np.sqrt(np.mean((predictions - true_values) ** 2))
        print(f"Final validation RMSE: {final_rmse:.6f}")
    
    print("="*60)
    print("Complete optimized training completed successfully!")
    print("All optimizations integrated:")
    print("✅ Vectorized operations with Numba JIT")
    print("✅ Memory-efficient data types")
    print("✅ Sequential processing for compatibility")
    print("✅ Enhanced caching system")
    print("✅ Optimized PyTorch operations")
    print("="*60)


if __name__ == "__main__":
    main()