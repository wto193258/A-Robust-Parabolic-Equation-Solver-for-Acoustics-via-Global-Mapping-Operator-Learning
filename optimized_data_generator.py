"""
Optimized Data Generator for MS-DeepONet Training
High-performance version with vectorized operations and memory optimization
"""

import numpy as np
import torch
from typing import Tuple, List
import scipy.io as sio
from numba import jit, prange
import multiprocessing as mp
from functools import partial


@jit(nopython=True)
def piecewise_cr_vectorized(z_positions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized piecewise medium parameters function
    """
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


@jit(nopython=True)
def map_to_neg1_pos1_vectorized(X: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Vectorized mapping to [-1, 1] range
    """
    denom = max_val - min_val
    if abs(denom) < 1e-15:
        return X
    else:
        return 2 * (X - min_val) / denom - 1


def fourier_expand_1d_optimized(data: np.ndarray, frequencies: List[int] = [1, 3, 5, 2, 4, 6]) -> np.ndarray:
    """
    Optimized Fourier expansion using vectorized operations
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    # Pre-allocate output array
    n_features = 1 + 2 * len(frequencies)  # original + 2*6 = 13
    output = np.empty((data.shape[0], n_features), dtype=np.float32)
    
    # Original data
    output[:, 0] = data[:, 0]
    
    # Vectorized Fourier features
    for i, freq in enumerate(frequencies):
        cos_idx = 1 + 2 * i
        sin_idx = 2 + 2 * i
        output[:, cos_idx] = np.cos(np.pi * freq * data[:, 0])
        output[:, sin_idx] = np.sin(np.pi * freq * data[:, 0])
    
    return output


class OptimizedPaDataGenerator:
    """
    Optimized pressure acoustic data generator with vectorized operations
    """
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
        
        # Extract pressure data and convert to float32 for memory efficiency
        if pressure_full.ndim == 3:
            pressure_ref = pressure_full[0, :, :].astype(np.complex64)
            self.pressure_current = pressure_full[current_kl, :, :].astype(np.complex64)
        else:
            pressure_ref = pressure_full.astype(np.complex64)
            self.pressure_current = pressure_full.astype(np.complex64)
        
        # Global normalization parameters
        self.real_pres_min = float(np.min(np.real(pressure_ref)))
        self.real_pres_max = float(np.max(np.real(pressure_ref)))
        self.imag_pres_min = float(np.min(np.imag(pressure_ref)))
        self.imag_pres_max = float(np.max(np.imag(pressure_ref)))
        
        # Pre-compute medium parameters for all depths
        self.c_vals, self.rho_vals = piecewise_cr_vectorized(self.z)
    
    def generate_training_data_optimized(self,
                                       n_train: int = 999,
                                       m: int = 999,
                                       p: int = 999, 
                                       delta_r_candidates: List[float] = [0.1],
                                       kl: int = 1) -> Tuple[np.ndarray, ...]:
        """
        Optimized training data generation with vectorized operations
        """
        
        # Pre-allocate all arrays
        max_sensor_len = min(m, self.Z_count)
        X_train_v1 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v2 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v3 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_v4 = np.zeros((n_train, max_sensor_len), dtype=np.float32)
        X_train_trunk = np.zeros((n_train, 2), dtype=np.float32)
        
        # Pre-allocate label arrays
        y_train1 = np.zeros((n_train, self.R_count), dtype=np.float32)
        y_train2 = np.zeros((n_train, self.R_count), dtype=np.float32)
        
        # Generate all random indices at once
        np.random.seed(42)  # For reproducibility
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
        
        # Fixed parameters
        r_index = 0
        delta_r = delta_r_candidates[0] if delta_r_candidates else 0.1
        
        # Extract pressure slice once
        pressure_layer = self.pressure_current
        pressure_real = np.real(pressure_layer)
        pressure_imag = np.imag(pressure_layer)
        
        # Vectorized processing
        for n in range(n_train):
            sensor_indices = all_sensor_indices[n]
            trunk_indices = all_trunk_indices[n]
            
            # Branch inputs - vectorized extraction
            actual_len = len(sensor_indices)
            X_train_v1[n, :actual_len] = pressure_real[sensor_indices, r_index]
            X_train_v2[n, :actual_len] = pressure_imag[sensor_indices, r_index]
            
            # Medium parameters - use pre-computed values
            X_train_v3[n, :actual_len] = self.c0 / self.c_vals[sensor_indices]
            X_train_v4[n, :actual_len] = (self.c0 * self.rho_vals[sensor_indices]) / (self.omega * self.I_value)
            
            # Trunk coordinates
            trunk_idx = min(n, len(trunk_indices) - 1)
            X_train_trunk[n] = [delta_r, self.z[trunk_indices[trunk_idx]]]
            
            # Labels - vectorized extraction
            label_idx = min(n, len(trunk_indices) - 1)
            y_train1[n] = pressure_real[trunk_indices[label_idx], :]
            y_train2[n] = pressure_imag[trunk_indices[label_idx], :]
        
        # Apply normalization vectorized
        X_train_v1 = map_to_neg1_pos1_vectorized(X_train_v1, self.real_pres_min, self.real_pres_max)
        X_train_v2 = map_to_neg1_pos1_vectorized(X_train_v2, self.imag_pres_min, self.imag_pres_max)
        y_train1 = map_to_neg1_pos1_vectorized(y_train1, self.real_pres_min, self.real_pres_max)
        y_train2 = map_to_neg1_pos1_vectorized(y_train2, self.imag_pres_min, self.imag_pres_max)
        
        # Combine labels
        y_train = np.hstack([y_train1, y_train2])
        
        return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


def process_frequency_batch(args):
    """
    Process a batch of frequencies in parallel
    """
    freq_indices, P1, rt, zt_used, freq_array, n_samples_per_freq = args
    
    batch_data = []
    for i in freq_indices:
        if i >= len(freq_array):
            continue
            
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
        
        batch_data.append((X_v1, X_v2, X_v3, X_v4, X_trunk, y))
    
    return batch_data


def prepare_training_data_optimized(mat_file_path: str, 
                                   freq_range: Tuple[int, int] = (0, 201),
                                   n_samples_per_freq: int = 999,
                                   apply_fourier_expansion: bool = True,
                                   n_processes: int = None) -> Tuple[np.ndarray, ...]:
    """
    Optimized data preparation with parallel processing and memory efficiency
    """
    print("Loading .mat data file with optimizations...")
    
    # Load data with memory mapping when possible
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
            # Handle P1 data with memory efficiency
            P1_raw = np.array(f['P1'])
            
            if P1_raw.dtype.names is not None:
                if 'real' in P1_raw.dtype.names and 'imag' in P1_raw.dtype.names:
                    P1 = P1_raw['real'] + 1j * P1_raw['imag']
                else:
                    P1 = P1_raw
            else:
                P1 = P1_raw
            
            # Handle other arrays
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
    
    # Convert to memory-efficient types
    P1 = P1.astype(np.complex64)  # Use float32 precision for memory efficiency
    rt = rt.astype(np.float32)
    zt = zt.astype(np.float32)
    
    # Handle complex data format conversion
    if P1.dtype.names is not None:
        if 'real' in P1.dtype.names and 'imag' in P1.dtype.names:
            print("Converting structured complex data...")
            P1 = P1['real'] + 1j * P1['imag']
    
    print(f"Data loaded successfully:")
    print(f"  P1 shape: {P1.shape}, dtype: {P1.dtype}")
    print(f"  Memory usage: {P1.nbytes / 1024**3:.2f} GB")
    
    # Apply MATLAB processing
    print("Applying MATLAB data processing...")
    P1 = P1[:, 1:, :]
    zt_used = zt[1:]
    
    # Calculate global normalization parameters
    print("Calculating global normalization parameters...")
    pressure_first = P1[0, :, :]
    global_real_min = float(np.min(np.real(pressure_first)))
    global_real_max = float(np.max(np.real(pressure_first)))
    global_imag_min = float(np.min(np.imag(pressure_first)))
    global_imag_max = float(np.max(np.imag(pressure_first)))
    
    print(f"Global normalization: Real[{global_real_min:.6f}, {global_real_max:.6f}], Imag[{global_imag_min:.6f}, {global_imag_max:.6f}]")
    
    # Parallel processing setup
    if n_processes is None:
        n_processes = min(mp.cpu_count(), 8)  # Limit to 8 processes
    
    print(f"Processing frequencies {freq_range[0]} to {freq_range[1]-1} with {n_processes} processes...")
    
    # Split frequency range into batches for parallel processing
    freq_indices = list(range(freq_range[0], freq_range[1]))
    batch_size = max(1, len(freq_indices) // n_processes)
    freq_batches = [freq_indices[i:i+batch_size] for i in range(0, len(freq_indices), batch_size)]
    
    # Prepare arguments for parallel processing
    process_args = [(batch, P1, rt, zt_used, freq_array, n_samples_per_freq) for batch in freq_batches]
    
    # Process in parallel
    if n_processes > 1:
        with mp.Pool(n_processes) as pool:
            batch_results = pool.map(process_frequency_batch, process_args)
    else:
        batch_results = [process_frequency_batch(args) for args in process_args]
    
    # Combine all batch results
    print("Combining all frequency data...")
    all_data = []
    for batch_result in batch_results:
        all_data.extend(batch_result)
    
    if not all_data:
        raise ValueError("No data was processed!")
    
    # Pre-allocate final arrays for efficiency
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
    
    # Efficiently copy data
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
    
    # Additional normalization
    print("Applying additional normalization...")
    v3_min, v3_max = np.min(X_train_v3), np.max(X_train_v3)
    X_train_v3 = 2 * (X_train_v3 - v3_min) / (v3_max - v3_min) - 1
    
    v4_min, v4_max = np.min(X_train_v4), np.max(X_train_v4)
    X_train_v4 = 2 * (X_train_v4 - v4_min) / (v4_max - v4_min) - 1
    
    # Trunk coordinate normalization
    zt_min, zt_max = np.min(zt_used), np.max(zt_used)
    rt_min, rt_max = np.min(rt), np.max(rt)
    
    X_train_trunk[:, 1] = 2 * (X_train_trunk[:, 1] - zt_min) / (zt_max - zt_min) - 1
    X_train_trunk[:, 0] = 2 * (X_train_trunk[:, 0] - rt_min) / (rt_max - rt_min) - 1
    
    # Optimized Fourier expansion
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


if __name__ == "__main__":
    print("Testing optimized data generator...")
    
    # Performance comparison test
    import time
    
    R_count, Z_count, F_count = 100, 200, 10
    r_array = np.linspace(0.1, 100, R_count)
    z_array = np.linspace(0, 500, Z_count)
    
    pressure_field = np.random.randn(F_count, Z_count, R_count) + 1j * np.random.randn(F_count, Z_count, R_count)
    
    # Test optimized version
    start_time = time.time()
    generator = OptimizedPaDataGenerator(
        pressure_full=pressure_field,
        r=r_array,
        z=z_array,
        freq=100.0,
        current_kl=5
    )
    
    X_v1, X_v2, X_v3, X_v4, X_trunk, y = generator.generate_training_data_optimized(
        n_train=100, m=100, p=50, delta_r_candidates=[0.1]
    )
    optimized_time = time.time() - start_time
    
    print(f"Optimized version time: {optimized_time:.3f} seconds")
    print(f"Output shapes: v1{X_v1.shape}, v2{X_v2.shape}, v3{X_v3.shape}")
    print(f"               v4{X_v4.shape}, trunk{X_trunk.shape}, y{y.shape}")
    
    # Test Fourier expansion
    test_data = np.random.randn(1000, 1)
    start_time = time.time()
    expanded = fourier_expand_1d_optimized(test_data, [1, 3, 5, 2, 4, 6])
    fourier_time = time.time() - start_time
    
    print(f"Optimized Fourier expansion time: {fourier_time:.3f} seconds")
    print(f"Fourier expansion: {test_data.shape} -> {expanded.shape}")
    
    print("Optimized data generator test completed!")