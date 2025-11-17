"""
Optimized Data Generator for MS-DeepONet Training
Drop-in replacement for original data_generator.py with performance optimizations
"""

import numpy as np
import torch
from typing import Tuple, List
import scipy.io as sio

# Try to import numba for JIT compilation
try:
    from numba import jit, prange
    NUMBA_AVAILABLE = True
except ImportError:
    print("Numba not available, using standard NumPy operations...")
    NUMBA_AVAILABLE = False
    # Create dummy decorators if numba is not available
    def jit(nopython=True):
        def decorator(func):
            return func
        return decorator
    
    def prange(x):
        return range(x)


def piecewise_cr(z_pos: float) -> Tuple[float, float]:
    """
    Piecewise medium parameters function for stratified ocean environment
    """
    if z_pos <= 100:
        c_val = 1500.0
        rho_val = 1000.0
    elif z_pos <= 200:
        c_val = 1700.0
        rho_val = 1500.0
    elif z_pos <= 250:
        c_val = 1800.0
        rho_val = 1500.0
    else:
        c_val = 1800.0
        rho_val = 1500.0
    
    return c_val, rho_val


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


def map_to_neg1_pos1(X: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Map values to [-1, 1] range for neural network training
    """
    denom = max_val - min_val
    if abs(denom) < 1e-15:
        return X
    else:
        return 2 * (X - min_val) / denom - 1


def map_to_neg1_pos1_vectorized(X: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Optimized vectorized mapping to [-1, 1] range
    """
    denom = max_val - min_val
    if abs(denom) < 1e-15:
        return X.astype(X.dtype)
    else:
        result = 2.0 * (X - min_val) / denom - 1.0
        return result.astype(X.dtype)


def fourier_expand_1d(data: np.ndarray, frequencies: List[int] = [1, 3, 5, 2, 4, 6]) -> np.ndarray:
    """
    Fourier feature expansion for improved neural network representation
    Applied during data preprocessing to enhance coordinate encoding
    
    Args:
        data: Input data [N x 1] 
        frequencies: Frequency coefficients [1, 3, 5, 2, 4, 6]
        
    Returns:
        expanded: [N x 13] - original + 12 fourier features
    """
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    # Start with original data
    expanded_features = [data]  # [N x 1]
    
    # Add cosine and sine for each frequency
    for freq in frequencies:
        expanded_features.append(np.cos(np.pi * freq * data))  # [N x 1]
        expanded_features.append(np.sin(np.pi * freq * data))  # [N x 1]
    
    # Concatenate: original + 2*6 = 13 features
    return np.concatenate(expanded_features, axis=1)  # [N x 13]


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


class CorrectedPaDataGenerator:
    """
    Pressure acoustic data generator for multi-scale DeepONet training
    Handles complex pressure field data with proper dimensional consistency
    """
    def __init__(self, 
                 pressure_full: np.ndarray,
                 r: np.ndarray, 
                 z: np.ndarray,
                 freq: float,
                 current_kl: int,
                 c0: float = 1500.0,
                 I_value: float = 1.0):
        """
        Args:
            pressure_full: Full complex pressure field [freq_count x Z_count x R_count]
            r: Range array [R_count] 
            z: Depth array [Z_count]
            freq: Frequency in Hz
            current_kl: Current frequency/layer index for data generation
            c0: Reference sound speed
            I_value: Reference intensity
        """
        self.pressure_full = pressure_full
        self.r = r
        self.z = z
        self.freq = freq
        self.current_kl = current_kl
        self.omega = 2 * np.pi * freq
        self.c0 = c0
        self.I_value = I_value
        
        self.R_count = len(r)
        self.Z_count = len(z)
        
        # Extract the reference slice (first slice) for normalization parameters
        # Follow original data format: pressure1=squeeze(pressure(1,:,:))
        if pressure_full.ndim == 3:
            # Maintain proper depth x range format
            pressure_ref = pressure_full[0, :, :]  # [Z_count x R_count] - proper depth×range format
            self.pressure_current = pressure_full[current_kl, :, :]  # Current layer - proper format
        else:
            pressure_ref = pressure_full
            self.pressure_current = pressure_full
        
        # Global normalization parameters based on first slice (index 1 in MATLAB corresponds to index 0 in Python)
        self.real_pres_min = np.min(np.real(pressure_ref))
        self.real_pres_max = np.max(np.real(pressure_ref))
        self.imag_pres_min = np.min(np.imag(pressure_ref))
        self.imag_pres_max = np.max(np.imag(pressure_ref))
    
    def generate_training_data(self,
                              n_train: int = 999,
                              m: int = 999,
                              p: int = 999, 
                              delta_r_candidates: List[float] = [0.1],
                              kl: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate training samples following the established data generation protocol
        """
        
        # Pre-allocate lists
        cell_v1 = []
        cell_v2 = []
        cell_v3 = []
        cell_v4 = []
        cell_trunk = []
        cell_label1 = []
        cell_label2 = []
        
        # Use current layer pressure data
        pressure_layer = self.pressure_current
        
        for n in range(n_train):
            # 1) Fixed initial rIndex=0 (MATLAB rIndex=1 corresponds to Python 0)
            r_index = 0
            
            # 2) Randomly select delta_r
            delta_r = np.random.choice(delta_r_candidates)
            
            # 3) Find target rIndex
            r_target_val = self.r[r_index] + delta_r
            r_index_target = np.argmin(np.abs(self.r - r_target_val))
            
            # 4) Randomly select m depth indices for branch input
            if m >= self.Z_count:
                # If m>=Z_count, select all depth points
                sensor_indices = np.arange(self.Z_count)
            else:
                sensor_indices = np.sort(np.random.choice(self.Z_count, m, replace=False))
            
            # 5) Randomly select p depth indices for trunk input  
            if p >= self.Z_count:
                trunk_indices = np.arange(self.Z_count)
            else:
                trunk_indices = np.sort(np.random.choice(self.Z_count, p, replace=False))
            
            # Branch network inputs (v1, v2, v3, v4)
            v1_arr = np.real(pressure_layer[sensor_indices, r_index])
            v2_arr = np.imag(pressure_layer[sensor_indices, r_index])
            
            # Medium parameters
            v3_arr = np.zeros(len(sensor_indices))
            v4_arr = np.zeros(len(sensor_indices))
            
            for i in range(len(sensor_indices)):
                z_pos = self.z[sensor_indices[i]]
                c_val, rho_val = piecewise_cr(z_pos)
                v3_arr[i] = self.c0 / c_val
                v4_arr[i] = (self.c0 * rho_val) / (self.omega * self.I_value)
            
            # Trunk network input - Each sample gets one trunk coordinate
            # Following original logic: cell_trunk{n} = trunk_coords(n,:)
            if n < len(trunk_indices):
                trunk_coord = np.array([delta_r, self.z[trunk_indices[n]]])
            else:
                # If n exceeds trunk_indices length, cycle through
                trunk_coord = np.array([delta_r, self.z[trunk_indices[n % len(trunk_indices)]]])
            
            # Label generation - Following original horizontal concatenation logic
            # pressure_layer is now in correct [Z_count x R_count] format, no transpose needed
            y_arr1 = np.real(pressure_layer[trunk_indices, :])  # [p x R_count]
            y_arr2 = np.imag(pressure_layer[trunk_indices, :])  # [p x R_count]
            
            # Following original logic: cell_label1{n} = y_arr1(n,:)'
            if n < len(trunk_indices):
                label1_row = y_arr1[n, :]  # Take nth row
                label2_row = y_arr2[n, :]  # Take nth row
            else:
                label1_row = y_arr1[n % len(trunk_indices), :]
                label2_row = y_arr2[n % len(trunk_indices), :]
            
            # Store to lists
            cell_v1.append(v1_arr)
            cell_v2.append(v2_arr)
            cell_v3.append(v3_arr)
            cell_v4.append(v4_arr)
            cell_trunk.append(trunk_coord)
            cell_label1.append(label1_row)  # [R_count]
            cell_label2.append(label2_row)  # [R_count]
        
        # Merge branch network data
        # Handle different lengths
        max_len = max(len(arr) for arr in cell_v1)
        
        X_train_v1 = np.zeros((n_train, max_len))
        X_train_v2 = np.zeros((n_train, max_len))
        X_train_v3 = np.zeros((n_train, max_len))
        X_train_v4 = np.zeros((n_train, max_len))
        
        for i in range(n_train):
            curr_len = len(cell_v1[i])
            X_train_v1[i, :curr_len] = cell_v1[i]
            X_train_v2[i, :curr_len] = cell_v2[i]
            X_train_v3[i, :curr_len] = cell_v3[i]
            X_train_v4[i, :curr_len] = cell_v4[i]
        
        # Merge trunk and label data
        X_train_trunk = np.vstack(cell_trunk)  # [n_train x 2]
        
        # Horizontal concatenation of labels (following original logic)
        y_train1 = np.column_stack(cell_label1)  # [R_count x n_train]
        y_train2 = np.column_stack(cell_label2)  # [R_count x n_train]
        
        # Transpose to match expected output format
        y_train1 = y_train1.T  # [n_train x R_count]
        y_train2 = y_train2.T  # [n_train x R_count]
        
        # Apply global normalization (based on first slice parameters)
        X_train_v1 = map_to_neg1_pos1(X_train_v1, self.real_pres_min, self.real_pres_max)
        X_train_v2 = map_to_neg1_pos1(X_train_v2, self.imag_pres_min, self.imag_pres_max)
        y_train1 = map_to_neg1_pos1(y_train1, self.real_pres_min, self.real_pres_max)
        y_train2 = map_to_neg1_pos1(y_train2, self.imag_pres_min, self.imag_pres_max)
        
        # Merge real and imaginary labels
        y_train = np.hstack([y_train1, y_train2])  # [n_train x 2*R_count]
        
        return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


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
        
        # Pre-compute medium parameters for all depths if numba is available
        if NUMBA_AVAILABLE:
            self.c_vals, self.rho_vals = piecewise_cr_vectorized(self.z)
        else:
            # Fallback to standard computation
            self.c_vals = np.zeros_like(self.z)
            self.rho_vals = np.zeros_like(self.z)
            for i, z_pos in enumerate(self.z):
                c_val, rho_val = piecewise_cr(z_pos)
                self.c_vals[i] = c_val
                self.rho_vals[i] = rho_val
    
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
        pressure_real = np.real(pressure_layer).astype(np.float32)
        pressure_imag = np.imag(pressure_layer).astype(np.float32)
        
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
        
        # Apply normalization vectorized - now with consistent types
        if NUMBA_AVAILABLE:
            X_train_v1 = map_to_neg1_pos1_vectorized(X_train_v1, self.real_pres_min, self.real_pres_max)
            X_train_v2 = map_to_neg1_pos1_vectorized(X_train_v2, self.imag_pres_min, self.imag_pres_max)
            y_train1 = map_to_neg1_pos1_vectorized(y_train1, self.real_pres_min, self.real_pres_max)
            y_train2 = map_to_neg1_pos1_vectorized(y_train2, self.imag_pres_min, self.imag_pres_max)
        else:
            X_train_v1 = map_to_neg1_pos1(X_train_v1, self.real_pres_min, self.real_pres_max)
            X_train_v2 = map_to_neg1_pos1(X_train_v2, self.imag_pres_min, self.imag_pres_max)
            y_train1 = map_to_neg1_pos1(y_train1, self.real_pres_min, self.real_pres_max)
            y_train2 = map_to_neg1_pos1(y_train2, self.imag_pres_min, self.imag_pres_max)
        
        # Combine labels
        y_train = np.hstack([y_train1, y_train2])
        
        return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


def prepare_training_data_corrected(mat_file_path: str, 
                                   freq_range: Tuple[int, int] = (0, 201),
                                   n_samples_per_freq: int = 999,
                                   apply_fourier_expansion: bool = True) -> Tuple[np.ndarray, ...]:
    """
    Prepare training data with robust complex data loading and preprocessing
    Optimized version that maintains compatibility with original interface
    """
    # Load data with robust handling of complex data formats
    print("Loading .mat data file...")
    try:
        # First try scipy.io
        import scipy.io as sio
        data = sio.loadmat(mat_file_path)
        P1 = data['P1']
        freq_array = data['freq'].flatten() if 'freq' in data else data.get('freq1', np.array([])).flatten()
        rt = data['rt'].flatten() if 'rt' in data else data.get('r', np.array([])).flatten()
        zt = data['zt'].flatten() if 'zt' in data else data.get('z', np.array([])).flatten()
        
        print("Loaded with scipy.io")
        
    except (NotImplementedError, OSError):
        # Use h5py for MATLAB v7.3+ files
        print("scipy.io failed, trying h5py...")
        import h5py
        with h5py.File(mat_file_path, 'r') as f:
            # Handle P1 data
            P1_raw = np.array(f['P1'])
            
            # Check if P1 is stored as complex struct
            if P1_raw.dtype.names is not None:
                if 'real' in P1_raw.dtype.names and 'imag' in P1_raw.dtype.names:
                    P1 = P1_raw['real'] + 1j * P1_raw['imag']
                else:
                    P1 = P1_raw
            else:
                P1 = P1_raw
            
            # Handle freq data
            freq_key = 'freq' if 'freq' in f else 'freq1' if 'freq1' in f else None
            if freq_key:
                freq_array = np.array(f[freq_key]).flatten()
            else:
                raise KeyError("Cannot find frequency array in .mat file")
            
            # Handle rt data  
            rt_key = 'rt' if 'rt' in f else 'r' if 'r' in f else None
            if rt_key:
                rt = np.array(f[rt_key]).flatten()
            else:
                raise KeyError("Cannot find range array in .mat file")
            
            # Handle zt data
            zt_key = 'zt' if 'zt' in f else 'z' if 'z' in f else None  
            if zt_key:
                zt = np.array(f[zt_key]).flatten()
            else:
                raise KeyError("Cannot find depth array in .mat file")
                
            # Transpose P1 if needed (h5py reads in different order than MATLAB)
            if P1.ndim == 3:
                # Ensure correct dimension order [freq, depth, range]
                P1 = np.transpose(P1, (2, 1, 0))  # Adjust based on actual data layout
        
        print("Loaded with h5py")
    
    # Convert to memory-efficient types for optimization
    P1 = P1.astype(np.complex64)  # Use float32 precision for memory efficiency
    rt = rt.astype(np.float32)
    zt = zt.astype(np.float32)
    
    # Handle complex data format conversion
    if P1.dtype.names is not None:
        # P1 is stored as structured array with real/imag fields
        if 'real' in P1.dtype.names and 'imag' in P1.dtype.names:
            print("Converting structured complex data to standard complex format...")
            P1 = P1['real'] + 1j * P1['imag']
        else:
            print("Warning: Unknown structured data format")
    
    print(f"Data loaded successfully:")
    print(f"  P1 shape: {P1.shape}, dtype: {P1.dtype}")
    print(f"  freq shape: {freq_array.shape}")  
    print(f"  rt shape: {rt.shape}")
    print(f"  zt shape: {zt.shape}")
    
    # Verify P1 is now proper complex type
    if not np.iscomplexobj(P1):
        print("Warning: P1 is not complex type, this may cause issues")
    
    # Remove first depth point: P1(:,1,:) = [];
    print("Removing first depth point from P1...")
    if P1.ndim == 3:
        P1 = P1[:, 1:, :]  # Remove first point in depth dimension
        print(f"P1 shape after removing first depth point: {P1.shape}")
    
    # Use zt(2:end)
    zt_used = zt[1:] if len(zt) > 1 else zt
    print(f"Using zt from index 1: {len(zt_used)} depth points")
    
    # Global normalization parameters (based on first slice)
    print("Calculating global normalization parameters from first slice...")
    pressure_first = P1[0, :, :]  # [Z_count x R_count] - correct format, no transpose
    
    # Ensure pressure_first is proper complex array
    if pressure_first.dtype.names is not None:
        if 'real' in pressure_first.dtype.names and 'imag' in pressure_first.dtype.names:
            pressure_first = pressure_first['real'] + 1j * pressure_first['imag']
    
    global_real_min = np.min(np.real(pressure_first))
    global_real_max = np.max(np.real(pressure_first))
    global_imag_min = np.min(np.imag(pressure_first))
    global_imag_max = np.max(np.imag(pressure_first))
    
    print(f"Global normalization (first slice): Real[{global_real_min:.6f}, {global_real_max:.6f}], Imag[{global_imag_min:.6f}, {global_imag_max:.6f}]")
    
    # Data collection with optimization
    print("Processing frequencies with optimizations...")
    all_data = []
    
    for i in range(freq_range[0], freq_range[1]):
        if i >= len(freq_array):
            continue
            
        if i % 20 == 0:  # Progress indicator every 20 frequencies
            print(f"Processing frequency {i}: {freq_array[i]:.1f} Hz")
        
        # Use optimized generator if numba is available, otherwise fallback to original
        if NUMBA_AVAILABLE:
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
        else:
            generator = CorrectedPaDataGenerator(
                pressure_full=P1,
                r=rt,
                z=zt_used,
                freq=freq_array[i],
                current_kl=i
            )
            
            X_v1, X_v2, X_v3, X_v4, X_trunk, y = generator.generate_training_data(
                n_train=n_samples_per_freq,
                m=999,
                p=999,
                delta_r_candidates=[0.1],
                kl=i
            )
        
        all_data.append((X_v1, X_v2, X_v3, X_v4, X_trunk, y))
    
    # Continue with rest of the function as before...
    print("Combining all frequency data...")
    X_train_v1 = np.vstack([data[0] for data in all_data])
    X_train_v2 = np.vstack([data[1] for data in all_data])
    X_train_v3 = np.vstack([data[2] for data in all_data])
    X_train_v4 = np.vstack([data[3] for data in all_data])
    X_train_trunk = np.vstack([data[4] for data in all_data])
    y_train = np.vstack([data[5] for data in all_data])
    
    # Additional v3, v4 normalization (following main script logic)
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
    
    # Fourier expansion applied in preprocessing stage
    if apply_fourier_expansion:
        print("Applying Fourier expansion (preprocessing)...")
        
        # Use optimized version if available
        if NUMBA_AVAILABLE:
            trunk_aug1 = fourier_expand_1d_optimized(X_train_trunk[:, 0:1], [1, 3, 5, 2, 4, 6])  # [N x 13]
            trunk_aug2 = fourier_expand_1d_optimized(X_train_trunk[:, 1:2], [1, 3, 5, 2, 4, 6])  # [N x 13]
        else:
            trunk_aug1 = fourier_expand_1d(X_train_trunk[:, 0], [1, 3, 5, 2, 4, 6])  # [N x 13]
            trunk_aug2 = fourier_expand_1d(X_train_trunk[:, 1], [1, 3, 5, 2, 4, 6])  # [N x 13]
        
        # X_train_trunk(:,1:13)=trunk_aug1; X_train_trunk(:,14:26)=trunk_aug2;
        X_train_trunk_expanded = np.zeros((X_train_trunk.shape[0], 26))
        X_train_trunk_expanded[:, 0:13] = trunk_aug1
        X_train_trunk_expanded[:, 13:26] = trunk_aug2
        
        X_train_trunk = X_train_trunk_expanded
        print(f"Trunk expanded to shape: {X_train_trunk.shape}")
    
    print(f"Final data shapes:")
    print(f"  X_v1: {X_train_v1.shape}, X_v2: {X_train_v2.shape}")
    print(f"  X_v3: {X_train_v3.shape}, X_v4: {X_train_v4.shape}")
    print(f"  X_trunk: {X_train_trunk.shape}, y_train: {y_train.shape}")
    
    # Show performance information
    if NUMBA_AVAILABLE:
        print("Optimizations applied: Numba JIT compilation, vectorized operations")
    else:
        print("Running with standard NumPy operations (Numba not available)")
    
    return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk, y_train


if __name__ == "__main__":
    print("Testing optimized data generator...")
    
    # Create dummy data
    R_count, Z_count, F_count = 100, 200, 10
    r_array = np.linspace(0.1, 100, R_count)
    z_array = np.linspace(0, 500, Z_count)
    
    pressure_field = np.random.randn(F_count, Z_count, R_count) + 1j * np.random.randn(F_count, Z_count, R_count)
    
    generator = CorrectedPaDataGenerator(
        pressure_full=pressure_field,
        r=r_array,
        z=z_array,
        freq=100.0,
        current_kl=5
    )
    
    X_v1, X_v2, X_v3, X_v4, X_trunk, y = generator.generate_training_data(
        n_train=50, m=100, p=50, delta_r_candidates=[0.1]
    )
    
    print(f"Output shapes: v1{X_v1.shape}, v2{X_v2.shape}, v3{X_v3.shape}")
    print(f"               v4{X_v4.shape}, trunk{X_trunk.shape}, y{y.shape}")
    
    # Test Fourier expansion
    test_data = np.random.randn(100, 1)
    expanded = fourier_expand_1d(test_data, [1, 3, 5, 2, 4, 6])
    print(f"Fourier expansion: {test_data.shape} -> {expanded.shape}")
    
    print("Optimized data generator test completed!")