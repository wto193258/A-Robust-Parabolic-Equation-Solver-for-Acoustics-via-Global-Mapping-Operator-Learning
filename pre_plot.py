"""
MS-DeepONet Prediction Visualization Script
Handles model prediction and visualization for acoustic transmission loss fields
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import os
from typing import Tuple, List
import scipy.io as sio
from ms_deeponet_network import MSDeepONet
from data_generator import fourier_expand_1d, map_to_neg1_pos1, piecewise_cr


def unmap_from_neg1_pos1(X_norm: np.ndarray, min_val: float, max_val: float) -> np.ndarray:
    """
    Map normalized data from [-1,1] back to original range
    """
    return (X_norm + 1) * (max_val - min_val) / 2 + min_val


def load_data_and_model(mat_file_path: str, model_path: str, device: str = 'cuda'):
    """
    Load data and trained model for prediction
    """
    print("="*60)
    print("Loading data and model")
    print("="*60)
    
    # Load .mat data file
    try:
        import scipy.io as sio
        data = sio.loadmat(mat_file_path)
        P1 = data['P1']
        freq_array = data['freq'].flatten()
        rt = data['rt'].flatten()
        zt = data['zt'].flatten()
        print("Data loaded with scipy.io")
        
    except (NotImplementedError, OSError):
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
            
            freq_array = np.array(f['freq']).flatten()
            rt = np.array(f['rt']).flatten()
            zt = np.array(f['zt']).flatten()
            
            if P1.ndim == 3:
                # Ensure correct dimension order [freq, depth, range]
                P1 = np.transpose(P1, (2, 1, 0))  # Adjust based on actual data layout
        
        print("Data loaded with h5py")
    
    # Apply MATLAB data processing
    print("Applying MATLAB data processing...")
    P1 = P1[:, 1:, :]  # Remove first depth point
    zt_used = zt[1:]   # Corresponding depth array
    
    print(f"  P1 shape after processing: {P1.shape}")
    print(f"  rt length: {len(rt)}")
    print(f"  zt_used length: {len(zt_used)}")
    
    # Calculate global normalization parameters (based on frequency 0)
    pressure_first = P1[0, :, :]
    global_real_min = np.min(np.real(pressure_first))
    global_real_max = np.max(np.real(pressure_first))
    global_imag_min = np.min(np.imag(pressure_first))
    global_imag_max = np.max(np.imag(pressure_first))
    
    print(f"Global normalization parameters (from freq 0):")
    print(f"  Real range: [{global_real_min:.6f}, {global_real_max:.6f}]")
    print(f"  Imag range: [{global_imag_min:.6f}, {global_imag_max:.6f}]")
    
    # Load trained model
    print(f"\nLoading trained model from: {model_path}")
    model = MSDeepONet(
        input_dims=[999, 999, 999, 999],
        trunk_input_dim=26,
        hidden_dim=800,
        output_dim=2000,
        dropout_rate=0.0
    )
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("Model loaded successfully")
    
    return P1, freq_array, rt, zt_used, model, (global_real_min, global_real_max, global_imag_min, global_imag_max)


def prepare_prediction_data_for_frequencies(P1: np.ndarray, 
                                          rt: np.ndarray,
                                          zt_used: np.ndarray,
                                          freq_array: np.ndarray,
                                          freq_indices: List[int],
                                          global_norm_params: Tuple[float, float, float, float]) -> Tuple[np.ndarray, ...]:
    """
    Prepare prediction data for specified frequencies
    """
    global_real_min, global_real_max, global_imag_min, global_imag_max = global_norm_params
    
    print(f"\nPreparing prediction data for frequency indices: {freq_indices}")
    
    all_data = []
    
    for freq_idx in freq_indices:
        print(f"Processing frequency {freq_idx}: {freq_array[freq_idx]:.1f} Hz")
        
        # Extract current frequency pressure data
        pressure_current = P1[freq_idx, :, :]
        freq_val = freq_array[freq_idx]
        omega = 2 * np.pi * freq_val
        
        # Generate 999 samples
        n_train = 999
        cell_v1 = []
        cell_v2 = []
        cell_v3 = []
        cell_v4 = []
        cell_trunk = []
        
        for n in range(n_train):
            # Following training logic
            r_index = 0
            delta_r = 0.1
            
            # Select depth indices
            m = 999
            p = 999
            
            if m >= len(zt_used):
                sensor_indices = np.arange(len(zt_used))
            else:
                np.random.seed(n)
                sensor_indices = np.sort(np.random.choice(len(zt_used), m, replace=False))
            
            if p >= len(zt_used):
                trunk_indices = np.arange(len(zt_used))
            else:
                np.random.seed(n + 1000)
                trunk_indices = np.sort(np.random.choice(len(zt_used), p, replace=False))
            
            # Branch network inputs
            v1_arr = np.real(pressure_current[sensor_indices, r_index])
            v2_arr = np.imag(pressure_current[sensor_indices, r_index])
            
            # Medium parameters
            v3_arr = np.zeros(len(sensor_indices))
            v4_arr = np.zeros(len(sensor_indices))
            
            for i in range(len(sensor_indices)):
                z_pos = zt_used[sensor_indices[i]]
                c_val, rho_val = piecewise_cr(z_pos)
                v3_arr[i] = 1500.0 / c_val
                v4_arr[i] = (1500.0 * rho_val) / (omega * 1.0)
            
            # trunk coordinates
            if n < len(trunk_indices):
                trunk_coord = np.array([delta_r, zt_used[trunk_indices[n]]])
            else:
                trunk_coord = np.array([delta_r, zt_used[trunk_indices[n % len(trunk_indices)]]])
            
            cell_v1.append(v1_arr)
            cell_v2.append(v2_arr)
            cell_v3.append(v3_arr)
            cell_v4.append(v4_arr)
            cell_trunk.append(trunk_coord)
        
        # Merge current frequency data
        max_len = max(len(arr) for arr in cell_v1)
        
        X_v1 = np.zeros((n_train, max_len))
        X_v2 = np.zeros((n_train, max_len))
        X_v3 = np.zeros((n_train, max_len))
        X_v4 = np.zeros((n_train, max_len))
        
        for i in range(n_train):
            curr_len = len(cell_v1[i])
            X_v1[i, :curr_len] = cell_v1[i]
            X_v2[i, :curr_len] = cell_v2[i]
            X_v3[i, :curr_len] = cell_v3[i]
            X_v4[i, :curr_len] = cell_v4[i]
        
        X_trunk = np.vstack(cell_trunk)
        
        all_data.append((X_v1, X_v2, X_v3, X_v4, X_trunk))
    
    # Merge all frequency data
    X_train_v1 = np.vstack([data[0] for data in all_data])
    X_train_v2 = np.vstack([data[1] for data in all_data])
    X_train_v3 = np.vstack([data[2] for data in all_data])
    X_train_v4 = np.vstack([data[3] for data in all_data])
    X_train_trunk = np.vstack([data[4] for data in all_data])
    
    # Apply normalization
    print("\nApplying normalization parameters...")
    
    X_train_v1 = map_to_neg1_pos1(X_train_v1, global_real_min, global_real_max)
    X_train_v2 = map_to_neg1_pos1(X_train_v2, global_imag_min, global_imag_max)
    
    v3_min, v3_max = np.min(X_train_v3), np.max(X_train_v3)
    X_train_v3 = 2 * (X_train_v3 - v3_min) / (v3_max - v3_min) - 1
    
    v4_min, v4_max = np.min(X_train_v4), np.max(X_train_v4)
    X_train_v4 = 2 * (X_train_v4 - v4_min) / (v4_max - v4_min) - 1
    
    # trunk coordinate normalization
    zt_min, zt_max = np.min(zt_used), np.max(zt_used)
    rt_min, rt_max = np.min(rt), np.max(rt)
    
    X_train_trunk[:, 1] = 2 * (X_train_trunk[:, 1] - zt_min) / (zt_max - zt_min) - 1
    X_train_trunk[:, 0] = 2 * (X_train_trunk[:, 0] - rt_min) / (rt_max - rt_min) - 1
    
    # Fourier expansion
    print("Applying Fourier expansion...")
    trunk_aug1 = fourier_expand_1d(X_train_trunk[:, 0], [1, 3, 5, 2, 4, 6])
    trunk_aug2 = fourier_expand_1d(X_train_trunk[:, 1], [1, 3, 5, 2, 4, 6])
    
    X_train_trunk_expanded = np.zeros((X_train_trunk.shape[0], 26))
    X_train_trunk_expanded[:, 0:13] = trunk_aug1
    X_train_trunk_expanded[:, 13:26] = trunk_aug2
    
    return X_train_v1, X_train_v2, X_train_v3, X_train_v4, X_train_trunk_expanded


def make_predictions(model: torch.nn.Module,
                    X_v1: np.ndarray, X_v2: np.ndarray, X_v3: np.ndarray, X_v4: np.ndarray,
                    X_trunk: np.ndarray,
                    device: str = 'cuda') -> np.ndarray:
    """
    Make predictions using trained model
    """
    print("\nMaking model predictions...")
    
    X_v1_torch = torch.FloatTensor(X_v1).to(device)
    X_v2_torch = torch.FloatTensor(X_v2).to(device)
    X_v3_torch = torch.FloatTensor(X_v3).to(device)
    X_v4_torch = torch.FloatTensor(X_v4).to(device)
    X_trunk_torch = torch.FloatTensor(X_trunk).to(device)
    
    batch_size = 512
    predictions = []
    
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X_v1), batch_size):
            end_idx = min(i + batch_size, len(X_v1))
            
            batch_pred = model(
                X_v1_torch[i:end_idx],
                X_v2_torch[i:end_idx],
                X_v3_torch[i:end_idx],
                X_v4_torch[i:end_idx],
                X_trunk_torch[i:end_idx]
            )
            
            predictions.append(batch_pred.cpu().numpy())
    
    y_pred = np.vstack(predictions)
    print(f"Prediction completed, output shape: {y_pred.shape}")
    
    return y_pred


def create_matlab_style_visualization(y_pred: np.ndarray,
                                    P1: np.ndarray,
                                    rt: np.ndarray,
                                    zt_used: np.ndarray,
                                    freq_array: np.ndarray,
                                    global_norm_params: Tuple[float, float, float, float],
                                    output_dir: str = "prediction_results"):
    """
    Create visualization following MATLAB style, with dimension fixes
    """
    global_real_min, global_real_max, global_imag_min, global_imag_max = global_norm_params
    
    print(f"\nCreating prediction visualization...")
    os.makedirs(output_dir, exist_ok=True)
    
    # Set parameters
    FONT_SIZE_ALL = 12
    OUTPUT_DPI = 600
    
    # Sample settings
    gz = 201
    t1 = 1
    t2 = 4
    t_samples = [t1, t2]
    
    # Create figure
    fig = plt.figure(figsize=(8.5, 8.5), facecolor='white')
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': FONT_SIZE_ALL
    })
    
    subplot_labels = ['(a)', '(b)', '(c)', '(d)']
    plot_counter = 0
    
    for i, t in enumerate(t_samples):
        print(f"Processing t={t}")
        
        # --- Prediction data processing ---
        pred_start_idx = (t - 1) * 999
        pred_end_idx = pred_start_idx + 999
        
        # Check index range
        if pred_end_idx > len(y_pred):
            print(f"Warning: prediction data index out of range, adjusting to: {len(y_pred) - 999} to {len(y_pred)}")
            pred_start_idx = len(y_pred) - 999
            pred_end_idx = len(y_pred)
        
        pressure_re_pred = y_pred[pred_start_idx:pred_end_idx, :1000]
        pressure_im_pred = y_pred[pred_start_idx:pred_end_idx, 1000:2000]
        
        # Denormalize
        pressure_re_pred = unmap_from_neg1_pos1(pressure_re_pred, global_real_min, global_real_max)
        pressure_im_pred = unmap_from_neg1_pos1(pressure_im_pred, global_imag_min, global_imag_max)
        
        pressure_pred = pressure_re_pred + 1j * pressure_im_pred
        
        # --- True data ---
        true_freq_idx = gz + t - 1
        if true_freq_idx >= P1.shape[0]:
            print(f"Warning: true data frequency index out of range, using last frequency")
            true_freq_idx = P1.shape[0] - 1
            
        pressure_true = P1[true_freq_idx, :, :]
        
        # --- Calculate transmission loss ---
        tl_pred = -20.0 * np.log10(np.abs(pressure_pred))
        tl_true = -20.0 * np.log10(np.abs(pressure_true))
        
        # Check data dimensions
        print(f"  tl_pred shape: {tl_pred.shape}")
        print(f"  tl_true shape: {tl_true.shape}")
        print(f"  rt length: {len(rt)}")
        print(f"  zt_used length: {len(zt_used)}")
        
        # --- Subplot 1: Prediction results ---
        ax1 = plt.subplot(2, 2, plot_counter + 1)
        
        # Use pcolormesh instead of pcolor for better stability
        im1 = ax1.pcolormesh(rt, zt_used, tl_pred, cmap='jet_r', shading='gouraud')
        
        desc_text = f'{subplot_labels[plot_counter]} Prediction (t = {t})'
        ax1.set_title(desc_text)
        
        if plot_counter % 2 == 0:
            ax1.set_ylabel('Depth (m)')
        
        ax1.set_xlabel('Range (km)')
        ax1.invert_yaxis()
        ax1.set_xlim([0, 100])
        im1.set_clim([20, 120])
        
        plot_counter += 1
        
        # --- Subplot 2: Ground truth ---
        ax2 = plt.subplot(2, 2, plot_counter + 1)
        
        im2 = ax2.pcolormesh(rt, zt_used, tl_true, cmap='jet_r', shading='gouraud')
        
        desc_text = f'{subplot_labels[plot_counter]} Ground Truth (t = {t})'
        ax2.set_title(desc_text)
        
        if plot_counter % 2 == 0:
            ax2.set_ylabel('Depth (m)')
        
        ax2.set_xlabel('Range (km)')
        ax2.invert_yaxis()
        ax2.set_xlim([0, 100])
        im2.set_clim([20, 120])
        
        plot_counter += 1
    
    # Add colorbar
    fig.subplots_adjust(right=0.85)
    cbar_ax = fig.add_axes([0.87, 0.15, 0.03, 0.7])
    cb = plt.colorbar(im2, cax=cbar_ax)
    cb.set_label('Transmission Loss (dB)')
    
    plt.tight_layout()
    plt.subplots_adjust(right=0.85)
    
    # Save figure
    output_filename = f"{output_dir}/figure_TL_comparison_python.png"
    plt.savefig(output_filename, dpi=OUTPUT_DPI, bbox_inches='tight', facecolor='white')
    print(f"Figure saved: {output_filename}")
    
    plt.show()


def main():
    """
    Main prediction function
    """
    # Configuration parameters
    mat_file_path = "data/data_flat6_400~500.mat"
    model_path = "saved_models2/interrupted_epoch_376.pth"  # Use your interrupted model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Prediction frequency settings
    target_freq_indices = [202, 205]
    
    print("MS-DeepONet Prediction and Visualization")
    print(f"Target frequency indices: {target_freq_indices}")
    print(f"Using device: {device}")
    
    # 1. Load data and model
    P1, freq_array, rt, zt_used, model, global_norm_params = load_data_and_model(
        mat_file_path, model_path, device
    )
    
    # 2. Prepare prediction data
    X_v1, X_v2, X_v3, X_v4, X_trunk = prepare_prediction_data_for_frequencies(
        P1, rt, zt_used, freq_array, target_freq_indices, global_norm_params
    )
    
    # 3. Make predictions
    y_pred = make_predictions(model, X_v1, X_v2, X_v3, X_v4, X_trunk, device)
    
    # 4. Create visualization
    create_matlab_style_visualization(
        y_pred, P1, rt, zt_used, freq_array, global_norm_params
    )
    
    print("\nPrediction and visualization completed!")


if __name__ == "__main__":
    main()