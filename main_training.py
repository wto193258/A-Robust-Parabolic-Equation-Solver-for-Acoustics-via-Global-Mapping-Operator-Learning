"""
Complete Main Training Script for MS-DeepONet
Includes data caching functionality and dynamic dimension adjustment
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

# Import project components
from ms_deeponet_network import MSDeepONet, create_ms_deeponet
from data_generator import prepare_training_data_corrected


def generate_data_cache_key(mat_file_path: str, freq_range: Tuple[int, int], n_samples_per_freq: int) -> str:
    """Generate unique key for data caching"""
    # Get file modification time and size as file fingerprint
    file_stat = os.stat(mat_file_path)
    file_info = f"{mat_file_path}_{file_stat.st_mtime}_{file_stat.st_size}"
    
    # Combine processing parameters
    params_info = f"freq_{freq_range[0]}_{freq_range[1]}_samples_{n_samples_per_freq}"
    
    # Generate unique hash
    cache_key = hashlib.md5((file_info + params_info).encode()).hexdigest()[:16]
    return cache_key


def save_processed_data(cache_file: str, X_v1, X_v2, X_v3, X_v4, X_trunk, y_train, 
                       freq_range: Tuple[int, int], n_samples_per_freq: int):
    """Save processed data to cache"""
    print(f"Saving processed data to: {cache_file}")
    
    # Create directory
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    
    # Save data and metadata
    np.savez_compressed(
        cache_file,
        X_v1=X_v1,
        X_v2=X_v2, 
        X_v3=X_v3,
        X_v4=X_v4,
        X_trunk=X_trunk,
        y_train=y_train,
        freq_start=freq_range[0],
        freq_end=freq_range[1],
        n_samples_per_freq=n_samples_per_freq,
        creation_time=time.time()
    )
    
    # Calculate file size
    file_size_mb = os.path.getsize(cache_file) / (1024 * 1024)
    print(f"Data saved successfully. File size: {file_size_mb:.1f} MB")


def load_processed_data(cache_file: str) -> Tuple[np.ndarray, ...]:
    """Load processed data from cache"""
    print(f"Loading processed data from: {cache_file}")
    
    with np.load(cache_file) as data:
        X_v1 = data['X_v1']
        X_v2 = data['X_v2']
        X_v3 = data['X_v3'] 
        X_v4 = data['X_v4']
        X_trunk = data['X_trunk']
        y_train = data['y_train']
        
        # Display cache information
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
    """Get cached data or reprocess data"""
    
    # Generate cache file path
    cache_key = generate_data_cache_key(mat_file_path, freq_range, n_samples_per_freq)
    cache_file = os.path.join(cache_dir, f"processed_data_{cache_key}.npz")
    
    # Check if cache exists and not forcing reprocess
    if os.path.exists(cache_file) and not force_reprocess:
        try:
            print("Found cached processed data!")
            return load_processed_data(cache_file)
        except Exception as e:
            print(f"Failed to load cached data: {e}")
            print("Will reprocess data...")
    
    # Reprocess data
    print("Processing data from scratch...")
    start_time = time.time()
    
    X_v1, X_v2, X_v3, X_v4, X_trunk, y_train = prepare_training_data_corrected(
        mat_file_path=mat_file_path,
        freq_range=freq_range,
        n_samples_per_freq=n_samples_per_freq,
        apply_fourier_expansion=True
    )
    
    processing_time = time.time() - start_time
    print(f"Data processing completed in {processing_time:.1f} seconds")
    
    # Save processed data
    try:
        save_processed_data(cache_file, X_v1, X_v2, X_v3, X_v4, X_trunk, y_train,
                           freq_range, n_samples_per_freq)
    except Exception as e:
        print(f"Failed to save processed data: {e}")
        print("Continuing with training...")
    
    return X_v1, X_v2, X_v3, X_v4, X_trunk, y_train


class MSDeepONetDataset(Dataset):
    """Custom Dataset for MS-DeepONet training"""
    
    def __init__(self, v1, v2, v3, v4, trunk, labels):
        self.v1 = torch.FloatTensor(v1)
        self.v2 = torch.FloatTensor(v2) 
        self.v3 = torch.FloatTensor(v3)
        self.v4 = torch.FloatTensor(v4)
        self.trunk = torch.FloatTensor(trunk)
        self.labels = torch.FloatTensor(labels)
    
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
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=lr, 
            weight_decay=weight_decay
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.train_rmses = []
        
        # Interrupt handling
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
            # Move data to device
            v1 = batch['v1'].to(self.device)
            v2 = batch['v2'].to(self.device)
            v3 = batch['v3'].to(self.device)
            v4 = batch['v4'].to(self.device)
            trunk = batch['trunk'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(v1, v2, v3, v4, trunk)
            
            # Calculate loss
            loss = self.criterion(predictions, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.gradient_threshold > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_threshold)
            
            # Update weights
            self.optimizer.step()
            
            # Calculate RMSE
            with torch.no_grad():
                rmse = torch.sqrt(loss).item()
            
            total_loss += loss.item()
            total_rmse += rmse
        
        avg_loss = total_loss / num_batches
        avg_rmse = total_rmse / num_batches
        
        return avg_loss, avg_rmse
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        total_rmse = 0.0
        num_batches = len(dataloader)
        
        with torch.no_grad():
            for batch in dataloader:
                # Move data to device
                v1 = batch['v1'].to(self.device)
                v2 = batch['v2'].to(self.device)
                v3 = batch['v3'].to(self.device)
                v4 = batch['v4'].to(self.device)
                trunk = batch['trunk'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                predictions = self.model(v1, v2, v3, v4, trunk)
                
                # Calculate loss
                loss = self.criterion(predictions, labels)
                rmse = torch.sqrt(loss).item()
                
                total_loss += loss.item()
                total_rmse += rmse
        
        avg_loss = total_loss / num_batches
        avg_rmse = total_rmse / num_batches
        
        return avg_loss, avg_rmse
    
    def train(self, 
              train_dataloader: DataLoader,
              num_epochs: int = 5000,
              checkpoint_dir: str = 'saved_models2',
              checkpoint_freq: int = 100,
              val_dataloader: Optional[DataLoader] = None,
              early_stopping_patience: int = 1000) -> Dict:
        """Train the model with interrupt handling"""
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Setup interrupt handling
        self.setup_interrupt_handler(checkpoint_dir)
        
        best_loss = float('inf')
        patience_counter = 0
        
        print(f"Starting training with interrupt protection...")
        print(f"Press Ctrl+C to interrupt and save current progress")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            try:
                # Train one epoch
                train_loss, train_rmse = self.train_epoch(train_dataloader)
                
                self.train_losses.append(train_loss)
                self.train_rmses.append(train_rmse)
                
                # Validation if provided
                val_loss, val_rmse = None, None
                if val_dataloader:
                    val_loss, val_rmse = self.validate(val_dataloader)
                
                # Print progress
                if epoch % 1 == 0 or epoch < 10:
                    print(f"Epoch {epoch:6d}: Train Loss={train_loss:.8f}, Train RMSE={train_rmse:.8f}")
                    if val_dataloader:
                        print(f"             Val Loss={val_loss:.8f}, Val RMSE={val_rmse:.8f}")
                
                # Save checkpoint
                if (epoch + 1) % checkpoint_freq == 0:
                    checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
                    self.save_checkpoint(checkpoint_path, epoch)
                
                # Early stopping
                current_loss = val_loss if val_loss is not None else train_loss
                if current_loss < best_loss:
                    best_loss = current_loss
                    patience_counter = 0
                    # Save best model
                    best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
                    self.save_checkpoint(best_model_path, epoch)
                else:
                    patience_counter += 1
                
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
                    
            except KeyboardInterrupt:
                # This shouldn't be reached due to signal handler, but keep as backup
                print(f"\nTraining interrupted at epoch {epoch}. Saving...")
                interrupt_path = os.path.join(checkpoint_dir, f'interrupted_epoch_{epoch}.pth')
                self.save_checkpoint(interrupt_path, epoch)
                print(f"Model saved to: {interrupt_path}")
                break
        
        # Save final model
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
    """Main training function with caching and dynamic dimension adjustment"""
    parser = argparse.ArgumentParser(description='Train MS-DeepONet with Data Caching')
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
    
    # Set device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    print("="*60)
    print("MS-DeepONet Training with Data Caching & Dynamic Dimensions")
    print("="*60)
    
    # Use caching system for training data preparation
    print("Preparing training data with caching system...")
    X_v1, X_v2, X_v3, X_v4, X_trunk, y_train = get_cached_data_or_process(
        mat_file_path=args.mat_file,
        freq_range=(args.freq_start, args.freq_end),
        n_samples_per_freq=999,
        cache_dir=args.cache_dir,
        force_reprocess=args.force_reprocess
    )
    
    # Verify data shapes
    print(f"Data shape verification:")
    print(f"  Branch inputs: v1{X_v1.shape}, v2{X_v2.shape}, v3{X_v3.shape}, v4{X_v4.shape}")
    print(f"  Trunk input (Fourier-expanded): {X_trunk.shape}")  
    print(f"  Labels: {y_train.shape}")
    
    assert X_trunk.shape[1] == 26, f"Expected 26-dim trunk features, got {X_trunk.shape[1]}"
    
    # Dynamic network output dimension adjustment
    label_dim = y_train.shape[1]
    print(f"Network output dimension adjusted to: {label_dim}")
    
    # Create dataset and dataloader
    dataset = MSDeepONetDataset(X_v1, X_v2, X_v3, X_v4, X_trunk, y_train)
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4,
        pin_memory=(device == 'cuda')
    )
    
    print(f"Dataset size: {len(dataset)} samples")
    print(f"Number of batches: {len(dataloader)}")
    
    # Create model with dynamic output dimension
    print("Creating MS-DeepONet with dynamic output dimension...")
    model = MSDeepONet(
        input_dims=[999, 999, 999, 999],
        trunk_input_dim=26,
        hidden_dim=800,
        output_dim=label_dim,  # Dynamic output dimension adjustment
        dropout_rate=0.0
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Verify model output matches data
    with torch.no_grad():
        test_v1 = torch.randn(2, 999)
        test_v2 = torch.randn(2, 999)
        test_v3 = torch.randn(2, 999)
        test_v4 = torch.randn(2, 999)
        test_trunk = torch.randn(2, 26)
        
        model.eval()
        test_output = model(test_v1, test_v2, test_v3, test_v4, test_trunk)
        print(f"Model test successful. Output shape: {test_output.shape}")
        print(f"Expected label shape: {y_train.shape[1:]}")
        
        if test_output.shape[1] != label_dim:
            raise ValueError(f"Model output dimension {test_output.shape[1]} doesn't match label dimension {label_dim}")
    
    # Create trainer
    trainer = MSDeepONetTrainer(
        model=model,
        device=device,
        lr=args.lr,
        weight_decay=1e-10,
        gradient_threshold=1.0
    )
    
    # Train model
    print("Starting training with interrupt protection...")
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
    
    # Make predictions for validation
    print("Making predictions for validation...")
    trainer.model.eval()
    with torch.no_grad():
        # Take first 1000 samples for validation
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
        
        # Plot comparison
        plt.figure(figsize=(10, 6))
        plt.plot(true_values[:, 0], label='True (First Output)', linewidth=2, alpha=0.7)
        plt.plot(predictions[:, 0], label='Predicted (First Output)', linewidth=2, alpha=0.7)
        plt.title('MS-DeepONet: Prediction vs Ground Truth')
        plt.xlabel('Sample Index')
        plt.ylabel('Normalized Amplitude')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.checkpoint_dir, 'prediction_comparison.png'), dpi=300)
        plt.show()
        
        # Calculate final RMSE
        final_rmse = np.sqrt(np.mean((predictions - true_values) ** 2))
        print(f"Final validation RMSE: {final_rmse:.6f}")
    
    print("="*60)
    print("Training completed successfully!")
    print("Features:")
    print("✅ Data caching system (speeds up subsequent runs)")
    print("✅ Dynamic output dimension adjustment")  
    print("✅ Interrupt protection (Ctrl+C saves current progress)")
    print("✅ Automatic checkpointing every 100 epochs")
    print("✅ Early stopping with patience")
    print("="*60)


if __name__ == "__main__":
    main()