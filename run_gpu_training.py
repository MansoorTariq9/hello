#!/usr/bin/env python
"""
GPU-optimized training script for HSI 3D reconstruction
Designed for remote GPU servers with automatic optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from pathlib import Path
import argparse
import yaml
import logging
from tqdm import tqdm
import time
import os

# Set up environment for GPU
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'  # Async CUDA operations
os.environ['TORCH_CUDA_ARCH_LIST'] = '7.0;7.5;8.0;8.6'  # Common GPU architectures

class GPUOptimizedTrainer:
    """
    GPU-optimized trainer for HSI VAE and diffusion models
    """
    
    def __init__(self, config_path: str):
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Set up device
        self.setup_device()
        
        # Set up logging
        self.setup_logging()
        
        # Initialize models
        self.setup_models()
        
        # Initialize optimizers
        self.setup_optimizers()
        
        # Initialize data loaders
        self.setup_data()
        
        # Mixed precision training
        self.scaler = GradScaler() if self.config['gpu']['fp16'] else None
        
        # Training state
        self.epoch = 0
        self.best_loss = float('inf')
        
    def setup_device(self):
        """Configure GPU device with optimizations"""
        if not torch.cuda.is_available():
            self.logger.warning("CUDA not available! Falling back to CPU")
            self.device = torch.device('cpu')
            return
            
        # Select GPU
        self.device = torch.device('cuda')
        
        # Enable cuDNN optimizations
        if self.config['gpu']['cudnn_benchmark']:
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
            
        # Set memory options
        torch.cuda.set_per_process_memory_fraction(0.95)  # Use 95% of GPU memory
        
        # Log GPU info
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"\n{'='*60}")
        print(f"GPU CONFIGURATION")
        print(f"{'='*60}")
        print(f"Device: {gpu_name}")
        print(f"Memory: {gpu_memory:.1f} GB")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"PyTorch Version: {torch.__version__}")
        print(f"Mixed Precision: {'Enabled' if self.config['gpu']['fp16'] else 'Disabled'}")
        print(f"{'='*60}\n")
        
    def setup_logging(self):
        """Set up logging"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # Create directories
        Path(self.config['paths']['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
        Path(self.config['paths']['output_dir']).mkdir(parents=True, exist_ok=True)
        
        if self.config['logging']['tensorboard']:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.config['paths']['tensorboard_dir'])
            
    def setup_models(self):
        """Initialize models with GPU optimization"""
        self.logger.info("Initializing models...")
        
        # Import models
        from hsi_gaussian.models.memory_efficient_vae import create_memory_efficient_vae
        from hsi_gaussian.models.diffusion_3d import create_diffusion_model
        
        # Create VAE
        self.vae = create_memory_efficient_vae(self.config['model']).to(self.device)
        
        # Create diffusion model if enabled
        if self.config['diffusion']['enabled']:
            self.diffusion = create_diffusion_model(self.config['diffusion']).to(self.device)
        else:
            self.diffusion = None
            
        # Data parallel for multi-GPU
        if self.config['gpu']['multi_gpu'] and torch.cuda.device_count() > 1:
            self.logger.info(f"Using {torch.cuda.device_count()} GPUs")
            self.vae = nn.DataParallel(self.vae)
            if self.diffusion:
                self.diffusion = nn.DataParallel(self.diffusion)
                
    def setup_optimizers(self):
        """Set up optimizers with GPU-specific settings"""
        # VAE optimizer
        self.vae_optimizer = torch.optim.AdamW(
            self.vae.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Diffusion optimizer
        if self.diffusion:
            self.diffusion_optimizer = torch.optim.AdamW(
                self.diffusion.parameters(),
                lr=self.config['training']['learning_rate'],
                weight_decay=self.config['training']['weight_decay']
            )
            
        # Learning rate schedulers
        if self.config['training']['scheduler']['type'] == 'cosine':
            self.vae_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.vae_optimizer,
                T_max=self.config['training']['num_epochs'],
                eta_min=self.config['training']['scheduler']['min_lr']
            )
            
    def setup_data(self):
        """Set up data loaders with GPU optimization"""
        from hsi_gaussian.data.hsi_dataset import MultiViewHSIDataset
        from torch.utils.data import DataLoader
        
        # Create dataset
        self.train_dataset = MultiViewHSIDataset(
            root_dir=self.config['paths']['data_root'],
            config=self.config['data']
        )
        
        # Create data loader with GPU optimization
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=4,  # Parallel data loading
            pin_memory=True,  # Pin memory for faster GPU transfer
            persistent_workers=True,  # Keep workers alive
            prefetch_factor=2  # Prefetch batches
        )
        
        self.logger.info(f"Dataset size: {len(self.train_dataset)} samples")
        
    def train_epoch(self):
        """Train one epoch with GPU optimization"""
        self.vae.train()
        if self.diffusion:
            self.diffusion.train()
            
        epoch_losses = []
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.epoch+1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move data to GPU (non-blocking for speed)
            data = batch['data'].to(self.device, non_blocking=True)
            
            # Mixed precision training
            if self.scaler:
                with autocast():
                    # VAE forward pass
                    outputs = self.vae(data)
                    loss = self.compute_loss(outputs, data)
                    
                # Backward pass with gradient scaling
                self.vae_optimizer.zero_grad(set_to_none=True)  # More efficient
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config['training']['gradient_clip']:
                    self.scaler.unscale_(self.vae_optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.vae.parameters(),
                        self.config['training']['gradient_clip']
                    )
                    
                self.scaler.step(self.vae_optimizer)
                self.scaler.update()
            else:
                # Standard training
                outputs = self.vae(data)
                loss = self.compute_loss(outputs, data)
                
                self.vae_optimizer.zero_grad()
                loss.backward()
                
                if self.config['training']['gradient_clip']:
                    torch.nn.utils.clip_grad_norm_(
                        self.vae.parameters(),
                        self.config['training']['gradient_clip']
                    )
                    
                self.vae_optimizer.step()
                
            # Update metrics
            epoch_losses.append(loss.item())
            progress_bar.set_postfix({'loss': loss.item()})
            
            # Clear cache periodically
            if batch_idx % self.config['gpu']['memory']['empty_cache_every'] == 0:
                torch.cuda.empty_cache()
                
            # Log to tensorboard
            if self.writer and batch_idx % self.config['logging']['log_every'] == 0:
                global_step = self.epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Loss/train', loss.item(), global_step)
                
        return np.mean(epoch_losses)
        
    def compute_loss(self, outputs, targets):
        """Compute combined loss"""
        # Reconstruction loss
        recon_loss = F.mse_loss(outputs['reconstruction'], targets)
        
        # KL loss
        kl_loss = -0.5 * torch.mean(
            1 + outputs['logvar'] - outputs['mean'].pow(2) - outputs['logvar'].exp()
        )
        
        # Combined loss
        total_loss = (self.config['training']['loss_weights']['reconstruction'] * recon_loss +
                     self.config['training']['loss_weights']['kl'] * kl_loss)
        
        return total_loss
        
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.vae.state_dict(),
            'optimizer_state_dict': self.vae_optimizer.state_dict(),
            'loss': self.best_loss,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = Path(self.config['paths']['checkpoint_dir']) / f'checkpoint_epoch_{self.epoch}.pt'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = Path(self.config['paths']['checkpoint_dir']) / 'best_model.pt'
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model with loss: {self.best_loss:.4f}")
            
    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")
        
        for epoch in range(self.config['training']['num_epochs']):
            self.epoch = epoch
            start_time = time.time()
            
            # Train one epoch
            avg_loss = self.train_epoch()
            
            # Update learning rate
            if hasattr(self, 'vae_scheduler'):
                self.vae_scheduler.step()
                
            # Save checkpoint
            if (epoch + 1) % self.config['training']['checkpoint']['save_every'] == 0:
                self.save_checkpoint(is_best=avg_loss < self.best_loss)
                
            if avg_loss < self.best_loss:
                self.best_loss = avg_loss
                
            # Log epoch stats
            epoch_time = time.time() - start_time
            self.logger.info(
                f"Epoch {epoch+1}/{self.config['training']['num_epochs']} - "
                f"Loss: {avg_loss:.4f} - Time: {epoch_time:.1f}s"
            )
            
            # GPU memory stats
            if self.device.type == 'cuda':
                memory_used = torch.cuda.max_memory_allocated() / 1024**3
                self.logger.info(f"GPU Memory: {memory_used:.1f}GB")
                
        self.logger.info("Training completed!")
        
        # Save final model
        self.save_checkpoint(is_best=True)
        
        # Close tensorboard
        if hasattr(self, 'writer'):
            self.writer.close()


def main():
    parser = argparse.ArgumentParser(description="GPU-optimized HSI training")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/gpu_config.yaml',
        help='Path to GPU configuration file'
    )
    
    args = parser.parse_args()
    
    # Check GPU availability
    if torch.cuda.is_available():
        print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠ WARNING: No GPU detected, training will be slow!")
        response = input("Continue with CPU? (y/n): ")
        if response.lower() != 'y':
            return
            
    # Run training
    trainer = GPUOptimizedTrainer(args.config)
    trainer.train()
    

if __name__ == "__main__":
    main()