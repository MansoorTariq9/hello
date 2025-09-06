"""
Main training script for HSI-Gaussian 3D Reconstruction
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
import logging

# Add project to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hsi_gaussian.data.hsi_dataset import HSIMultiViewDataset, HSIDataModule
from hsi_gaussian.models.hsi_vae import HSIVAE
from hsi_gaussian.utils.pose_estimation import HSIPoseEstimator, PoseEstimationConfig
from hsi_gaussian.utils.spectral_ops import SpectralProcessor


class HSIGaussianTrainer:
    """
    Main trainer class for HSI-Gaussian model
    """
    
    def __init__(self, config_path: str):
        """
        Initialize trainer
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Setup device - check if CUDA is actually available
        if self.config['optimization']['device'] == 'cuda' and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available, using CPU")
            self.device = torch.device('cpu')
        else:
            self.device = torch.device(self.config['optimization']['device'] if torch.cuda.is_available() else 'cpu')
        
        # Setup logging
        self.setup_logging()
        
        # Initialize components
        self.setup_data()
        self.setup_model()
        self.setup_optimization()
        self.setup_pose_estimation()
        
        # Setup checkpointing
        self.checkpoint_dir = Path(self.config['logging']['log_dir']) / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup tensorboard
        if self.config['logging']['tensorboard']:
            self.writer = SummaryWriter(
                log_dir=Path(self.config['logging']['log_dir']) / "tensorboard"
            )
        else:
            self.writer = None
            
        self.global_step = 0
        self.current_epoch = 0
        
    def setup_logging(self):
        """Setup logging configuration"""
        log_dir = Path(self.config['logging']['log_dir'])
        log_dir.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_dir / "training.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Starting HSI-Gaussian training with config: {self.config}")
        
    def setup_data(self):
        """Setup data loaders"""
        self.logger.info("Setting up data loaders...")
        
        # Create data module
        self.data_module = HSIDataModule(
            data_root=self.config['data']['root_dir'],
            batch_size=self.config['training']['batch_size'],
            num_workers=self.config['optimization']['num_workers'],
            train_split=0.7,
            val_split=0.15,
            num_bands=self.config['data']['num_bands'],
            band_selection=self.config['data']['band_selection']['method'],
            num_selected_bands=self.config['data']['band_selection']['num_selected'],
            spectral_norm=self.config['data']['preprocessing']['normalization'],
            augment=self.config['data']['augmentation']['enabled']
        )
        
        # Get data loaders
        try:
            self.train_loader = self.data_module.train_dataloader()
            self.val_loader = self.data_module.val_dataloader()
            self.test_loader = self.data_module.test_dataloader()
            
            self.logger.info(f"Data loaded: {len(self.train_loader)} train, "
                            f"{len(self.val_loader)} val, {len(self.test_loader)} test batches")
        except ValueError as e:
            if "num_samples should be a positive integer" in str(e):
                self.logger.error("Dataset is empty! Please check your data directory structure.")
                self.logger.error("Expected structure: data_root/scene/view/*.hdr or data_root/view/*.hdr")
                self.logger.error(f"Current data_root: {self.config['data']['root_dir']}")
                raise ValueError("No data found in the specified directory") from e
            else:
                raise
        
    def setup_model(self):
        """Setup model architecture"""
        self.logger.info("Setting up model architecture...")
        
        # Initialize VAE - use actual number of channels after band selection
        if self.config['data']['band_selection']['method'] == 'all':
            in_channels = self.config['data']['num_bands']
        else:
            in_channels = self.config['data']['band_selection']['num_selected']
            
        self.vae = HSIVAE(
            in_channels=in_channels,
            latent_dim=self.config['model']['vae']['latent_dim'],
            hidden_dims=self.config['model']['vae']['hidden_dims'],
            spectral_compression=self.config['model']['vae']['spectral_compression'],
            image_size=256,  # Use standard size for VAE
            beta=self.config['model']['vae']['beta']
        ).to(self.device)
        
        # TODO: Initialize diffusion model and Gaussian renderer
        # These would be imported from GaussianAnything and adapted
        
        self.logger.info(f"Model initialized with {sum(p.numel() for p in self.vae.parameters())} parameters")
        
    def setup_optimization(self):
        """Setup optimizer and scheduler"""
        self.logger.info("Setting up optimization...")
        
        # Create optimizer
        self.optimizer = optim.AdamW(
            self.vae.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay']
        )
        
        # Create scheduler
        if self.config['training']['scheduler']['type'] == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['training']['num_epochs'],
                eta_min=self.config['training']['scheduler']['min_lr']
            )
        else:
            self.scheduler = None
            
        # Setup mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if self.config['optimization']['mixed_precision'] else None
        
    def setup_pose_estimation(self):
        """Setup pose estimation module"""
        self.logger.info("Setting up pose estimation...")
        
        pose_config = PoseEstimationConfig(
            feature_type=self.config['pose_estimation']['feature_extractor'],
            matcher_type=self.config['pose_estimation']['matcher'],
            max_features=self.config['pose_estimation']['max_features'],
            match_threshold=self.config['pose_estimation']['match_threshold'],
            ransac_threshold=self.config['pose_estimation']['ransac_threshold'],
            min_matches=self.config['pose_estimation']['min_matches'],
            use_hloc=(self.config['pose_estimation']['method'] == 'hloc')
        )
        
        self.pose_estimator = HSIPoseEstimator(pose_config)
        
    def train_epoch(self):
        """Train for one epoch"""
        self.vae.train()
        epoch_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        for batch_idx, batch in enumerate(pbar):
            # Move to device and crop to standard size
            hsi = batch['hsi'].to(self.device)
            # Crop to 256x256 if needed
            if hsi.shape[-2:] != (256, 256):
                hsi = hsi[:, :, :256, :256]
            
            # Forward pass with mixed precision
            if self.scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.vae(hsi)
                    losses = self.vae.loss(
                        hsi, 
                        outputs['reconstruction'],
                        outputs['mu'],
                        outputs['log_var'],
                        spectral_weight=self.config['training']['loss_weights']['spectral']
                    )
            else:
                outputs = self.vae(hsi)
                losses = self.vae.loss(
                    hsi,
                    outputs['reconstruction'],
                    outputs['mu'],
                    outputs['log_var'],
                    spectral_weight=self.config['training']['loss_weights']['spectral']
                )
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(losses['total']).backward()
                
                # Gradient clipping
                if self.config['training']['gradient_clip'] > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.vae.parameters(),
                        self.config['training']['gradient_clip']
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses['total'].backward()
                
                # Gradient clipping
                if self.config['training']['gradient_clip'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.vae.parameters(),
                        self.config['training']['gradient_clip']
                    )
                
                self.optimizer.step()
            
            # Update metrics
            epoch_losses.append(losses['total'].item())
            pbar.set_postfix({
                'loss': losses['total'].item(),
                'recon': losses['reconstruction'].item(),
                'spectral': losses['spectral'].item(),
                'kl': losses['kl'].item()
            })
            
            # Log to tensorboard
            if self.writer and self.global_step % 10 == 0:
                self.writer.add_scalar('train/total_loss', losses['total'].item(), self.global_step)
                self.writer.add_scalar('train/recon_loss', losses['reconstruction'].item(), self.global_step)
                self.writer.add_scalar('train/spectral_loss', losses['spectral'].item(), self.global_step)
                self.writer.add_scalar('train/kl_loss', losses['kl'].item(), self.global_step)
                
            self.global_step += 1
            
        return np.mean(epoch_losses)
    
    def validate(self):
        """Validate model"""
        self.vae.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                hsi = batch['hsi'].to(self.device)
                # Crop to 256x256 if needed (same as training)
                if hsi.shape[-2:] != (256, 256):
                    hsi = hsi[:, :, :256, :256]
                
                outputs = self.vae(hsi)
                losses = self.vae.loss(
                    hsi,
                    outputs['reconstruction'],
                    outputs['mu'],
                    outputs['log_var'],
                    spectral_weight=self.config['training']['loss_weights']['spectral']
                )
                
                val_losses.append(losses['total'].item())
                
        mean_val_loss = np.mean(val_losses)
        
        if self.writer:
            self.writer.add_scalar('val/loss', mean_val_loss, self.current_epoch)
            
        return mean_val_loss
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'vae_state_dict': self.vae.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model at epoch {self.current_epoch}")
            
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.vae.load_state_dict(checkpoint['vae_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
        
    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.current_epoch, self.config['training']['num_epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            self.logger.info(f"Epoch {epoch}: Train loss = {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            self.logger.info(f"Epoch {epoch}: Val loss = {val_loss:.4f}")
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
                
            # Save checkpoint
            if (epoch + 1) % self.config['training']['checkpoint']['save_freq'] == 0:
                self.save_checkpoint(is_best=(val_loss < best_val_loss))
                
            # Update best loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                
        self.logger.info("Training completed!")
        
        # Close tensorboard
        if self.writer:
            self.writer.close()


def main():
    parser = argparse.ArgumentParser(description="Train HSI-Gaussian model")
    parser.add_argument(
        '--config',
        type=str,
        default='hsi_gaussian/configs/base_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = HSIGaussianTrainer(args.config)
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
        
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()