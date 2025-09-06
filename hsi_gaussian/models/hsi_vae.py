"""
HSI-adapted VAE for GaussianAnything
Modified to handle hyperspectral input with 120 channels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import numpy as np
from einops import rearrange, repeat


class SpectralAttention(nn.Module):
    """
    Attention mechanism for spectral dimension
    """
    
    def __init__(self, num_channels: int, reduction: int = 8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(num_channels // reduction, num_channels, bias=False),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        
        # Channel attention using both avg and max pool
        avg_out = self.fc(self.avg_pool(x).view(b, c))
        max_out = self.fc(self.max_pool(x).view(b, c))
        
        # Combine and apply
        attention = avg_out + max_out
        attention = attention.view(b, c, 1, 1)
        
        return x * attention.expand_as(x)


class SpectralCompressor(nn.Module):
    """
    Compresses spectral dimension from 120 to manageable size
    """
    
    def __init__(
        self,
        in_channels: int = 120,
        out_channels: int = 32,
        method: str = "conv1x1",  # conv1x1, pca_learned, attention
        use_residual: bool = True
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.method = method
        self.use_residual = use_residual
        
        if method == "conv1x1":
            # Simple 1x1 convolution for channel reduction
            self.compress = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)
            
        elif method == "pca_learned":
            # Learned PCA-like transformation
            self.compress = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 2, 1),
                nn.BatchNorm2d(out_channels * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels * 2, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
            
        elif method == "attention":
            # Attention-based compression
            self.spectral_attn = SpectralAttention(in_channels)
            self.compress = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * 2, 1),
                nn.BatchNorm2d(out_channels * 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels * 2, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
            
        # Optional residual connection for important bands
        if use_residual:
            self.residual_select = nn.Conv2d(in_channels, 3, 1)  # Select RGB-like bands
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compress spectral dimension
        
        Args:
            x: Input tensor (B, 120, H, W)
            
        Returns:
            Compressed tensor (B, out_channels, H, W)
        """
        if self.method == "attention":
            x = self.spectral_attn(x)
            
        compressed = self.compress(x)
        
        if self.method == "conv1x1":
            compressed = self.bn(compressed)
            compressed = F.relu(compressed, inplace=True)
            
        if self.use_residual:
            # Add RGB-like residual
            residual = self.residual_select(x)
            # Concatenate or add based on output channels
            if self.out_channels >= compressed.shape[1] + 3:
                compressed = torch.cat([compressed, residual], dim=1)
            
        return compressed


class HSIEncoder(nn.Module):
    """
    Encoder for HSI data based on GaussianAnything's MVEncoder
    Modified to handle 120 spectral channels
    """
    
    def __init__(
        self,
        in_channels: int = 120,
        latent_dim: int = 512,
        hidden_dims: List[int] = None,
        spectral_compression: int = 32,
        image_size: int = 256,
        use_spectral_attention: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.image_size = image_size
        
        if hidden_dims is None:
            hidden_dims = [64, 128, 256, 512, 512]
            
        # Spectral compression module
        self.spectral_compressor = SpectralCompressor(
            in_channels=in_channels,
            out_channels=spectral_compression,
            method="attention" if use_spectral_attention else "conv1x1"
        )
        
        # Build encoder layers
        modules = []
        current_channels = spectral_compression
        
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, h_dim, 3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            current_channels = h_dim
            
        self.encoder = nn.Sequential(*modules)
        
        # Calculate encoder output size
        self.encoder_out_size = image_size // (2 ** len(hidden_dims))
        self.encoder_out_channels = hidden_dims[-1]
        
        # Latent projection
        self.fc_mu = nn.Linear(
            self.encoder_out_channels * self.encoder_out_size * self.encoder_out_size,
            latent_dim
        )
        self.fc_var = nn.Linear(
            self.encoder_out_channels * self.encoder_out_size * self.encoder_out_size,
            latent_dim
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode HSI input
        
        Args:
            x: Input HSI tensor (B, 120, H, W)
            
        Returns:
            Tuple of (mu, log_var) for latent distribution
        """
        # Compress spectral dimension
        x = self.spectral_compressor(x)
        
        # Encode through conv layers
        x = self.encoder(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Get latent distribution parameters
        mu = self.fc_mu(x)
        log_var = self.fc_var(x)
        
        return mu, log_var
    
    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick
        
        Args:
            mu: Mean of latent distribution
            log_var: Log variance of latent distribution
            
        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std


class HSIDecoder(nn.Module):
    """
    Decoder for HSI reconstruction
    Outputs spectral radiance instead of RGB
    """
    
    def __init__(
        self,
        latent_dim: int = 512,
        out_channels: int = 120,
        hidden_dims: List[int] = None,
        image_size: int = 256,
        use_spectral_super_resolution: bool = True
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.image_size = image_size
        
        if hidden_dims is None:
            hidden_dims = [512, 512, 256, 128, 64]
            
        # Calculate initial size after latent projection
        self.init_size = image_size // (2 ** len(hidden_dims))
        self.init_channels = hidden_dims[0]
        
        # Latent to initial feature map
        self.fc = nn.Linear(
            latent_dim,
            self.init_channels * self.init_size * self.init_size
        )
        
        # Build decoder layers
        modules = []
        current_channels = self.init_channels
        
        for i, h_dim in enumerate(hidden_dims[1:]):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(
                        current_channels, h_dim,
                        kernel_size=4, stride=2, padding=1
                    ),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            current_channels = h_dim
            
        self.decoder = nn.Sequential(*modules)
        
        # Final layer to reconstruct spectral channels
        if use_spectral_super_resolution:
            # Progressive spectral reconstruction
            self.spectral_decoder = nn.Sequential(
                nn.ConvTranspose2d(current_channels, 32, 4, 2, 1),
                nn.BatchNorm2d(32),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(32, 64, 3, 1, 1),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, out_channels, 3, 1, 1),
                nn.Sigmoid()  # Output normalized spectral values
            )
        else:
            self.spectral_decoder = nn.Sequential(
                nn.ConvTranspose2d(current_channels, out_channels, 4, 2, 1),
                nn.Sigmoid()
            )
            
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to HSI
        
        Args:
            z: Latent vector (B, latent_dim)
            
        Returns:
            Reconstructed HSI (B, 120, H, W)
        """
        # Project and reshape
        x = self.fc(z)
        x = x.view(-1, self.init_channels, self.init_size, self.init_size)
        
        # Decode through deconv layers
        x = self.decoder(x)
        
        # Reconstruct spectral channels
        x = self.spectral_decoder(x)
        
        return x


class HSIVAE(nn.Module):
    """
    Complete VAE for HSI data
    """
    
    def __init__(
        self,
        in_channels: int = 120,
        latent_dim: int = 512,
        hidden_dims: List[int] = None,
        spectral_compression: int = 32,
        image_size: int = 256,
        beta: float = 1.0  # Beta-VAE weight
    ):
        super().__init__()
        
        self.beta = beta
        
        # Create encoder and decoder
        self.encoder = HSIEncoder(
            in_channels=in_channels,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            spectral_compression=spectral_compression,
            image_size=image_size
        )
        
        self.decoder = HSIDecoder(
            latent_dim=latent_dim,
            out_channels=in_channels,
            hidden_dims=hidden_dims[::-1] if hidden_dims else None,
            image_size=image_size
        )
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass through VAE
        
        Args:
            x: Input HSI (B, 120, H, W)
            
        Returns:
            Dictionary with reconstruction and latent variables
        """
        # Encode
        mu, log_var = self.encoder(x)
        
        # Sample latent
        z = self.encoder.reparameterize(mu, log_var)
        
        # Decode
        x_recon = self.decoder(z)
        
        return {
            'reconstruction': x_recon,
            'mu': mu,
            'log_var': log_var,
            'z': z
        }
    
    def loss(
        self,
        x: torch.Tensor,
        x_recon: torch.Tensor,
        mu: torch.Tensor,
        log_var: torch.Tensor,
        spectral_weight: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Compute VAE loss with spectral fidelity term
        
        Args:
            x: Original HSI
            x_recon: Reconstructed HSI
            mu: Latent mean
            log_var: Latent log variance
            spectral_weight: Weight for spectral angle loss
            
        Returns:
            Dictionary of loss components
        """
        # Reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, x, reduction='mean')
        
        # Spectral angle loss
        spectral_loss = self.spectral_angle_loss(x, x_recon)
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
        
        # Total loss
        total_loss = recon_loss + spectral_weight * spectral_loss + self.beta * kl_loss
        
        return {
            'total': total_loss,
            'reconstruction': recon_loss,
            'spectral': spectral_loss,
            'kl': kl_loss
        }
    
    def spectral_angle_loss(self, x: torch.Tensor, x_recon: torch.Tensor) -> torch.Tensor:
        """
        Compute spectral angle mapper loss
        
        Args:
            x: Original spectra (B, C, H, W)
            x_recon: Reconstructed spectra (B, C, H, W)
            
        Returns:
            Mean spectral angle loss
        """
        # Reshape to (B*H*W, C)
        b, c, h, w = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c)
        x_recon_flat = x_recon.permute(0, 2, 3, 1).reshape(-1, c)
        
        # Normalize
        x_norm = F.normalize(x_flat, p=2, dim=1)
        x_recon_norm = F.normalize(x_recon_flat, p=2, dim=1)
        
        # Compute cosine similarity
        cos_sim = (x_norm * x_recon_norm).sum(dim=1)
        cos_sim = torch.clamp(cos_sim, -1 + 1e-7, 1 - 1e-7)
        
        # Convert to angle
        angles = torch.acos(cos_sim)
        
        return angles.mean()
    
    def generate(self, num_samples: int = 1, device: str = 'cuda') -> torch.Tensor:
        """
        Generate new HSI samples
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate on
            
        Returns:
            Generated HSI samples
        """
        # Sample from standard normal
        z = torch.randn(num_samples, self.encoder.latent_dim).to(device)
        
        # Decode
        with torch.no_grad():
            samples = self.decoder(z)
            
        return samples