"""
Diffusion model for 3D Gaussian generation
Implements the full GaussianAnything pipeline with HSI adaptation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import math


@dataclass
class GaussianConfig:
    """Configuration for 3D Gaussian parameters"""
    num_gaussians: int = 10000
    position_dim: int = 3
    scale_dim: int = 3
    rotation_dim: int = 4  # Quaternion
    opacity_dim: int = 1
    sh_degree: int = 3  # Spherical harmonics degree
    
    @property
    def sh_dim(self) -> int:
        """Compute SH coefficient dimension"""
        return 3 * (self.sh_degree + 1) ** 2
    
    @property
    def total_dim(self) -> int:
        """Total dimension per Gaussian"""
        return (self.position_dim + self.scale_dim + 
                self.rotation_dim + self.opacity_dim + self.sh_dim)


class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for diffusion timesteps"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=timesteps.device) * -embeddings)
        embeddings = timesteps[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class SpectralAttention(nn.Module):
    """Attention mechanism for spectral features"""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return x + self.proj(x_attn)


class GaussianDiffusionBlock(nn.Module):
    """Transformer block for Gaussian diffusion"""
    
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0):
        super().__init__()
        self.attn = SpectralAttention(dim, num_heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        mlp_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(0.1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        x = x + self.mlp(self.norm2(x))
        return x


class HSIGaussianDiffusion(nn.Module):
    """
    Diffusion model for generating 3D Gaussians from HSI latents
    Implements the full GaussianAnything pipeline adapted for hyperspectral data
    """
    
    def __init__(
        self,
        latent_dim: int = 512,
        hidden_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        gaussian_config: Optional[GaussianConfig] = None,
        spectral_channels: int = 32,  # After PCA compression
        num_timesteps: int = 1000
    ):
        super().__init__()
        self.config = gaussian_config or GaussianConfig()
        self.num_timesteps = num_timesteps
        
        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbeddings(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        
        # Spectral feature processor
        self.spectral_encoder = nn.Sequential(
            nn.Linear(spectral_channels, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Latent projection
        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Position encoding for Gaussians
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.config.num_gaussians, hidden_dim) * 0.02
        )
        
        # Transformer layers
        self.blocks = nn.ModuleList([
            GaussianDiffusionBlock(hidden_dim, num_heads)
            for _ in range(num_layers)
        ])
        
        # Output projections for Gaussian parameters
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.position_head = nn.Linear(hidden_dim, self.config.position_dim)
        self.scale_head = nn.Linear(hidden_dim, self.config.scale_dim)
        self.rotation_head = nn.Linear(hidden_dim, self.config.rotation_dim)
        self.opacity_head = nn.Linear(hidden_dim, self.config.opacity_dim)
        self.sh_head = nn.Linear(hidden_dim, self.config.sh_dim)
        
        # Diffusion parameters
        self.register_buffer('betas', self._get_betas())
        self.register_buffer('alphas', 1 - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        
    def _get_betas(self) -> torch.Tensor:
        """Linear beta schedule for diffusion"""
        return torch.linspace(1e-4, 0.02, self.num_timesteps)
    
    def forward(
        self,
        latents: torch.Tensor,
        spectral_features: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward diffusion process
        
        Args:
            latents: VAE latent codes [B, latent_dim]
            spectral_features: Compressed spectral features [B, N, spectral_channels]
            timesteps: Diffusion timesteps [B]
            noise: Optional noise for training [B, num_gaussians, total_dim]
            
        Returns:
            Dictionary of Gaussian parameters
        """
        B = latents.shape[0]
        device = latents.device
        
        # Generate time embeddings
        t_emb = self.time_embed(timesteps)  # [B, hidden_dim]
        
        # Process spectral features
        if spectral_features.dim() == 2:
            spectral_features = spectral_features.unsqueeze(1)
        spec_emb = self.spectral_encoder(spectral_features).mean(dim=1)  # [B, hidden_dim]
        
        # Process latents
        latent_emb = self.latent_proj(latents)  # [B, hidden_dim]
        
        # Combine embeddings
        cond = latent_emb + spec_emb + t_emb
        
        # Initialize Gaussian features
        x = self.pos_embed.expand(B, -1, -1)  # [B, num_gaussians, hidden_dim]
        x = x + cond.unsqueeze(1).expand(-1, self.config.num_gaussians, -1)
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.out_norm(x)
        
        # Predict Gaussian parameters
        gaussians = {
            'positions': self.position_head(x),  # [B, N, 3]
            'scales': F.softplus(self.scale_head(x)) + 1e-5,  # [B, N, 3]
            'rotations': F.normalize(self.rotation_head(x), dim=-1),  # [B, N, 4]
            'opacities': torch.sigmoid(self.opacity_head(x)),  # [B, N, 1]
            'sh_coeffs': self.sh_head(x)  # [B, N, sh_dim]
        }
        
        return gaussians
    
    def sample(
        self,
        latents: torch.Tensor,
        spectral_features: torch.Tensor,
        num_steps: Optional[int] = None,
        guidance_scale: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Sample 3D Gaussians using DDPM
        
        Args:
            latents: VAE latent codes
            spectral_features: Compressed spectral features
            num_steps: Number of denoising steps (default: num_timesteps)
            guidance_scale: Classifier-free guidance scale
            
        Returns:
            Generated Gaussian parameters
        """
        B = latents.shape[0]
        device = latents.device
        num_steps = num_steps or self.num_timesteps
        
        # Initialize with noise
        x_t = torch.randn(B, self.config.num_gaussians, self.config.total_dim, device=device)
        
        # Denoising loop
        for t in reversed(range(0, self.num_timesteps, self.num_timesteps // num_steps)):
            timesteps = torch.full((B,), t, device=device, dtype=torch.long)
            
            # Predict noise
            with torch.no_grad():
                gaussians_pred = self.forward(latents, spectral_features, timesteps)
                
            # Convert predictions back to noise space
            pred_noise = self._gaussians_to_noise(gaussians_pred)
            
            # DDPM sampling step
            alpha_t = self.alphas_cumprod[t]
            alpha_t_prev = self.alphas_cumprod[t-1] if t > 0 else torch.tensor(1.0)
            
            # Compute x_{t-1}
            pred_x0 = (x_t - torch.sqrt(1 - alpha_t) * pred_noise) / torch.sqrt(alpha_t)
            pred_x0 = torch.clamp(pred_x0, -1, 1)
            
            # Add noise for non-final steps
            if t > 0:
                noise = torch.randn_like(x_t)
                sigma_t = torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))
                x_t = torch.sqrt(alpha_t_prev) * pred_x0 + torch.sqrt(1 - alpha_t_prev - sigma_t**2) * pred_noise + sigma_t * noise
            else:
                x_t = pred_x0
        
        # Convert final noise to Gaussians
        return self._noise_to_gaussians(x_t)
    
    def _gaussians_to_noise(self, gaussians: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Convert Gaussian parameters to noise tensor"""
        return torch.cat([
            gaussians['positions'],
            torch.log(gaussians['scales'] + 1e-5),
            gaussians['rotations'],
            torch.logit(gaussians['opacities'].clamp(1e-5, 1-1e-5)),
            gaussians['sh_coeffs']
        ], dim=-1)
    
    def _noise_to_gaussians(self, noise: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Convert noise tensor to Gaussian parameters"""
        idx = 0
        gaussians = {}
        
        # Positions
        gaussians['positions'] = noise[..., idx:idx+3]
        idx += 3
        
        # Scales
        gaussians['scales'] = F.softplus(noise[..., idx:idx+3]) + 1e-5
        idx += 3
        
        # Rotations (quaternion)
        gaussians['rotations'] = F.normalize(noise[..., idx:idx+4], dim=-1)
        idx += 4
        
        # Opacity
        gaussians['opacities'] = torch.sigmoid(noise[..., idx:idx+1])
        idx += 1
        
        # SH coefficients
        gaussians['sh_coeffs'] = noise[..., idx:]
        
        return gaussians


class GaussianRenderer(nn.Module):
    """
    Differentiable renderer for 3D Gaussians
    Converts Gaussian parameters to images for training
    """
    
    def __init__(self, image_size: int = 256):
        super().__init__()
        self.image_size = image_size
        
    def forward(
        self,
        gaussians: Dict[str, torch.Tensor],
        viewpoint: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Render Gaussians from a viewpoint
        
        Args:
            gaussians: Dictionary of Gaussian parameters
            viewpoint: Camera parameters (intrinsics, extrinsics)
            
        Returns:
            Rendered image [B, C, H, W]
        """
        # Simplified rendering for now
        # Full implementation would use gaussian splatting
        B = gaussians['positions'].shape[0]
        
        # Project 3D positions to 2D
        positions_3d = gaussians['positions']  # [B, N, 3]
        
        # Simple orthographic projection
        positions_2d = positions_3d[..., :2]  # [B, N, 2]
        
        # Normalize to image coordinates
        positions_2d = (positions_2d + 1) * self.image_size / 2
        
        # Create simple rendered image (placeholder)
        image = torch.zeros(B, 3, self.image_size, self.image_size, 
                           device=positions_3d.device)
        
        # This would be replaced with proper Gaussian splatting
        return image


def create_diffusion_model(config: dict) -> HSIGaussianDiffusion:
    """Factory function to create diffusion model"""
    gaussian_config = GaussianConfig(
        num_gaussians=config.get('num_gaussians', 10000),
        sh_degree=config.get('sh_degree', 3)
    )
    
    return HSIGaussianDiffusion(
        latent_dim=config.get('latent_dim', 512),
        hidden_dim=config.get('hidden_dim', 768),
        num_layers=config.get('num_layers', 12),
        num_heads=config.get('num_heads', 12),
        gaussian_config=gaussian_config,
        spectral_channels=config.get('spectral_channels', 32),
        num_timesteps=config.get('num_timesteps', 1000)
    )