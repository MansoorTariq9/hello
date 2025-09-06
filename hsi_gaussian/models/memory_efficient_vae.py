"""
Memory-efficient VAE for high resolution HSI processing
Supports full 332×324 resolution with gradient checkpointing and mixed precision
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Tuple, Optional, Dict
import math


class EfficientConvBlock(nn.Module):
    """Memory-efficient convolutional block with checkpointing"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_checkpoint: bool = True
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        padding = kernel_size // 2
        
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.GroupNorm(min(32, out_channels), out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding, bias=False),
            nn.GroupNorm(min(32, out_channels), out_channels),
            nn.SiLU(inplace=True)
        )
        
        # Skip connection
        self.skip = nn.Identity() if stride == 1 and in_channels == out_channels else \
                    nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return checkpoint(self._forward_impl, x)
        return self._forward_impl(x)
    
    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.skip(x)


class AdaptivePooling(nn.Module):
    """Adaptive pooling to handle variable input sizes"""
    
    def __init__(self, output_size: Tuple[int, int]):
        super().__init__()
        self.output_size = output_size
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x, self.output_size)


class MemoryEfficientEncoder(nn.Module):
    """
    Memory-efficient encoder for high resolution HSI data
    Uses gradient checkpointing and progressive downsampling
    """
    
    def __init__(
        self,
        in_channels: int = 32,  # After PCA
        latent_dim: int = 512,
        base_channels: int = 64,
        num_blocks: int = 4,
        use_checkpoint: bool = True,
        max_channels: int = 512
    ):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Initial projection with spatial reduction
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, 2, 3, bias=False),
            nn.GroupNorm(min(32, base_channels), base_channels),
            nn.SiLU(inplace=True)
        )
        
        # Progressive downsampling blocks
        blocks = []
        in_ch = base_channels
        for i in range(num_blocks):
            out_ch = min(base_channels * (2 ** i), max_channels)
            stride = 2 if i < num_blocks - 1 else 1
            
            blocks.append(EfficientConvBlock(
                in_ch, out_ch, kernel_size=3, stride=stride,
                use_checkpoint=use_checkpoint
            ))
            in_ch = out_ch
        
        self.blocks = nn.ModuleList(blocks)
        
        # Adaptive pooling for flexible input sizes
        self.adaptive_pool = AdaptivePooling((8, 8))
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * 8 * 8, latent_dim * 2),
            nn.SiLU(inplace=True),
            nn.Linear(latent_dim * 2, latent_dim * 2)  # mean and logvar
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Progressive encoding with memory efficiency
        x = self.input_proj(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.adaptive_pool(x)
        x = self.output_proj(x)
        
        # Split into mean and log variance
        mean, logvar = x.chunk(2, dim=-1)
        return mean, logvar


class MemoryEfficientDecoder(nn.Module):
    """
    Memory-efficient decoder for high resolution reconstruction
    Uses progressive upsampling and checkpoint
    """
    
    def __init__(
        self,
        latent_dim: int = 512,
        out_channels: int = 32,  # After PCA
        base_channels: int = 512,
        num_blocks: int = 4,
        use_checkpoint: bool = True,
        target_size: Optional[Tuple[int, int]] = None
    ):
        super().__init__()
        self.target_size = target_size or (256, 256)
        
        # Initial projection from latent
        self.input_proj = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 8 * 8),
            nn.SiLU(inplace=True)
        )
        
        # Progressive upsampling blocks
        blocks = []
        in_ch = base_channels
        for i in range(num_blocks):
            out_ch = base_channels // (2 ** min(i, 3))
            out_ch = max(out_ch, 64)
            
            blocks.append(nn.ModuleList([
                EfficientConvBlock(
                    in_ch, out_ch, kernel_size=3,
                    use_checkpoint=use_checkpoint
                ),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
                if i < num_blocks - 1 else nn.Identity()
            ]))
            in_ch = out_ch
        
        self.blocks = nn.ModuleList(blocks)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Conv2d(in_ch, out_channels * 2, 3, 1, 1, bias=False),
            nn.GroupNorm(min(32, out_channels * 2), out_channels * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels * 2, out_channels, 3, 1, 1)
        )
        
        # Adaptive resize for target size
        self.adaptive_resize = nn.Upsample(size=self.target_size, mode='bilinear', align_corners=False)
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        
        # Project and reshape
        x = self.input_proj(z)
        x = x.view(B, -1, 8, 8)
        
        # Progressive decoding
        for block, upsample in self.blocks:
            x = block(x)
            x = upsample(x)
        
        x = self.output_proj(x)
        
        # Resize to target size if needed
        if x.shape[-2:] != self.target_size:
            x = self.adaptive_resize(x)
        
        return x


class MemoryEfficientHSIVAE(nn.Module):
    """
    Memory-efficient VAE for high resolution HSI processing
    Supports full 332×324 resolution with optimization techniques
    """
    
    def __init__(
        self,
        in_channels: int = 32,  # After PCA compression
        latent_dim: int = 512,
        base_channels: int = 64,
        num_blocks: int = 4,
        use_checkpoint: bool = True,
        use_mixed_precision: bool = True,
        target_size: Optional[Tuple[int, int]] = None
    ):
        super().__init__()
        self.use_mixed_precision = use_mixed_precision
        self.target_size = target_size or (332, 324)
        
        self.encoder = MemoryEfficientEncoder(
            in_channels=in_channels,
            latent_dim=latent_dim,
            base_channels=base_channels,
            num_blocks=num_blocks,
            use_checkpoint=use_checkpoint
        )
        
        self.decoder = MemoryEfficientDecoder(
            latent_dim=latent_dim,
            out_channels=in_channels,
            base_channels=base_channels * 4,
            num_blocks=num_blocks,
            use_checkpoint=use_checkpoint,
            target_size=target_size
        )
        
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode input to latent distribution"""
        if self.use_mixed_precision:
            with torch.cuda.amp.autocast():
                return self.encoder(x)
        return self.encoder(x)
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to reconstruction"""
        if self.use_mixed_precision:
            with torch.cuda.amp.autocast():
                return self.decoder(z)
        return self.decoder(z)
    
    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with memory optimization
        
        Args:
            x: Input tensor [B, C, H, W]
            return_dict: Return dictionary of outputs
            
        Returns:
            Dictionary with reconstruction, mean, logvar, and latent
        """
        # Handle different input sizes
        original_size = x.shape[-2:]
        
        # Encode
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        
        # Decode
        recon = self.decode(z)
        
        # Resize to match input if needed
        if recon.shape[-2:] != original_size:
            recon = F.interpolate(recon, size=original_size, mode='bilinear', align_corners=False)
        
        if return_dict:
            return {
                'reconstruction': recon,
                'mean': mean,
                'logvar': logvar,
                'latent': z
            }
        return recon
    
    def compute_loss(
        self,
        x: torch.Tensor,
        beta: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Compute VAE loss with memory optimization
        
        Args:
            x: Input tensor
            beta: KL weight
            
        Returns:
            Dictionary of losses
        """
        # Forward pass
        outputs = self.forward(x)
        
        # Reconstruction loss
        recon_loss = F.mse_loss(outputs['reconstruction'], x, reduction='mean')
        
        # KL divergence
        kl_loss = -0.5 * torch.mean(
            1 + outputs['logvar'] - outputs['mean'].pow(2) - outputs['logvar'].exp()
        )
        
        # Total loss
        total_loss = recon_loss + beta * kl_loss
        
        return {
            'total': total_loss,
            'reconstruction': recon_loss,
            'kl': kl_loss
        }
    
    @torch.no_grad()
    def generate(
        self,
        num_samples: int = 1,
        device: str = 'cuda'
    ) -> torch.Tensor:
        """Generate samples from prior"""
        z = torch.randn(num_samples, self.encoder.latent_dim, device=device)
        return self.decode(z)


def create_memory_efficient_vae(
    config: dict,
    input_size: Tuple[int, int] = (332, 324)
) -> MemoryEfficientHSIVAE:
    """
    Factory function to create memory-efficient VAE
    
    Args:
        config: Configuration dictionary
        input_size: Target input size (H, W)
        
    Returns:
        Memory-efficient VAE model
    """
    return MemoryEfficientHSIVAE(
        in_channels=config.get('spectral_channels', 32),
        latent_dim=config.get('latent_dim', 512),
        base_channels=config.get('base_channels', 64),
        num_blocks=config.get('num_blocks', 4),
        use_checkpoint=config.get('use_checkpoint', True),
        use_mixed_precision=config.get('use_mixed_precision', True),
        target_size=input_size
    )