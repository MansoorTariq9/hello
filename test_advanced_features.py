#!/usr/bin/env python
"""
Test script for advanced features (high resolution and diffusion)
"""

import numpy as np
import torch
from pathlib import Path
import sys

# Test imports
print("Testing imports...")
try:
    from hsi_gaussian.models.memory_efficient_vae import MemoryEfficientHSIVAE
    print("✅ Memory-efficient VAE imported")
except ImportError as e:
    print(f"❌ Failed to import Memory-efficient VAE: {e}")

try:
    from hsi_gaussian.models.diffusion_3d import HSIGaussianDiffusion, GaussianConfig
    print("✅ Diffusion model imported")
except ImportError as e:
    print(f"❌ Failed to import Diffusion model: {e}")

# Test memory-efficient VAE
print("\n" + "="*50)
print("Testing Memory-Efficient VAE")
print("="*50)

# Test standard resolution
print("\n1. Testing standard resolution (256x256)...")
vae_standard = MemoryEfficientHSIVAE(
    in_channels=32,
    latent_dim=256,
    base_channels=32,
    num_blocks=3,
    use_checkpoint=False,
    target_size=(256, 256)
)

# Create dummy input
x_standard = torch.randn(2, 32, 256, 256)
print(f"   Input shape: {x_standard.shape}")

with torch.no_grad():
    output_standard = vae_standard(x_standard)
    
print(f"   ✅ Standard resolution works!")
print(f"   Reconstruction shape: {output_standard['reconstruction'].shape}")
print(f"   Latent shape: {output_standard['latent'].shape}")

# Test high resolution
print("\n2. Testing high resolution (332x324)...")
vae_highres = MemoryEfficientHSIVAE(
    in_channels=32,
    latent_dim=256,
    base_channels=32,
    num_blocks=3,
    use_checkpoint=True,
    target_size=(332, 324)
)

# Create dummy input
x_highres = torch.randn(1, 32, 332, 324)
print(f"   Input shape: {x_highres.shape}")

with torch.no_grad():
    output_highres = vae_highres(x_highres)
    
print(f"   ✅ High resolution works!")
print(f"   Reconstruction shape: {output_highres['reconstruction'].shape}")
print(f"   Latent shape: {output_highres['latent'].shape}")

# Test diffusion model (lightweight version)
print("\n" + "="*50)
print("Testing Diffusion Model (Lightweight)")
print("="*50)

# Create small config for testing
config = GaussianConfig(
    num_gaussians=100,  # Reduced from 10000
    sh_degree=1  # Reduced from 3
)

diffusion = HSIGaussianDiffusion(
    latent_dim=256,
    hidden_dim=128,  # Reduced from 768
    num_layers=2,    # Reduced from 12
    num_heads=4,     # Reduced from 12
    gaussian_config=config,
    spectral_channels=32,
    num_timesteps=10  # Reduced from 1000
)

print(f"Diffusion model config:")
print(f"   Gaussians: {config.num_gaussians}")
print(f"   Hidden dim: 128")
print(f"   Layers: 2")
print(f"   Timesteps: 10")

# Test forward pass
latents = torch.randn(2, 256)
spectral = torch.randn(2, 32)
timesteps = torch.tensor([5, 5])

with torch.no_grad():
    gaussians = diffusion(latents, spectral, timesteps)

print(f"\n✅ Diffusion forward pass works!")
print(f"   Positions shape: {gaussians['positions'].shape}")
print(f"   Scales shape: {gaussians['scales'].shape}")
print(f"   Rotations shape: {gaussians['rotations'].shape}")
print(f"   Opacities shape: {gaussians['opacities'].shape}")

# Memory usage estimate
print("\n" + "="*50)
print("Memory Usage Estimates")
print("="*50)

def estimate_memory(model):
    """Estimate model memory in MB"""
    total_params = 0
    for param in model.parameters():
        total_params += param.numel()
    return total_params * 4 / (1024 * 1024)  # 4 bytes per float32

print(f"Standard VAE: {estimate_memory(vae_standard):.1f} MB")
print(f"High-res VAE: {estimate_memory(vae_highres):.1f} MB")
print(f"Diffusion (light): {estimate_memory(diffusion):.1f} MB")

# Full model estimate
full_diffusion_params = 768 * 768 * 12 * 4  # Approximate for full model
full_diffusion_mb = full_diffusion_params * 4 / (1024 * 1024)
print(f"Diffusion (full): ~{full_diffusion_mb:.1f} MB")

print("\n" + "="*50)
print("✅ All advanced features tested successfully!")
print("="*50)

print("\nRecommendations:")
print("- Use standard resolution (256x256) for faster processing")
print("- Use high resolution (332x324) when quality is priority")
print("- Use lightweight diffusion config for CPU/limited memory")
print("- Use full diffusion config with GPU for best quality")