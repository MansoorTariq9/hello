#!/usr/bin/env python
"""
Advanced 3D inference with full GaussianAnything pipeline
Supports diffusion-based Gaussian generation and high resolution processing
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import argparse
from typing import Dict, Optional, Tuple, List
import logging
from tqdm import tqdm
import json

from hsi_gaussian.data.envi_loader import ENVILoader
from hsi_gaussian.models.memory_efficient_vae import create_memory_efficient_vae
from hsi_gaussian.models.diffusion_3d import create_diffusion_model, GaussianRenderer
from hsi_gaussian.utils.spectral_processing import SpectralProcessor
from hsi_gaussian.pose_estimation.pose_estimator import PoseEstimator


class AdvancedHSI3DInference:
    """
    Advanced inference pipeline with full GaussianAnything integration
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'cuda',
        use_high_resolution: bool = False,
        use_diffusion: bool = True,
        config_path: Optional[str] = None
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.use_high_resolution = use_high_resolution
        self.use_diffusion = use_diffusion
        
        # Set up logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize models
        self._init_models(checkpoint_path)
        
        # Initialize processors
        self.spectral_processor = SpectralProcessor(
            num_components=self.config.get('pca_components', 32)
        )
        self.pose_estimator = PoseEstimator()
        
        if self.use_diffusion:
            self.renderer = GaussianRenderer(
                image_size=332 if use_high_resolution else 256
            )
    
    def _load_config(self, config_path: Optional[str]) -> dict:
        """Load configuration from file or use defaults"""
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Default configuration
        return {
            'pca_components': 32,
            'latent_dim': 512,
            'base_channels': 64,
            'num_blocks': 4,
            'use_checkpoint': True,
            'use_mixed_precision': torch.cuda.is_available(),
            'num_gaussians': 10000,
            'diffusion_steps': 50,
            'guidance_scale': 2.0
        }
    
    def _init_models(self, checkpoint_path: str):
        """Initialize VAE and optionally diffusion model"""
        # Determine target size based on resolution mode
        target_size = (332, 324) if self.use_high_resolution else (256, 256)
        
        # Create memory-efficient VAE
        self.vae = create_memory_efficient_vae(
            self.config,
            input_size=target_size
        ).to(self.device)
        
        # Load checkpoint
        if Path(checkpoint_path).exists():
            self.logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                self.vae.load_state_dict(checkpoint['model_state_dict'], strict=False)
            elif 'state_dict' in checkpoint:
                self.vae.load_state_dict(checkpoint['state_dict'], strict=False)
            else:
                self.vae.load_state_dict(checkpoint, strict=False)
        
        self.vae.eval()
        
        # Initialize diffusion model if enabled
        if self.use_diffusion:
            self.logger.info("Initializing diffusion model")
            self.diffusion = create_diffusion_model(self.config).to(self.device)
            self.diffusion.eval()
    
    def process_hsi_view(
        self,
        hsi_path: str,
        header_path: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a single HSI view
        
        Returns:
            Compressed HSI data and spectral features
        """
        # Load HSI data
        loader = ENVILoader(header_path)  # ENVILoader only takes header path
        hsi_data = loader.load_data()
        
        # Apply PCA compression
        compressed = self.spectral_processor.fit_transform(hsi_data)
        
        # Convert to tensor
        hsi_tensor = torch.from_numpy(compressed).float()
        
        # Reshape for neural network (C, H, W)
        hsi_tensor = hsi_tensor.permute(2, 0, 1)
        
        # Handle high resolution mode
        if self.use_high_resolution:
            # Use full resolution
            target_size = (332, 324)
        else:
            # Downsample to 256x256
            target_size = (256, 256)
            hsi_tensor = F.interpolate(
                hsi_tensor.unsqueeze(0),
                size=target_size,
                mode='bilinear',
                align_corners=False
            ).squeeze(0)
        
        # Extract spectral features (mean spectrum)
        spectral_features = hsi_tensor.mean(dim=(1, 2))
        
        return hsi_tensor, spectral_features
    
    @torch.no_grad()
    def encode_multiview(
        self,
        data_dir: str,
        batch_size: int = 4
    ) -> Dict[str, torch.Tensor]:
        """
        Encode multiple HSI views with memory efficiency
        
        Args:
            data_dir: Directory containing HSI views
            batch_size: Batch size for processing
            
        Returns:
            Dictionary with latents and spectral features
        """
        data_path = Path(data_dir)
        view_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
        
        if not view_dirs:
            view_dirs = [data_path]
        
        all_latents = []
        all_spectral = []
        all_reconstructions = []
        
        self.logger.info(f"Processing {len(view_dirs)} views")
        
        # Process in batches for memory efficiency
        for i in range(0, len(view_dirs), batch_size):
            batch_dirs = view_dirs[i:i+batch_size]
            batch_data = []
            batch_spectral = []
            
            for view_dir in batch_dirs:
                # Find HSI files - check for raw files without extension
                hsi_files = list(view_dir.glob("*.img")) + list(view_dir.glob("*.dat"))
                
                # Check for files without extension (like "0degree_raw")
                if not hsi_files:
                    raw_files = [f for f in view_dir.iterdir() 
                                if f.is_file() and not f.suffix and 'raw' in f.name]
                    if raw_files:
                        hsi_files = raw_files
                
                if not hsi_files:
                    self.logger.warning(f"No HSI files found in {view_dir}")
                    continue
                
                hsi_file = hsi_files[0]
                header_file = hsi_file.with_suffix('.hdr')
                
                # Process view
                hsi_tensor, spectral_features = self.process_hsi_view(
                    str(hsi_file),
                    str(header_file)
                )
                
                batch_data.append(hsi_tensor)
                batch_spectral.append(spectral_features)
            
            if batch_data:
                # Stack batch
                batch_tensor = torch.stack(batch_data).to(self.device)
                
                # Encode with VAE
                if self.config.get('use_mixed_precision', False) and self.device.type == 'cuda':
                    with torch.cuda.amp.autocast():
                        outputs = self.vae(batch_tensor)
                else:
                    outputs = self.vae(batch_tensor)
                
                all_latents.append(outputs['latent'].cpu())
                all_spectral.append(torch.stack(batch_spectral))
                all_reconstructions.append(outputs['reconstruction'].cpu())
                
                # Clear cache for memory efficiency
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        
        return {
            'latents': torch.cat(all_latents, dim=0),
            'spectral_features': torch.cat(all_spectral, dim=0),
            'reconstructions': torch.cat(all_reconstructions, dim=0) if all_reconstructions else None
        }
    
    @torch.no_grad()
    def generate_gaussians(
        self,
        latents: torch.Tensor,
        spectral_features: torch.Tensor,
        num_steps: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """
        Generate 3D Gaussians using diffusion model
        
        Args:
            latents: VAE latent codes
            spectral_features: Spectral features
            num_steps: Number of diffusion steps
            
        Returns:
            Dictionary of Gaussian parameters
        """
        if not self.use_diffusion:
            self.logger.warning("Diffusion model not enabled, using simple generation")
            return self._generate_simple_gaussians(latents)
        
        self.logger.info("Generating 3D Gaussians with diffusion model")
        
        # Move to device
        latents = latents.to(self.device)
        spectral_features = spectral_features.to(self.device)
        
        # Generate Gaussians
        num_steps = num_steps or self.config.get('diffusion_steps', 50)
        gaussians = self.diffusion.sample(
            latents,
            spectral_features,
            num_steps=num_steps,
            guidance_scale=self.config.get('guidance_scale', 2.0)
        )
        
        # Convert to numpy
        gaussians_np = {
            k: v.cpu().numpy() for k, v in gaussians.items()
        }
        
        return gaussians_np
    
    def _generate_simple_gaussians(
        self,
        latents: torch.Tensor
    ) -> Dict[str, np.ndarray]:
        """Simple Gaussian generation without diffusion"""
        B = latents.shape[0]
        num_gaussians = self.config.get('num_gaussians', 10000)
        
        # Generate random Gaussians based on latents
        positions = torch.randn(B, num_gaussians, 3) * 0.5
        scales = torch.ones(B, num_gaussians, 3) * 0.01
        rotations = F.normalize(torch.randn(B, num_gaussians, 4), dim=-1)
        opacities = torch.ones(B, num_gaussians, 1) * 0.8
        
        # Simple SH coefficients (just base color)
        sh_coeffs = torch.randn(B, num_gaussians, 48)
        
        return {
            'positions': positions.numpy(),
            'scales': scales.numpy(),
            'rotations': rotations.numpy(),
            'opacities': opacities.numpy(),
            'sh_coeffs': sh_coeffs.numpy()
        }
    
    def save_gaussians(
        self,
        gaussians: Dict[str, np.ndarray],
        output_dir: str
    ):
        """
        Save Gaussian parameters to disk
        
        Args:
            gaussians: Dictionary of Gaussian parameters
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save as compressed numpy archive
        np.savez_compressed(
            output_path / "gaussians.npz",
            **gaussians
        )
        
        # Save metadata
        metadata = {
            'num_views': gaussians['positions'].shape[0],
            'num_gaussians': gaussians['positions'].shape[1],
            'use_high_resolution': self.use_high_resolution,
            'use_diffusion': self.use_diffusion
        }
        
        with open(output_path / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Saved Gaussians to {output_path}")
    
    def export_to_ply(
        self,
        gaussians: Dict[str, np.ndarray],
        output_path: str,
        view_idx: int = 0
    ):
        """
        Export Gaussians to PLY format for visualization
        
        Args:
            gaussians: Gaussian parameters
            output_path: Output PLY file path
            view_idx: Which view to export
        """
        # Extract single view
        positions = gaussians['positions'][view_idx]
        opacities = gaussians['opacities'][view_idx]
        scales = gaussians['scales'][view_idx]
        
        # Create PLY header
        num_points = positions.shape[0]
        header = f"""ply
format ascii 1.0
element vertex {num_points}
property float x
property float y
property float z
property float opacity
property float scale_x
property float scale_y
property float scale_z
end_header
"""
        
        # Write PLY file
        with open(output_path, 'w') as f:
            f.write(header)
            for i in range(num_points):
                f.write(f"{positions[i, 0]:.6f} {positions[i, 1]:.6f} {positions[i, 2]:.6f} ")
                f.write(f"{opacities[i, 0]:.6f} ")
                f.write(f"{scales[i, 0]:.6f} {scales[i, 1]:.6f} {scales[i, 2]:.6f}\n")
        
        self.logger.info(f"Exported {num_points} Gaussians to {output_path}")
    
    def run_full_pipeline(
        self,
        data_dir: str,
        output_dir: str,
        export_ply: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Run complete advanced inference pipeline
        
        Args:
            data_dir: Input HSI data directory
            output_dir: Output directory
            export_ply: Whether to export PLY files
            
        Returns:
            Generated Gaussian parameters
        """
        self.logger.info("Starting advanced 3D reconstruction pipeline")
        
        # Encode multiview HSI data
        encoded = self.encode_multiview(data_dir)
        
        # Generate 3D Gaussians
        gaussians = self.generate_gaussians(
            encoded['latents'],
            encoded['spectral_features']
        )
        
        # Save results
        self.save_gaussians(gaussians, output_dir)
        
        # Export PLY for visualization
        if export_ply:
            output_path = Path(output_dir)
            for i in range(min(5, gaussians['positions'].shape[0])):
                ply_path = output_path / f"gaussians_view_{i:03d}.ply"
                self.export_to_ply(gaussians, str(ply_path), view_idx=i)
        
        # Save reconstructions if available
        if encoded.get('reconstructions') is not None:
            np.save(
                Path(output_dir) / "vae_reconstructions.npy",
                encoded['reconstructions'].numpy()
            )
        
        self.logger.info(f"Pipeline completed. Results saved to {output_dir}")
        
        return gaussians


def main():
    parser = argparse.ArgumentParser(description="Advanced HSI 3D Reconstruction")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='logs/checkpoints/best_model.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='sample_data',
        help='Path to HSI data directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs/advanced_reconstruction',
        help='Output directory'
    )
    parser.add_argument(
        '--high-resolution',
        action='store_true',
        help='Use full 332x324 resolution'
    )
    parser.add_argument(
        '--use-diffusion',
        action='store_true',
        help='Use diffusion model for Gaussian generation'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to configuration file'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device to use (cuda/cpu)'
    )
    
    args = parser.parse_args()
    
    # Run inference
    inference = AdvancedHSI3DInference(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_high_resolution=args.high_resolution,
        use_diffusion=args.use_diffusion,
        config_path=args.config
    )
    
    gaussians = inference.run_full_pipeline(
        data_dir=args.data,
        output_dir=args.output,
        export_ply=True
    )
    
    print(f"\nGenerated {gaussians['positions'].shape[1]} Gaussians")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()