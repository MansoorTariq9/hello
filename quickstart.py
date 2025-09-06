#!/usr/bin/env python
"""
Quick Start Script for HSI-Gaussian 3D Reconstruction
This script demonstrates the basic pipeline
"""

import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from hsi_gaussian.data.envi_loader import ENVILoader
from hsi_gaussian.data.hsi_dataset import HSIMultiViewDataset
from hsi_gaussian.models.hsi_vae import HSIVAE
from hsi_gaussian.utils.spectral_ops import SpectralProcessor
from hsi_gaussian.utils.pose_estimation import HSIPoseEstimator, PoseEstimationConfig


def main():
    print("="*60)
    print("HSI-Gaussian 3D Reconstruction - Quick Start")
    print("="*60)
    
    # 1. Load and visualize HSI data
    print("\n1. Loading HSI Data...")
    loader = ENVILoader('./sample_data/0degree_001/0degree_raw.hdr')
    hsi_data = loader.load_data()
    print(f"   ✓ Loaded HSI cube: {hsi_data.shape}")
    
    # Convert to RGB for visualization
    rgb_proxy = loader.to_rgb()
    print(f"   ✓ Generated RGB proxy: {rgb_proxy.shape}")
    
    # 2. Apply spectral processing
    print("\n2. Processing Spectral Data...")
    processor = SpectralProcessor(
        num_bands=120,
        selection_method="pca",
        num_selected=32,
        norm_method="minmax"
    )
    
    processed_data, selected_bands = processor.process(hsi_data)
    print(f"   ✓ Compressed from 120 to {processed_data.shape[2]} bands")
    print(f"   ✓ Data normalized to [{processed_data.min():.2f}, {processed_data.max():.2f}]")
    
    # 3. Initialize VAE model
    print("\n3. Initializing HSI-VAE Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")
    
    model = HSIVAE(
        in_channels=32,  # After PCA compression
        latent_dim=256,
        hidden_dims=[32, 64, 128],
        spectral_compression=16,
        image_size=256  # Use standard size for VAE
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   ✓ Model initialized with {num_params:,} parameters")
    
    # 4. Test forward pass
    print("\n4. Testing Model Forward Pass...")
    # Convert to tensor and resize to match model expectations
    test_input = torch.from_numpy(processed_data[:256, :256, :]).float()  # Crop to 256x256
    test_input = test_input.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
    test_input = test_input.to(device)
    
    with torch.no_grad():
        output = model(test_input)
    
    print(f"   ✓ Input shape: {test_input.shape}")
    print(f"   ✓ Reconstruction shape: {output['reconstruction'].shape}")
    print(f"   ✓ Latent shape: {output['z'].shape}")
    
    # 5. Load multi-view dataset
    print("\n5. Loading Multi-view Dataset...")
    dataset = HSIMultiViewDataset(
        data_root='./sample_data',
        num_bands=120,
        band_selection="uniform",
        num_selected_bands=30,
        spectral_norm="minmax"
    )
    
    print(f"   ✓ Dataset size: {len(dataset)} views")
    
    if len(dataset) > 0:
        sample = dataset[0]
        print(f"   ✓ Sample view: {sample['view']}")
        print(f"   ✓ Angle: {sample['angle']:.1f}°")
        print(f"   ✓ Tensor shape: {sample['hsi'].shape}")
    
    # 6. Test pose estimation
    print("\n6. Testing Pose Estimation...")
    pose_config = PoseEstimationConfig(
        feature_type="sift",
        matcher_type="flann",
        use_hloc=False  # Use OpenCV for now
    )
    
    pose_estimator = HSIPoseEstimator(pose_config)
    
    # Create test RGB proxies
    test_rgb = pose_estimator._hsi_to_rgb_proxy(hsi_data)
    print(f"   ✓ Generated RGB proxy for pose estimation")
    
    # Extract features
    kp, desc = pose_estimator._extract_features_opencv(test_rgb)
    print(f"   ✓ Extracted {len(kp)} keypoints")
    
    # 7. Visualize results
    print("\n7. Saving Visualization...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Original RGB proxy
    axes[0, 0].imshow(rgb_proxy)
    axes[0, 0].set_title("RGB Proxy (Original)")
    axes[0, 0].axis('off')
    
    # Selected spectral bands
    if processed_data.shape[2] >= 3:
        axes[0, 1].imshow(processed_data[:, :, :3])
        axes[0, 1].set_title("First 3 PCA Components")
        axes[0, 1].axis('off')
    
    # Single band
    axes[0, 2].imshow(hsi_data[:, :, 60], cmap='viridis')
    axes[0, 2].set_title("Band 60 (700nm)")
    axes[0, 2].axis('off')
    
    # Spectral signature at center pixel
    center_y, center_x = hsi_data.shape[0]//2, hsi_data.shape[1]//2
    spectrum = hsi_data[center_y, center_x, :]
    wavelengths = np.array(loader.header.wavelength)
    
    axes[1, 0].plot(wavelengths, spectrum)
    axes[1, 0].set_xlabel("Wavelength (nm)")
    axes[1, 0].set_ylabel("Radiance")
    axes[1, 0].set_title(f"Spectral Signature at ({center_x}, {center_y})")
    axes[1, 0].grid(True)
    
    # Histogram of first band
    axes[1, 1].hist(hsi_data[:, :, 0].flatten(), bins=50, alpha=0.7)
    axes[1, 1].set_xlabel("Radiance Value")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].set_title("Band 0 Histogram")
    axes[1, 1].grid(True)
    
    # Feature points
    if len(kp) > 0:
        rgb_with_kp = test_rgb.copy()
        for point in kp[:100]:  # Show first 100 keypoints
            x, y = map(int, point.pt)
            rgb_with_kp[max(0, y-2):min(y+3, rgb_with_kp.shape[0]), 
                       max(0, x-2):min(x+3, rgb_with_kp.shape[1])] = [1, 0, 0]
    else:
        rgb_with_kp = test_rgb
    
    axes[1, 2].imshow(rgb_with_kp)
    axes[1, 2].set_title(f"Feature Points ({len(kp)} detected)")
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('quickstart_visualization.png', dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved visualization to 'quickstart_visualization.png'")
    
    print("\n" + "="*60)
    print("Quick Start Complete!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Run full tests: python test_hsi_system.py")
    print("2. Start training: python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml")
    print("3. Check visualization: quickstart_visualization.png")
    print("\n✨ System is ready for HSI 3D reconstruction!")


if __name__ == "__main__":
    main()