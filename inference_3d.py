#!/usr/bin/env python
"""
3D Reconstruction Inference Script for HSI-Gaussian
Performs 3D reconstruction from trained HSI-VAE model
"""

import torch
import numpy as np
from pathlib import Path
import argparse
import yaml
import open3d as o3d
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

from hsi_gaussian.data.envi_loader import ENVILoader
from hsi_gaussian.data.hsi_dataset import HSIMultiViewDataset
from hsi_gaussian.models.hsi_vae import HSIVAE
from hsi_gaussian.utils.spectral_ops import SpectralProcessor
from hsi_gaussian.utils.pose_estimation import HSIPoseEstimator, PoseEstimationConfig


class HSI3DReconstructor:
    """
    3D Reconstruction from HSI using trained VAE model
    """
    
    def __init__(self, checkpoint_path: str, config_path: str):
        """
        Initialize 3D reconstructor
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            config_path: Path to configuration file
        """
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        self.model.eval()
        
        # Initialize spectral processor
        self.spectral_processor = SpectralProcessor(
            num_bands=self.config['data']['num_bands'],
            selection_method=self.config['data']['band_selection']['method'],
            num_selected=self.config['data']['band_selection']['num_selected'],
            norm_method=self.config['data']['preprocessing']['normalization']
        )
        
        # Initialize pose estimator
        pose_config = PoseEstimationConfig(
            feature_type=self.config['pose_estimation']['feature_extractor'],
            matcher_type=self.config['pose_estimation']['matcher'],
            max_features=self.config['pose_estimation']['max_features'],
            use_hloc=False  # Use OpenCV for now
        )
        self.pose_estimator = HSIPoseEstimator(pose_config)
        
    def _load_model(self, checkpoint_path: str) -> HSIVAE:
        """Load trained model from checkpoint"""
        print(f"Loading model from {checkpoint_path}")
        
        # Determine input channels
        if self.config['data']['band_selection']['method'] == 'all':
            in_channels = self.config['data']['num_bands']
        else:
            in_channels = self.config['data']['band_selection']['num_selected']
            
        # Create model
        model = HSIVAE(
            in_channels=in_channels,
            latent_dim=self.config['model']['vae']['latent_dim'],
            hidden_dims=self.config['model']['vae']['hidden_dims'],
            spectral_compression=self.config['model']['vae']['spectral_compression'],
            image_size=256,
            beta=self.config['model']['vae']['beta']
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['vae_state_dict'])
        
        print(f"Model loaded successfully (epoch {checkpoint['epoch']})")
        return model
        
    def reconstruct_from_multiview(self, data_dir: str) -> dict:
        """
        Perform 3D reconstruction from multi-view HSI data
        
        Args:
            data_dir: Directory containing multi-view HSI data
            
        Returns:
            Dictionary containing reconstruction results
        """
        print(f"\nProcessing multi-view data from {data_dir}")
        
        # Load all views
        views_data = self._load_multiview_data(data_dir)
        
        # Extract latent representations
        latents = []
        reconstructions = []
        
        print("\nExtracting latent representations...")
        for view_name, hsi_data in tqdm(views_data.items()):
            # Process spectral data
            processed, _ = self.spectral_processor.process(hsi_data[:256, :256, :])
            
            # Convert to tensor
            tensor = torch.from_numpy(processed).float()
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            # Get latent representation
            with torch.no_grad():
                output = self.model(tensor)
                latents.append(output['z'].cpu().numpy())
                reconstructions.append(output['reconstruction'].cpu())
                
        # Estimate camera poses
        print("\nEstimating camera poses...")
        poses = self._estimate_poses(views_data)
        
        # Generate 3D point cloud from latents
        print("\nGenerating 3D point cloud...")
        point_cloud = self._generate_point_cloud(latents, poses, views_data)
        
        # Create mesh (optional)
        mesh = self._generate_mesh(point_cloud)
        
        return {
            'point_cloud': point_cloud,
            'mesh': mesh,
            'latents': np.array(latents),
            'poses': poses,
            'reconstructions': reconstructions
        }
        
    def _load_multiview_data(self, data_dir: str) -> dict:
        """Load multi-view HSI data"""
        data_path = Path(data_dir)
        views_data = {}
        
        # Find all view directories
        view_dirs = sorted([d for d in data_path.iterdir() 
                          if d.is_dir() and 'degree' in d.name])
        
        for view_dir in view_dirs:
            # Load HSI data
            hdr_files = list(view_dir.glob("*.hdr"))
            if hdr_files:
                loader = ENVILoader(str(hdr_files[0]))
                hsi_data = loader.load_data()
                views_data[view_dir.name] = hsi_data
                
        print(f"Loaded {len(views_data)} views")
        return views_data
        
    def _estimate_poses(self, views_data: dict) -> dict:
        """Estimate camera poses from multi-view data"""
        # Convert HSI to RGB proxies
        rgb_images = {}
        for view_name, hsi_data in views_data.items():
            rgb_proxy = self.pose_estimator._hsi_to_rgb_proxy(hsi_data)
            rgb_images[view_name] = rgb_proxy
            
        # Estimate poses
        poses = self.pose_estimator.estimate_poses(rgb_images)
        
        # If pose estimation failed, use default circular arrangement
        if not poses:
            print("Using default circular camera arrangement")
            poses = self._default_circular_poses(len(views_data), list(views_data.keys()))
            
        return poses
        
    def _default_circular_poses(self, num_views: int, view_names: list = None) -> dict:
        """Generate default circular camera poses"""
        poses = {}
        radius = 2.0
        
        if view_names is None:
            view_names = [f"view_{i}" for i in range(num_views)]
            
        for i, view_name in enumerate(view_names):
            angle = 2 * np.pi * i / num_views
            
            # Camera position
            x = radius * np.cos(angle)
            y = 0
            z = radius * np.sin(angle)
            
            # Look at origin
            t = np.array([x, y, z])
            
            # Rotation matrix (looking at origin)
            forward = -t / np.linalg.norm(t)
            right = np.cross([0, 1, 0], forward)
            right = right / np.linalg.norm(right)
            up = np.cross(forward, right)
            
            R = np.stack([right, up, -forward], axis=1)
            
            # Simple intrinsics
            K = np.array([
                [500, 0, 160],
                [0, 500, 120],
                [0, 0, 1]
            ])
            
            poses[view_name] = {
                'R': R,
                't': t,
                'K': K
            }
            
        return poses
        
    def _generate_point_cloud(self, latents: list, poses: dict, views_data: dict) -> o3d.geometry.PointCloud:
        """
        Generate 3D point cloud from latent representations
        
        This is a simplified version - in practice, you would use the 
        GaussianAnything diffusion model to generate 3D Gaussians
        """
        points = []
        colors = []
        
        print("Generating point cloud from latent space...")
        
        # For each view, decode latent to get depth and project to 3D
        for i, (view_name, latent) in enumerate(zip(views_data.keys(), latents)):
            if view_name not in poses:
                continue
                
            pose = poses[view_name]
            
            # Decode latent to get pseudo-depth (simplified)
            # In practice, this would use the full GaussianAnything pipeline
            depth_map = self._latent_to_depth(latent)
            
            # Get RGB proxy for colors
            rgb_proxy = self.pose_estimator._hsi_to_rgb_proxy(views_data[view_name])
            
            # Unproject to 3D
            h, w = depth_map.shape
            
            # Resize RGB proxy to match depth map size
            from scipy import ndimage
            rgb_proxy_resized = ndimage.zoom(rgb_proxy, (h/rgb_proxy.shape[0], w/rgb_proxy.shape[1], 1))
            
            K = pose['K']
            R = pose['R']
            t = pose['t']
            
            # Create pixel grid
            xx, yy = np.meshgrid(np.arange(w), np.arange(h))
            pixels = np.stack([xx, yy, np.ones_like(xx)], axis=-1).reshape(-1, 3)
            
            # Unproject
            rays = np.linalg.inv(K) @ pixels.T
            rays = rays.T
            
            # Apply depth
            depth_flat = depth_map.flatten()
            points_cam = rays * depth_flat[:, np.newaxis]
            
            # Transform to world coordinates
            points_world = (R.T @ (points_cam.T - t.reshape(3, 1))).T
            
            # Get colors (matching depth map size)
            colors_view = rgb_proxy_resized.reshape(-1, 3)
            
            # Filter valid points
            valid_mask = (depth_flat > 0.1) & (depth_flat < 10.0)
            points.append(points_world[valid_mask])
            colors.append(colors_view[valid_mask])
            
        # Combine all points
        if points:
            all_points = np.vstack(points)
            all_colors = np.vstack(colors)
            
            # Create Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(all_points)
            pcd.colors = o3d.utility.Vector3dVector(all_colors)
            
            # Remove outliers
            pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            
            print(f"Generated point cloud with {len(pcd.points)} points")
            return pcd
        else:
            warnings.warn("No valid points generated")
            return o3d.geometry.PointCloud()
            
    def _latent_to_depth(self, latent: np.ndarray) -> np.ndarray:
        """
        Convert latent vector to depth map (simplified)
        In practice, this would use the diffusion model
        """
        # Decode latent to get spatial features
        latent_tensor = torch.from_numpy(latent).float().to(self.device)
        
        with torch.no_grad():
            # Use decoder to generate features
            features = self.model.decoder.fc(latent_tensor)
            features = features.view(1, -1, 
                                    self.model.decoder.init_size,
                                    self.model.decoder.init_size)
            
            # Upsample to get depth-like map
            for layer in self.model.decoder.decoder[:2]:  # Use first 2 layers
                features = layer(features)
                
        # Convert to depth (simplified - just use first channel)
        depth = features[0, 0].cpu().numpy()
        
        # Normalize to reasonable depth range
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        depth = 0.5 + depth * 2.0  # Range [0.5, 2.5]
        
        return depth
        
    def _generate_mesh(self, point_cloud: o3d.geometry.PointCloud) -> o3d.geometry.TriangleMesh:
        """Generate mesh from point cloud using Poisson reconstruction"""
        if len(point_cloud.points) == 0:
            return None
            
        print("Generating mesh from point cloud...")
        
        # Estimate normals
        point_cloud.estimate_normals()
        
        # Poisson reconstruction
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            point_cloud, depth=9
        )
        
        # Remove outlier vertices
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
        
        print(f"Generated mesh with {len(mesh.vertices)} vertices and {len(mesh.triangles)} faces")
        return mesh
        
    def visualize_results(self, results: dict):
        """Visualize reconstruction results"""
        print("\nVisualizing results...")
        
        # Create visualization
        vis_list = []
        
        # Add point cloud
        if results['point_cloud'] and len(results['point_cloud'].points) > 0:
            vis_list.append(results['point_cloud'])
            
        # Add mesh
        if results['mesh'] and len(results['mesh'].vertices) > 0:
            mesh_vis = results['mesh']
            mesh_vis.paint_uniform_color([0.7, 0.7, 0.7])
            mesh_vis.compute_vertex_normals()
            vis_list.append(mesh_vis)
            
        # Add coordinate frame
        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        vis_list.append(coord_frame)
        
        # Visualize
        if vis_list:
            o3d.visualization.draw_geometries(
                vis_list,
                window_name="HSI 3D Reconstruction",
                width=1024,
                height=768
            )
        else:
            print("No geometry to visualize")
            
    def save_results(self, results: dict, output_dir: str):
        """Save reconstruction results"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\nSaving results to {output_path}")
        
        # Save point cloud
        if results['point_cloud'] and len(results['point_cloud'].points) > 0:
            pcd_path = output_path / "reconstruction.ply"
            o3d.io.write_point_cloud(str(pcd_path), results['point_cloud'])
            print(f"Saved point cloud to {pcd_path}")
            
        # Save mesh
        if results['mesh'] and len(results['mesh'].vertices) > 0:
            mesh_path = output_path / "reconstruction_mesh.obj"
            o3d.io.write_triangle_mesh(str(mesh_path), results['mesh'])
            print(f"Saved mesh to {mesh_path}")
            
        # Save latents
        latents_path = output_path / "latents.npy"
        np.save(latents_path, results['latents'])
        print(f"Saved latents to {latents_path}")
        
        # Save poses
        poses_path = output_path / "poses.npz"
        np.savez(poses_path, **results['poses'])
        print(f"Saved poses to {poses_path}")
        
        print("\nReconstruction complete!")


def main():
    parser = argparse.ArgumentParser(description="3D Reconstruction from HSI")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='logs/checkpoints/best_model.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='hsi_gaussian/configs/base_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='sample_data',
        help='Path to multi-view HSI data'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='outputs/reconstruction',
        help='Output directory for results'
    )
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Visualize results'
    )
    
    args = parser.parse_args()
    
    # Create reconstructor
    reconstructor = HSI3DReconstructor(args.checkpoint, args.config)
    
    # Perform reconstruction
    results = reconstructor.reconstruct_from_multiview(args.data)
    
    # Save results
    reconstructor.save_results(results, args.output)
    
    # Visualize if requested
    if args.visualize:
        reconstructor.visualize_results(results)


if __name__ == "__main__":
    main()