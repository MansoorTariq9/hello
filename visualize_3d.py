#!/usr/bin/env python
"""
3D Visualization Script for HSI Reconstruction Results
"""

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def visualize_reconstruction(reconstruction_dir: str):
    """
    Visualize 3D reconstruction results
    
    Args:
        reconstruction_dir: Directory containing reconstruction files
    """
    rec_path = Path(reconstruction_dir)
    
    print(f"Loading reconstruction from {rec_path}")
    
    # Load point cloud
    pcd_path = rec_path / "reconstruction.ply"
    if pcd_path.exists():
        pcd = o3d.io.read_point_cloud(str(pcd_path))
        print(f"Loaded point cloud: {len(pcd.points)} points")
    else:
        pcd = None
        print("No point cloud found")
        
    # Load mesh
    mesh_path = rec_path / "reconstruction_mesh.obj"
    if mesh_path.exists():
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        mesh.compute_vertex_normals()
        print(f"Loaded mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} faces")
    else:
        mesh = None
        print("No mesh found")
        
    # Create visualization
    vis_list = []
    
    # Add point cloud with larger points
    if pcd is not None:
        # Color point cloud
        if not pcd.has_colors():
            pcd.paint_uniform_color([0.3, 0.7, 0.3])
        vis_list.append(pcd)
        
    # Add mesh
    if mesh is not None:
        # Make mesh semi-transparent
        mesh.paint_uniform_color([0.7, 0.7, 0.9])
        vis_list.append(mesh)
        
    # Add coordinate frame
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)
    vis_list.append(coord_frame)
    
    # Add bounding box
    if pcd is not None:
        bbox = pcd.get_axis_aligned_bounding_box()
        bbox.color = (1, 0, 0)
        vis_list.append(bbox)
        
    if vis_list:
        print("\n=== Visualization Controls ===")
        print("Mouse:")
        print("  - Left click + drag: Rotate")
        print("  - Scroll: Zoom")
        print("  - Right click + drag: Pan")
        print("\nKeyboard:")
        print("  - R: Reset view")
        print("  - +/-: Increase/decrease point size")
        print("  - N: Show vertex normals")
        print("  - S: Take screenshot")
        print("  - Q/Esc: Quit")
        print("==============================\n")
        
        # Create visualizer with custom settings
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="HSI 3D Reconstruction", width=1280, height=960)
        
        # Add geometries
        for geometry in vis_list:
            vis.add_geometry(geometry)
            
        # Set render options
        render_option = vis.get_render_option()
        render_option.point_size = 3.0
        render_option.line_width = 2.0
        render_option.show_coordinate_frame = True
        render_option.background_color = np.array([0.1, 0.1, 0.1])
        
        # Set view
        view_control = vis.get_view_control()
        view_control.set_zoom(0.8)
        
        # Run visualizer
        vis.run()
        vis.destroy_window()
    else:
        print("No geometry to visualize")
        
    # Load and display latents info
    latents_path = rec_path / "latents.npy"
    if latents_path.exists():
        latents = np.load(latents_path)
        print(f"\nLatent representations shape: {latents.shape}")
        print(f"Latent statistics:")
        print(f"  Mean: {latents.mean():.4f}")
        print(f"  Std: {latents.std():.4f}")
        print(f"  Min: {latents.min():.4f}")
        print(f"  Max: {latents.max():.4f}")
        
        # Plot latent distribution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Histogram of latent values
        axes[0].hist(latents.flatten(), bins=50, alpha=0.7, color='blue')
        axes[0].set_xlabel("Latent Value")
        axes[0].set_ylabel("Frequency")
        axes[0].set_title("Distribution of Latent Values")
        axes[0].grid(True, alpha=0.3)
        
        # PCA visualization of latents
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        latents_2d = pca.fit_transform(latents.squeeze())
        
        axes[1].scatter(latents_2d[:, 0], latents_2d[:, 1], alpha=0.6, s=100)
        for i, (x, y) in enumerate(latents_2d):
            axes[1].annotate(f"V{i}", (x, y), fontsize=8)
        axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
        axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
        axes[1].set_title("PCA of Latent Representations")
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(rec_path / "latent_analysis.png", dpi=150, bbox_inches='tight')
        print(f"\nSaved latent analysis to {rec_path / 'latent_analysis.png'}")
        plt.show()
        
    # Display reconstruction statistics
    print("\n=== Reconstruction Statistics ===")
    if pcd is not None:
        print(f"Point Cloud:")
        print(f"  Points: {len(pcd.points)}")
        bounds = pcd.get_axis_aligned_bounding_box()
        extent = bounds.get_extent()
        print(f"  Bounding box: [{extent[0]:.3f}, {extent[1]:.3f}, {extent[2]:.3f}]")
        
    if mesh is not None:
        print(f"Mesh:")
        print(f"  Vertices: {len(mesh.vertices)}")
        print(f"  Faces: {len(mesh.triangles)}")
        print(f"  Surface area: {mesh.get_surface_area():.4f}")
        print(f"  Volume: {mesh.get_volume():.4f}")
        
    print("==================================")


def main():
    parser = argparse.ArgumentParser(description="Visualize 3D reconstruction results")
    parser.add_argument(
        '--input',
        type=str,
        default='outputs/reconstruction',
        help='Directory containing reconstruction files'
    )
    
    args = parser.parse_args()
    
    visualize_reconstruction(args.input)


if __name__ == "__main__":
    main()