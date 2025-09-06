"""
Multi-view HSI Dataset for 3D Reconstruction
Handles loading and preprocessing of multi-view hyperspectral images
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
import pickle
from dataclasses import dataclass
import warnings

from .envi_loader import ENVILoader, ENVIHeader
from ..utils.spectral_ops import SpectralProcessor


@dataclass
class CameraParameters:
    """Camera intrinsic and extrinsic parameters"""
    # Intrinsics
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    
    # Extrinsics
    R: np.ndarray  # 3x3 rotation matrix
    t: np.ndarray  # 3x1 translation vector
    
    @property
    def K(self) -> np.ndarray:
        """Get intrinsic matrix"""
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ])
    
    @property
    def P(self) -> np.ndarray:
        """Get projection matrix"""
        Rt = np.hstack([self.R, self.t.reshape(-1, 1)])
        return self.K @ Rt
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            'fx': self.fx, 'fy': self.fy,
            'cx': self.cx, 'cy': self.cy,
            'width': self.width, 'height': self.height,
            'R': self.R.tolist(), 't': self.t.tolist()
        }
    
    @classmethod
    def from_dict(cls, data: dict):
        """Create from dictionary"""
        return cls(
            fx=data['fx'], fy=data['fy'],
            cx=data['cx'], cy=data['cy'],
            width=data['width'], height=data['height'],
            R=np.array(data['R']), t=np.array(data['t'])
        )


class HSIMultiViewDataset(Dataset):
    """
    Multi-view hyperspectral imaging dataset for 3D reconstruction
    """
    
    def __init__(
        self,
        data_root: str,
        scene_list: Optional[List[str]] = None,
        num_bands: int = 120,
        band_selection: str = "all",  # "all", "pca", "uniform", "wavelength"
        num_selected_bands: int = 32,
        spectral_norm: str = "minmax",  # "minmax", "znorm", "percentile"
        augment: bool = False,
        cache_data: bool = False,
        camera_params_file: Optional[str] = None
    ):
        """
        Initialize HSI multi-view dataset
        
        Args:
            data_root: Root directory containing HSI data
            scene_list: List of scene names to load (None = load all)
            num_bands: Total number of spectral bands
            band_selection: Band selection strategy
            num_selected_bands: Number of bands to select (if not "all")
            spectral_norm: Spectral normalization method
            augment: Whether to apply data augmentation
            cache_data: Whether to cache loaded data in memory
            camera_params_file: Path to camera parameters JSON/pickle file
        """
        self.data_root = Path(data_root)
        self.num_bands = num_bands
        self.band_selection = band_selection
        self.num_selected_bands = num_selected_bands
        self.spectral_norm = spectral_norm
        self.augment = augment
        self.cache_data = cache_data
        
        # Initialize spectral processor
        self.spectral_processor = SpectralProcessor(
            num_bands=num_bands,
            selection_method=band_selection,
            num_selected=num_selected_bands,
            norm_method=spectral_norm
        )
        
        # Load scene list
        self.scenes = self._load_scene_list(scene_list)
        
        # Load camera parameters if provided
        self.camera_params = self._load_camera_params(camera_params_file)
        
        # Build dataset index
        self.data_index = self._build_index()
        
        # Cache for loaded data
        self.cache = {} if cache_data else None
        
    def _load_scene_list(self, scene_list: Optional[List[str]]) -> List[str]:
        """Load list of scenes to process"""
        if scene_list is not None:
            return scene_list
            
        # Auto-detect scenes from directory structure
        scenes = []
        
        # First check if we have view directories directly (like sample_data)
        view_dirs = [d for d in self.data_root.iterdir() 
                    if d.is_dir() and 'degree' in d.name]
        
        if view_dirs:
            # We have direct view directories, no scene subdirectories
            # Return empty list to signal alternative structure
            return []
            
        # Otherwise look for scene directories
        for scene_dir in self.data_root.iterdir():
            if scene_dir.is_dir():
                # Check if it contains view subdirectories with HSI data
                sub_dirs = list(scene_dir.iterdir())
                for sub_dir in sub_dirs:
                    if sub_dir.is_dir():
                        hdr_files = list(sub_dir.glob("*.hdr"))
                        if hdr_files:
                            scenes.append(scene_dir.name)
                            break
                    
        return sorted(scenes)
    
    def _load_camera_params(self, params_file: Optional[str]) -> Optional[Dict]:
        """Load camera parameters from file"""
        if params_file is None:
            return None
            
        params_path = Path(params_file)
        if not params_path.exists():
            warnings.warn(f"Camera parameters file not found: {params_file}")
            return None
            
        if params_path.suffix == '.json':
            with open(params_path, 'r') as f:
                data = json.load(f)
        elif params_path.suffix == '.pkl':
            with open(params_path, 'rb') as f:
                data = pickle.load(f)
        else:
            raise ValueError(f"Unsupported camera params format: {params_path.suffix}")
            
        # Convert to CameraParameters objects
        camera_params = {}
        for key, value in data.items():
            if isinstance(value, dict):
                camera_params[key] = CameraParameters.from_dict(value)
            else:
                camera_params[key] = value
                
        return camera_params
    
    def _build_index(self) -> List[Dict]:
        """Build dataset index mapping"""
        index = []
        
        # Check if we have scene directories or direct view directories
        if self.scenes:
            # Standard structure: data_root/scene/view/
            for scene in self.scenes:
                scene_dir = self.data_root / scene
                
                # Find all view directories (e.g., "0degree_001", "8degree_001", etc.)
                view_dirs = sorted([d for d in scene_dir.iterdir() if d.is_dir()])
                
                for view_dir in view_dirs:
                    # Find HDR file in view directory
                    hdr_files = list(view_dir.glob("*.hdr"))
                    if not hdr_files:
                        continue
                        
                    hdr_file = hdr_files[0]  # Assume one HDR per view
                    
                    # Extract view angle from directory name
                    view_name = view_dir.name
                    angle = self._extract_angle(view_name)
                    
                    index.append({
                        'scene': scene,
                        'view': view_name,
                        'angle': angle,
                        'hdr_path': str(hdr_file),
                        'data_path': str(hdr_file.with_suffix(''))
                    })
        else:
            # Alternative structure: data_root/view/ (all views in one directory)
            # This is what sample_data has
            view_dirs = sorted([d for d in self.data_root.iterdir() 
                              if d.is_dir() and 'degree' in d.name])
            
            for view_dir in view_dirs:
                # Find HDR file in view directory
                hdr_files = list(view_dir.glob("*.hdr"))
                if not hdr_files:
                    continue
                    
                hdr_file = hdr_files[0]  # Assume one HDR per view
                
                # Extract view angle from directory name
                view_name = view_dir.name
                angle = self._extract_angle(view_name)
                
                index.append({
                    'scene': 'default',  # Use default scene name
                    'view': view_name,
                    'angle': angle,
                    'hdr_path': str(hdr_file),
                    'data_path': str(hdr_file.with_suffix(''))
                })
                
        return index
    
    def _extract_angle(self, view_name: str) -> float:
        """Extract viewing angle from view directory name"""
        # Expected format: "Xdegree_YYY" where X is angle
        try:
            angle_str = view_name.split('degree')[0]
            return float(angle_str)
        except:
            warnings.warn(f"Could not extract angle from {view_name}")
            return 0.0
    
    def _load_hsi_data(self, idx: int) -> np.ndarray:
        """Load HSI data for given index"""
        if self.cache is not None and idx in self.cache:
            return self.cache[idx]
            
        item = self.data_index[idx]
        
        # Load HSI data using ENVI loader
        loader = ENVILoader(item['hdr_path'])
        data = loader.load_data()
        
        # Cache if enabled
        if self.cache is not None:
            self.cache[idx] = data
            
        return data
    
    def __len__(self) -> int:
        return len(self.data_index)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get dataset item
        
        Returns:
            Dictionary containing:
                - 'hsi': Hyperspectral data tensor (C, H, W)
                - 'scene': Scene name
                - 'view': View name
                - 'angle': Viewing angle
                - 'wavelengths': Wavelength array (if available)
                - 'camera': Camera parameters (if available)
        """
        item = self.data_index[idx]
        
        # Load HSI data
        hsi_data = self._load_hsi_data(idx)  # Shape: (H, W, C)
        
        # Apply spectral processing
        processed_hsi, selected_bands = self.spectral_processor.process(hsi_data)
        
        # Convert to tensor and rearrange to (C, H, W)
        hsi_tensor = torch.from_numpy(processed_hsi).float()
        hsi_tensor = hsi_tensor.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        
        # Prepare output dictionary
        output = {
            'hsi': hsi_tensor,
            'scene': item['scene'],
            'view': item['view'],
            'angle': torch.tensor(item['angle'], dtype=torch.float32),  # Convert to tensor
            'selected_bands': torch.tensor(selected_bands) if selected_bands is not None else torch.arange(hsi_tensor.shape[0])
        }
        
        # Add wavelengths if available
        loader = ENVILoader(item['hdr_path'])
        if loader.header.wavelength:
            wavelengths = np.array(loader.header.wavelength)
            if selected_bands is not None:
                wavelengths = wavelengths[selected_bands]
            output['wavelengths'] = torch.from_numpy(wavelengths).float()
        
        # Add camera parameters if available
        if self.camera_params and item['view'] in self.camera_params:
            cam_params = self.camera_params[item['view']]
            output['camera'] = {
                'K': torch.from_numpy(cam_params.K).float(),
                'R': torch.from_numpy(cam_params.R).float(),
                't': torch.from_numpy(cam_params.t).float(),
                'P': torch.from_numpy(cam_params.P).float()
            }
        
        # Apply augmentation if enabled
        if self.augment:
            output = self._apply_augmentation(output)
            
        return output
    
    def _apply_augmentation(self, data: Dict) -> Dict:
        """Apply data augmentation"""
        # Implement spectral and spatial augmentations
        # For now, just return data as-is
        return data
    
    def get_scene_data(self, scene_name: str) -> List[Dict]:
        """Get all views for a specific scene"""
        scene_data = []
        for idx, item in enumerate(self.data_index):
            if item['scene'] == scene_name:
                scene_data.append(self[idx])
        return scene_data
    
    def get_view_pairs(self, scene_name: str, max_angle_diff: float = 30.0) -> List[Tuple[int, int]]:
        """
        Get pairs of views for stereo/multi-view processing
        
        Args:
            scene_name: Name of the scene
            max_angle_diff: Maximum angle difference for valid pairs
            
        Returns:
            List of (idx1, idx2) tuples
        """
        scene_indices = []
        for idx, item in enumerate(self.data_index):
            if item['scene'] == scene_name:
                scene_indices.append((idx, item['angle']))
                
        pairs = []
        for i in range(len(scene_indices)):
            for j in range(i + 1, len(scene_indices)):
                idx1, angle1 = scene_indices[i]
                idx2, angle2 = scene_indices[j]
                
                if abs(angle1 - angle2) <= max_angle_diff:
                    pairs.append((idx1, idx2))
                    
        return pairs
    
    def save_camera_params(self, output_path: str):
        """Save camera parameters to file"""
        if not self.camera_params:
            warnings.warn("No camera parameters to save")
            return
            
        output_path = Path(output_path)
        
        # Convert to serializable format
        save_data = {}
        for key, value in self.camera_params.items():
            if isinstance(value, CameraParameters):
                save_data[key] = value.to_dict()
            else:
                save_data[key] = value
                
        if output_path.suffix == '.json':
            with open(output_path, 'w') as f:
                json.dump(save_data, f, indent=2)
        elif output_path.suffix == '.pkl':
            with open(output_path, 'wb') as f:
                pickle.dump(save_data, f)
        else:
            raise ValueError(f"Unsupported format: {output_path.suffix}")


class HSIDataModule:
    """
    Data module for managing train/val/test splits
    """
    
    def __init__(
        self,
        data_root: str,
        batch_size: int = 1,
        num_workers: int = 4,
        train_split: float = 0.7,
        val_split: float = 0.15,
        **dataset_kwargs
    ):
        """
        Initialize data module
        
        Args:
            data_root: Root data directory
            batch_size: Batch size for dataloaders
            num_workers: Number of dataloader workers
            train_split: Training set proportion
            val_split: Validation set proportion
            **dataset_kwargs: Additional arguments for HSIMultiViewDataset
        """
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # Create full dataset
        full_dataset = HSIMultiViewDataset(data_root, **dataset_kwargs)
        
        # Split into train/val/test
        n_samples = len(full_dataset)
        n_train = int(n_samples * train_split)
        n_val = int(n_samples * val_split)
        n_test = n_samples - n_train - n_val
        
        # Random split
        indices = torch.randperm(n_samples).tolist()
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        # Create subset datasets
        self.train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
        self.val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
        self.test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
        
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )
    
    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True
        )