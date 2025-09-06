"""
Spectral processing utilities for HSI data
"""

import numpy as np
from sklearn.decomposition import PCA
from typing import Optional, Tuple
import logging


class SpectralProcessor:
    """
    Process hyperspectral data with PCA compression and normalization
    """
    
    def __init__(self, num_components: int = 32):
        self.num_components = num_components
        self.pca = PCA(n_components=num_components)
        self.fitted = False
        self.logger = logging.getLogger(__name__)
        
    def fit(self, data: np.ndarray) -> 'SpectralProcessor':
        """
        Fit PCA on spectral data
        
        Args:
            data: HSI data [H, W, Bands]
            
        Returns:
            Self for chaining
        """
        # Reshape to [pixels, bands]
        H, W, B = data.shape
        data_flat = data.reshape(-1, B)
        
        # Fit PCA
        self.pca.fit(data_flat)
        self.fitted = True
        
        self.logger.info(f"PCA fitted: {B} bands -> {self.num_components} components")
        self.logger.info(f"Explained variance: {self.pca.explained_variance_ratio_.sum():.2%}")
        
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Transform HSI data using fitted PCA
        
        Args:
            data: HSI data [H, W, Bands]
            
        Returns:
            Compressed data [H, W, Components]
        """
        if not self.fitted:
            raise ValueError("PCA not fitted. Call fit() first.")
        
        H, W, B = data.shape
        data_flat = data.reshape(-1, B)
        
        # Transform
        compressed = self.pca.transform(data_flat)
        
        # Reshape back
        return compressed.reshape(H, W, self.num_components)
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            data: HSI data [H, W, Bands]
            
        Returns:
            Compressed data [H, W, Components]
        """
        return self.fit(data).transform(data)
    
    def inverse_transform(self, compressed: np.ndarray) -> np.ndarray:
        """
        Reconstruct HSI data from compressed representation
        
        Args:
            compressed: Compressed data [H, W, Components]
            
        Returns:
            Reconstructed HSI data [H, W, Bands]
        """
        if not self.fitted:
            raise ValueError("PCA not fitted.")
        
        H, W, C = compressed.shape
        compressed_flat = compressed.reshape(-1, C)
        
        # Inverse transform
        reconstructed = self.pca.inverse_transform(compressed_flat)
        
        # Reshape back
        return reconstructed.reshape(H, W, -1)
    
    def normalize(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalize data to zero mean and unit variance
        
        Args:
            data: Input data
            
        Returns:
            Normalized data, mean, std
        """
        mean = data.mean(axis=(0, 1), keepdims=True)
        std = data.std(axis=(0, 1), keepdims=True) + 1e-8
        normalized = (data - mean) / std
        return normalized, mean, std
    
    def denormalize(
        self,
        normalized: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray
    ) -> np.ndarray:
        """
        Denormalize data
        
        Args:
            normalized: Normalized data
            mean: Mean values
            std: Standard deviation values
            
        Returns:
            Denormalized data
        """
        return normalized * std + mean


class SpectralAngleMapper:
    """
    Compute Spectral Angle Mapper (SAM) for spectral similarity
    """
    
    @staticmethod
    def compute_angle(spectrum1: np.ndarray, spectrum2: np.ndarray) -> float:
        """
        Compute spectral angle between two spectra
        
        Args:
            spectrum1: First spectrum
            spectrum2: Second spectrum
            
        Returns:
            Spectral angle in radians
        """
        # Normalize spectra
        norm1 = np.linalg.norm(spectrum1)
        norm2 = np.linalg.norm(spectrum2)
        
        if norm1 == 0 or norm2 == 0:
            return np.pi / 2  # 90 degrees for zero vectors
        
        # Compute cosine similarity
        cos_angle = np.dot(spectrum1, spectrum2) / (norm1 * norm2)
        
        # Clip to avoid numerical errors
        cos_angle = np.clip(cos_angle, -1, 1)
        
        # Return angle in radians
        return np.arccos(cos_angle)
    
    @staticmethod
    def compute_sam_loss(pred: np.ndarray, target: np.ndarray) -> float:
        """
        Compute mean SAM loss for a batch of spectra
        
        Args:
            pred: Predicted spectra [N, Bands]
            target: Target spectra [N, Bands]
            
        Returns:
            Mean spectral angle
        """
        angles = []
        for i in range(pred.shape[0]):
            angle = SpectralAngleMapper.compute_angle(pred[i], target[i])
            angles.append(angle)
        
        return np.mean(angles)