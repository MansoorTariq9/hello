"""
Spectral Operations and Preprocessing Utilities
Handles spectral band selection, compression, and normalization
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Tuple, Optional, List, Union
import warnings


class SpectralProcessor:
    """
    Comprehensive spectral data processor for HSI
    """
    
    def __init__(
        self,
        num_bands: int = 120,
        selection_method: str = "all",
        num_selected: int = 32,
        norm_method: str = "minmax",
        wavelengths: Optional[np.ndarray] = None
    ):
        """
        Initialize spectral processor
        
        Args:
            num_bands: Total number of spectral bands
            selection_method: Band selection method ("all", "pca", "uniform", "wavelength", "entropy")
            num_selected: Number of bands to select
            norm_method: Normalization method ("minmax", "znorm", "robust", "percentile")
            wavelengths: Optional wavelength array for wavelength-based selection
        """
        self.num_bands = num_bands
        self.selection_method = selection_method
        self.num_selected = min(num_selected, num_bands)
        self.norm_method = norm_method
        self.wavelengths = wavelengths
        
        # Initialize components
        self.pca = None
        self.scaler = None
        self.selected_bands = None
        self.fitted = False
        
    def fit(self, data: np.ndarray):
        """
        Fit processor to training data
        
        Args:
            data: HSI data array (N, H, W, C) or (H, W, C)
        """
        # Reshape data to (N_pixels, C)
        if data.ndim == 4:
            n, h, w, c = data.shape
            data_flat = data.reshape(-1, c)
        elif data.ndim == 3:
            h, w, c = data.shape
            data_flat = data.reshape(-1, c)
        else:
            raise ValueError(f"Invalid data shape: {data.shape}")
            
        # Fit normalization
        self._fit_normalization(data_flat)
        
        # Fit band selection
        self._fit_band_selection(data_flat)
        
        self.fitted = True
        
    def _fit_normalization(self, data: np.ndarray):
        """Fit normalization scaler"""
        if self.norm_method == "minmax":
            self.scaler = MinMaxScaler(feature_range=(0, 1))
        elif self.norm_method == "znorm":
            self.scaler = StandardScaler()
        elif self.norm_method == "robust":
            self.scaler = RobustScaler(quantile_range=(5, 95))
        elif self.norm_method == "percentile":
            # Custom percentile normalization
            self.percentiles = np.percentile(data, [2, 98], axis=0)
            return
        else:
            raise ValueError(f"Unknown normalization method: {self.norm_method}")
            
        self.scaler.fit(data)
        
    def _fit_band_selection(self, data: np.ndarray):
        """Fit band selection method"""
        if self.selection_method == "all":
            self.selected_bands = np.arange(self.num_bands)
            
        elif self.selection_method == "pca":
            # Fit PCA for dimensionality reduction
            self.pca = PCA(n_components=self.num_selected)
            self.pca.fit(data)
            # For PCA, we don't select specific bands but transform all
            self.selected_bands = None
            
        elif self.selection_method == "uniform":
            # Select uniformly spaced bands
            step = max(1, self.num_bands // self.num_selected)
            self.selected_bands = np.arange(0, self.num_bands, step)[:self.num_selected]
            
        elif self.selection_method == "wavelength":
            # Select bands based on important wavelengths
            self.selected_bands = self._select_wavelength_bands()
            
        elif self.selection_method == "entropy":
            # Select bands with highest entropy (information content)
            self.selected_bands = self._select_entropy_bands(data)
            
        elif self.selection_method == "correlation":
            # Select decorrelated bands
            self.selected_bands = self._select_decorrelated_bands(data)
            
        else:
            raise ValueError(f"Unknown selection method: {self.selection_method}")
            
    def _select_wavelength_bands(self) -> np.ndarray:
        """Select bands based on important wavelengths"""
        if self.wavelengths is None:
            warnings.warn("No wavelengths provided, using uniform selection")
            step = max(1, self.num_bands // self.num_selected)
            return np.arange(0, self.num_bands, step)[:self.num_selected]
            
        # Important wavelengths for various applications
        important_wavelengths = [
            450,  # Blue
            530,  # Green  
            630,  # Red
            700,  # Red edge
            760,  # NIR boundary
            850,  # NIR
            950,  # Water absorption
        ]
        
        selected = []
        for wl in important_wavelengths:
            idx = np.argmin(np.abs(self.wavelengths - wl))
            if idx not in selected:
                selected.append(idx)
                
        # Fill remaining with uniform sampling
        remaining = self.num_selected - len(selected)
        if remaining > 0:
            all_indices = np.arange(self.num_bands)
            mask = np.ones(self.num_bands, dtype=bool)
            mask[selected] = False
            available = all_indices[mask]
            
            step = max(1, len(available) // remaining)
            additional = available[::step][:remaining]
            selected.extend(additional.tolist())
            
        return np.array(sorted(selected[:self.num_selected]))
    
    def _select_entropy_bands(self, data: np.ndarray) -> np.ndarray:
        """Select bands with highest entropy"""
        from scipy.stats import entropy
        
        band_entropies = []
        for i in range(data.shape[1]):
            band_data = data[:, i]
            # Compute histogram
            hist, _ = np.histogram(band_data, bins=256)
            # Normalize to get probability distribution
            hist = hist / hist.sum()
            # Compute entropy
            band_entropies.append(entropy(hist + 1e-10))
            
        band_entropies = np.array(band_entropies)
        # Select bands with highest entropy
        selected = np.argsort(band_entropies)[-self.num_selected:]
        return np.sort(selected)
    
    def _select_decorrelated_bands(self, data: np.ndarray) -> np.ndarray:
        """Select decorrelated bands using correlation matrix"""
        # Compute correlation matrix
        corr_matrix = np.corrcoef(data.T)
        
        selected = [0]  # Start with first band
        
        while len(selected) < self.num_selected and len(selected) < self.num_bands:
            # Find band with minimum correlation to selected bands
            min_corr = float('inf')
            best_band = -1
            
            for i in range(self.num_bands):
                if i in selected:
                    continue
                    
                # Average correlation with selected bands
                avg_corr = np.mean([abs(corr_matrix[i, j]) for j in selected])
                
                if avg_corr < min_corr:
                    min_corr = avg_corr
                    best_band = i
                    
            if best_band >= 0:
                selected.append(best_band)
                
        return np.array(sorted(selected))
    
    def process(self, data: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Process HSI data (normalize and select bands)
        
        Args:
            data: HSI data array (H, W, C) or (N, H, W, C)
            
        Returns:
            Tuple of (processed_data, selected_band_indices)
        """
        # Auto-fit if not fitted
        if not self.fitted:
            self.fit(data)
            
        # Store original shape
        original_shape = data.shape
        
        # Reshape to (N_pixels, C)
        if data.ndim == 4:
            n, h, w, c = data.shape
            data_flat = data.reshape(-1, c)
            reshape_back = lambda x, c_new: x.reshape(n, h, w, c_new)
        elif data.ndim == 3:
            h, w, c = data.shape
            data_flat = data.reshape(-1, c)
            reshape_back = lambda x, c_new: x.reshape(h, w, c_new)
        else:
            raise ValueError(f"Invalid data shape: {data.shape}")
            
        # Apply normalization
        data_norm = self._normalize(data_flat)
        
        # Apply band selection
        data_selected, selected_bands = self._select_bands(data_norm)
        
        # Reshape back to original dimensions
        if data_selected is not None:
            data_processed = reshape_back(data_selected, data_selected.shape[1])
        else:
            data_processed = reshape_back(data_norm, data_norm.shape[1])
            
        return data_processed, selected_bands
    
    def _normalize(self, data: np.ndarray) -> np.ndarray:
        """Apply normalization"""
        if self.norm_method == "percentile":
            # Clip and scale using percentiles
            data_clipped = np.clip(data, self.percentiles[0], self.percentiles[1])
            data_norm = (data_clipped - self.percentiles[0]) / (self.percentiles[1] - self.percentiles[0] + 1e-8)
            return data_norm
        elif self.scaler is not None:
            return self.scaler.transform(data)
        else:
            return data
            
    def _select_bands(self, data: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Apply band selection"""
        if self.selection_method == "all":
            return data, self.selected_bands
            
        elif self.selection_method == "pca":
            if self.pca is not None:
                data_pca = self.pca.transform(data)
                return data_pca, None  # PCA doesn't select specific bands
            return data, None
            
        elif self.selected_bands is not None:
            return data[:, self.selected_bands], self.selected_bands
            
        return data, None
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform processed data back to original space
        
        Args:
            data: Processed data
            
        Returns:
            Data in original space
        """
        # Reshape to (N_pixels, C)
        original_shape = data.shape
        if data.ndim == 4:
            n, h, w, c = data.shape
            data_flat = data.reshape(-1, c)
        elif data.ndim == 3:
            h, w, c = data.shape
            data_flat = data.reshape(-1, c)
        else:
            data_flat = data
            
        # Inverse band selection (PCA only)
        if self.selection_method == "pca" and self.pca is not None:
            data_flat = self.pca.inverse_transform(data_flat)
            
        # Inverse normalization
        if self.norm_method == "percentile":
            data_flat = data_flat * (self.percentiles[1] - self.percentiles[0]) + self.percentiles[0]
        elif self.scaler is not None:
            data_flat = self.scaler.inverse_transform(data_flat)
            
        # Reshape back
        if data.ndim == 4:
            return data_flat.reshape(n, h, w, -1)
        elif data.ndim == 3:
            return data_flat.reshape(h, w, -1)
        else:
            return data_flat


class SpectralAugmentation:
    """
    Data augmentation specifically for hyperspectral images
    """
    
    def __init__(
        self,
        spectral_shift_range: float = 0.1,
        spectral_scale_range: Tuple[float, float] = (0.9, 1.1),
        band_dropout_prob: float = 0.1,
        band_dropout_max: int = 10,
        noise_std: float = 0.01
    ):
        """
        Initialize spectral augmentation
        
        Args:
            spectral_shift_range: Range for spectral shifting
            spectral_scale_range: Range for spectral scaling
            band_dropout_prob: Probability of band dropout
            band_dropout_max: Maximum number of bands to drop
            noise_std: Standard deviation for additive noise
        """
        self.spectral_shift_range = spectral_shift_range
        self.spectral_scale_range = spectral_scale_range
        self.band_dropout_prob = band_dropout_prob
        self.band_dropout_max = band_dropout_max
        self.noise_std = noise_std
        
    def __call__(self, data: np.ndarray) -> np.ndarray:
        """
        Apply augmentation to HSI data
        
        Args:
            data: HSI data (H, W, C) or (C, H, W)
            
        Returns:
            Augmented data
        """
        data = data.copy()
        
        # Spectral shift
        if np.random.random() < 0.5:
            shift = np.random.uniform(-self.spectral_shift_range, self.spectral_shift_range)
            data = data + shift
            
        # Spectral scale
        if np.random.random() < 0.5:
            scale = np.random.uniform(*self.spectral_scale_range)
            data = data * scale
            
        # Band dropout
        if np.random.random() < self.band_dropout_prob:
            n_bands = data.shape[-1] if data.ndim == 3 else data.shape[0]
            n_drop = min(np.random.randint(1, self.band_dropout_max + 1), n_bands // 4)
            drop_indices = np.random.choice(n_bands, n_drop, replace=False)
            
            if data.ndim == 3:  # (H, W, C)
                data[:, :, drop_indices] = 0
            else:  # (C, H, W)
                data[drop_indices] = 0
                
        # Additive noise
        if np.random.random() < 0.5:
            noise = np.random.normal(0, self.noise_std, data.shape)
            data = data + noise
            
        return np.clip(data, 0, 1)


def compute_spectral_angles(spec1: np.ndarray, spec2: np.ndarray) -> np.ndarray:
    """
    Compute spectral angle mapper (SAM) between two spectra
    
    Args:
        spec1: First spectrum or spectral cube
        spec2: Second spectrum or spectral cube
        
    Returns:
        Spectral angles in radians
    """
    # Normalize spectra
    norm1 = np.linalg.norm(spec1, axis=-1, keepdims=True)
    norm2 = np.linalg.norm(spec2, axis=-1, keepdims=True)
    
    spec1_norm = spec1 / (norm1 + 1e-8)
    spec2_norm = spec2 / (norm2 + 1e-8)
    
    # Compute dot product
    dot_product = np.sum(spec1_norm * spec2_norm, axis=-1)
    
    # Clip to avoid numerical errors
    dot_product = np.clip(dot_product, -1, 1)
    
    # Compute angle
    angles = np.arccos(dot_product)
    
    return angles


def spectral_unmixing(data: np.ndarray, n_endmembers: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Perform spectral unmixing using VCA (Vertex Component Analysis)
    
    Args:
        data: HSI data (H, W, C)
        n_endmembers: Number of endmembers to extract
        
    Returns:
        Tuple of (endmembers, abundances)
    """
    from sklearn.decomposition import NMF
    
    h, w, c = data.shape
    data_flat = data.reshape(-1, c)
    
    # Use NMF for simple unmixing (VCA would be more accurate but complex)
    nmf = NMF(n_components=n_endmembers, init='nndsvda', max_iter=500)
    abundances = nmf.fit_transform(data_flat)
    endmembers = nmf.components_
    
    # Reshape abundances
    abundances = abundances.reshape(h, w, n_endmembers)
    
    return endmembers, abundances