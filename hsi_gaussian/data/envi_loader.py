"""
ENVI Format HSI Data Loader
Handles loading and parsing of hyperspectral imaging data in ENVI format
"""

import numpy as np
import struct
from pathlib import Path
from typing import Dict, Tuple, Optional, List
import warnings
from dataclasses import dataclass


@dataclass
class ENVIHeader:
    """ENVI header data structure"""
    description: str = ""
    samples: int = 0  # width
    lines: int = 0    # height  
    bands: int = 0    # spectral channels
    wavelength: List[float] = None
    data_type: int = 4  # 4 = float32
    interleave: str = "bsq"  # band sequential
    byte_order: int = 0  # 0 = little endian
    header_offset: int = 0
    
    def __post_init__(self):
        if self.wavelength is None:
            self.wavelength = []


class ENVILoader:
    """
    ENVI format hyperspectral image loader
    Supports BSQ, BIL, BIP interleave formats
    """
    
    # ENVI data type mappings
    DTYPE_MAP = {
        1: np.uint8,
        2: np.int16,
        3: np.int32,
        4: np.float32,
        5: np.float64,
        12: np.uint16,
        13: np.uint32,
        14: np.int64,
        15: np.uint64
    }
    
    def __init__(self, hdr_path: str):
        """
        Initialize ENVI loader with header file
        
        Args:
            hdr_path: Path to .hdr file
        """
        self.hdr_path = Path(hdr_path)
        self.data_path = self.hdr_path.with_suffix('')  # Remove .hdr extension
        
        if not self.hdr_path.exists():
            raise FileNotFoundError(f"Header file not found: {self.hdr_path}")
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
            
        self.header = self._parse_header()
        self._validate_header()
        
    def _parse_header(self) -> ENVIHeader:
        """Parse ENVI header file"""
        header = ENVIHeader()
        
        with open(self.hdr_path, 'r') as f:
            lines = f.readlines()
            
        # Check if it's an ENVI header
        if 'ENVI' not in lines[0]:
            raise ValueError(f"Not a valid ENVI header file: {self.hdr_path}")
            
        # Parse header fields
        i = 1
        while i < len(lines):
            line = lines[i].strip()
            
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                
                # Handle multiline values (enclosed in {})
                if value.startswith('{'):
                    if not value.endswith('}'):
                        # Multiline value
                        i += 1
                        while i < len(lines) and not lines[i].strip().endswith('}'):
                            value += ' ' + lines[i].strip()
                            i += 1
                        if i < len(lines):
                            value += ' ' + lines[i].strip()
                    # Remove braces and parse
                    value = value[1:-1].strip()
                
                # Set header attributes
                if key == 'description':
                    header.description = value
                elif key == 'samples':
                    header.samples = int(value)
                elif key == 'lines':
                    header.lines = int(value)
                elif key == 'bands':
                    header.bands = int(value)
                elif key == 'data type':
                    header.data_type = int(value)
                elif key == 'interleave':
                    header.interleave = value.lower()
                elif key == 'byte order':
                    header.byte_order = int(value)
                elif key == 'header offset':
                    header.header_offset = int(value)
                elif key == 'wavelength':
                    # Parse wavelength array
                    wavelengths = value.split(',')
                    header.wavelength = [float(w.strip()) for w in wavelengths]
                    
            i += 1
            
        return header
    
    def _validate_header(self):
        """Validate header parameters"""
        if self.header.samples <= 0 or self.header.lines <= 0 or self.header.bands <= 0:
            raise ValueError(f"Invalid dimensions: {self.header.samples}x{self.header.lines}x{self.header.bands}")
            
        if self.header.data_type not in self.DTYPE_MAP:
            raise ValueError(f"Unsupported data type: {self.header.data_type}")
            
        if self.header.interleave not in ['bsq', 'bil', 'bip']:
            raise ValueError(f"Unsupported interleave format: {self.header.interleave}")
            
        if len(self.header.wavelength) > 0 and len(self.header.wavelength) != self.header.bands:
            warnings.warn(f"Wavelength array size ({len(self.header.wavelength)}) doesn't match band count ({self.header.bands})")
    
    def load_data(self, bands: Optional[List[int]] = None) -> np.ndarray:
        """
        Load hyperspectral data cube
        
        Args:
            bands: Optional list of band indices to load (None = load all)
            
        Returns:
            np.ndarray: Data cube in shape (height, width, bands)
        """
        dtype = self.DTYPE_MAP[self.header.data_type]
        
        # Calculate expected file size
        expected_size = (self.header.samples * self.header.lines * self.header.bands * 
                        np.dtype(dtype).itemsize + self.header.header_offset)
        actual_size = self.data_path.stat().st_size
        
        if actual_size != expected_size:
            warnings.warn(f"File size mismatch. Expected: {expected_size}, Actual: {actual_size}")
        
        # Read raw data
        with open(self.data_path, 'rb') as f:
            # Skip header offset
            f.seek(self.header.header_offset)
            
            # Read all data
            raw_data = np.fromfile(f, dtype=dtype)
            
        # Reshape based on interleave format
        if self.header.interleave == 'bsq':
            # Band Sequential: (bands, lines, samples)
            data = raw_data.reshape((self.header.bands, self.header.lines, self.header.samples))
            # Transpose to (lines, samples, bands)
            data = np.transpose(data, (1, 2, 0))
            
        elif self.header.interleave == 'bil':
            # Band Interleaved by Line: (lines, bands, samples)
            data = raw_data.reshape((self.header.lines, self.header.bands, self.header.samples))
            # Transpose to (lines, samples, bands)
            data = np.transpose(data, (0, 2, 1))
            
        elif self.header.interleave == 'bip':
            # Band Interleaved by Pixel: (lines, samples, bands)
            data = raw_data.reshape((self.header.lines, self.header.samples, self.header.bands))
            
        # Select specific bands if requested
        if bands is not None:
            data = data[:, :, bands]
            
        return data
    
    def load_band(self, band_idx: int) -> np.ndarray:
        """
        Load a single band efficiently
        
        Args:
            band_idx: Band index to load
            
        Returns:
            np.ndarray: 2D array (height, width)
        """
        if band_idx < 0 or band_idx >= self.header.bands:
            raise ValueError(f"Band index {band_idx} out of range [0, {self.header.bands})")
            
        dtype = self.DTYPE_MAP[self.header.data_type]
        
        with open(self.data_path, 'rb') as f:
            f.seek(self.header.header_offset)
            
            if self.header.interleave == 'bsq':
                # Jump to specific band
                band_size = self.header.lines * self.header.samples
                f.seek(band_idx * band_size * np.dtype(dtype).itemsize, 1)
                band_data = np.fromfile(f, dtype=dtype, count=band_size)
                return band_data.reshape((self.header.lines, self.header.samples))
                
            else:
                # For BIL and BIP, need to read selectively
                # Less efficient, but works
                return self.load_data([band_idx])[:, :, 0]
    
    def get_wavelength(self, band_idx: int) -> float:
        """Get wavelength for specific band"""
        if 0 <= band_idx < len(self.header.wavelength):
            return self.header.wavelength[band_idx]
        return None
    
    def get_rgb_bands(self) -> Tuple[int, int, int]:
        """
        Get band indices closest to RGB wavelengths
        Red: ~630nm, Green: ~530nm, Blue: ~460nm
        """
        if not self.header.wavelength:
            # Default to evenly spaced bands if no wavelength info
            b = self.header.bands // 4
            return (b, self.header.bands // 2, 3 * b)
            
        wavelengths = np.array(self.header.wavelength)
        
        # Find closest bands to RGB wavelengths
        r_idx = np.argmin(np.abs(wavelengths - 630))
        g_idx = np.argmin(np.abs(wavelengths - 530))
        b_idx = np.argmin(np.abs(wavelengths - 460))
        
        return (r_idx, g_idx, b_idx)
    
    def to_rgb(self, data: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Convert hyperspectral data to RGB representation
        
        Args:
            data: Optional pre-loaded data cube
            
        Returns:
            np.ndarray: RGB image (height, width, 3)
        """
        if data is None:
            r_idx, g_idx, b_idx = self.get_rgb_bands()
            rgb_data = self.load_data([r_idx, g_idx, b_idx])
        else:
            r_idx, g_idx, b_idx = self.get_rgb_bands()
            rgb_data = data[:, :, [r_idx, g_idx, b_idx]]
            
        # Normalize to [0, 1]
        rgb_data = (rgb_data - rgb_data.min()) / (rgb_data.max() - rgb_data.min() + 1e-8)
        
        return rgb_data
    
    def __repr__(self) -> str:
        return (f"ENVILoader({self.hdr_path.name})\n"
                f"  Shape: {self.header.lines}×{self.header.samples}×{self.header.bands}\n"
                f"  Wavelength: {self.header.wavelength[0]:.1f}-{self.header.wavelength[-1]:.1f}nm\n"
                f"  Interleave: {self.header.interleave.upper()}")


def load_hsi_cube(hdr_path: str, bands: Optional[List[int]] = None) -> Tuple[np.ndarray, ENVIHeader]:
    """
    Convenience function to load HSI data cube
    
    Args:
        hdr_path: Path to ENVI header file
        bands: Optional list of band indices to load
        
    Returns:
        Tuple of (data_cube, header)
    """
    loader = ENVILoader(hdr_path)
    data = loader.load_data(bands)
    return data, loader.header