# HSI-Gaussian: Hyperspectral Imaging 3D Reconstruction

Adaptation of GaussianAnything for 3D reconstruction from hyperspectral imaging (HSI) data with 120 spectral channels.

## Overview

This project adapts the GaussianAnything model to work with hyperspectral imaging data for 3D reconstruction. The system handles 120 spectral channels (400-1000nm) and implements specialized processing for HSI data including spectral compression, multi-view pose estimation, and spectral-aware 3D Gaussian splatting.

## Features

- **ENVI Format Support**: Native loading of HSI data in ENVI format
- **Spectral Processing**: PCA, attention-based compression, and spectral normalization
- **Multi-view HSI**: Support for multiple viewing angles with pose estimation
- **HSI-VAE**: Modified VAE architecture for 120-channel input
- **Spectral Fidelity**: Spectral angle mapper loss for maintaining spectral accuracy
- **HLOC/SuperGlue Integration**: Robust pose estimation for HSI images

## Project Structure

```
hsi_gaussian/
├── core/               # Core functionality
├── data/               # Data loading and dataset classes
│   ├── envi_loader.py  # ENVI format HSI loader
│   └── hsi_dataset.py  # Multi-view HSI dataset
├── models/             # Model architectures
│   └── hsi_vae.py      # HSI-adapted VAE
├── utils/              # Utilities
│   ├── spectral_ops.py # Spectral processing operations
│   └── pose_estimation.py # Camera pose estimation
├── configs/            # Configuration files
│   └── base_config.yaml # Training configuration
├── scripts/            # Helper scripts
├── tests/              # Test files
└── outputs/            # Output directory
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.6+ (for GPU support)
- 32GB+ GPU memory recommended

### Setup

1. Clone the repository:
```bash
git clone <repository>
cd hsi_gaussian_3d
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. (Optional) Install HLOC for better pose estimation:
```bash
pip install git+https://github.com/cvg/Hierarchical-Localization.git
```

## Data Preparation

### Expected Data Format

The system expects HSI data in ENVI format with the following structure:
```
sample_data/
├── 0degree_001/
│   ├── 0degree_raw      # Raw data file
│   └── 0degree_raw.hdr  # ENVI header
├── 8degree_001/
│   ├── 8degree_raw
│   └── 8degree_raw.hdr
└── ...
```

### Data Specifications
- **Spectral Channels**: 120 bands
- **Wavelength Range**: 400-1000nm
- **Spatial Resolution**: 332×324 pixels
- **Viewing Angles**: 15 positions (0° to 104°)

## Usage

### Training

1. Configure training parameters in `hsi_gaussian/configs/base_config.yaml`

2. Run training:
```bash
python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml
```

3. Resume training from checkpoint:
```bash
python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml --resume checkpoints/best_model.pt
```

### Testing

Run the comprehensive test suite:
```bash
python tests/test_hsi_system.py
```

## Repository Structure

```
hsi_gaussian/           # Core package (data, models, utils, configs)
tests/                  # Test suite
docs/                   # Documentation (see docs/PIPELINE_GUIDE.md)
examples/               # Advanced/optional scripts
scripts/remote/         # Deployment helpers (moved from sh_scripts)
run_pipeline.py         # End-to-end: train → 2D viz → 3D recon
train_hsi_gaussian.py   # Training CLI (top-level)
inference_3d.py         # 3D reconstruction CLI (top-level)
visualize_3d.py         # Viewer for saved 3D outputs
requirements.txt        # Dependencies
.gitignore              # Ignores logs/outputs/checkpoints, etc.
```

For a complete workflow, see:
- `docs/PIPELINE_GUIDE.md`

### Inference

```python
from hsi_gaussian.data.envi_loader import ENVILoader
from hsi_gaussian.models.hsi_vae import HSIVAE
from hsi_gaussian.utils.spectral_ops import SpectralProcessor

# Load HSI data
loader = ENVILoader("path/to/data.hdr")
hsi_data = loader.load_data()

# Process spectral data
processor = SpectralProcessor(num_bands=120, selection_method="pca", num_selected=32)
processed_data, selected_bands = processor.process(hsi_data)

# Load trained model
model = HSIVAE(in_channels=120, latent_dim=512)
model.load_state_dict(torch.load("checkpoints/best_model.pt"))

# Generate 3D reconstruction
# ... (integration with GaussianAnything diffusion pipeline)
```

## Configuration

Key configuration parameters in `base_config.yaml`:

- **Data Settings**:
  - `band_selection.method`: Band selection strategy (pca/uniform/wavelength)
  - `band_selection.num_selected`: Number of bands to select
  - `preprocessing.normalization`: Normalization method

- **Model Settings**:
  - `vae.latent_dim`: Latent space dimension
  - `vae.spectral_compression`: Compressed spectral dimension
  - `vae.beta`: Beta-VAE weight

- **Training Settings**:
  - `batch_size`: Batch size for training
  - `learning_rate`: Initial learning rate
  - `loss_weights`: Weights for different loss components

## Key Components

### 1. ENVI Data Loader
- Handles BSQ/BIL/BIP interleave formats
- Efficient band-wise loading
- Automatic RGB proxy generation

### 2. Spectral Processor
- PCA-based dimensionality reduction
- Attention-based band selection
- Multiple normalization methods

### 3. HSI-VAE
- Spectral compression module (120→32 channels)
- Spectral attention mechanism
- Spectral angle mapper loss

### 4. Pose Estimation
- HLOC/SuperGlue integration
- HSI-to-RGB proxy for feature matching
- Bundle adjustment support

## Performance Considerations

### Memory Optimization
- Gradient checkpointing enabled by default
- Mixed precision training support
- Efficient band-wise data loading

### Recommended Hardware
- **GPU**: NVIDIA A100 (80GB) or V100 (32GB)
- **RAM**: 64GB+
- **Storage**: 500GB+ for processed data

## Testing

The test suite covers:
- ENVI data loading
- Spectral operations
- VAE forward/backward passes
- Dataset functionality
- Pose estimation
- Integration tests

Run specific test categories:
```bash
python -m unittest test_hsi_system.TestENVILoader
python -m unittest test_hsi_system.TestHSIVAE
```

## Troubleshooting

### Common Issues

1. **Memory Errors**:
   - Reduce batch size in config
   - Enable gradient checkpointing
   - Use PCA with fewer components

2. **Pose Estimation Failures**:
   - Ensure sufficient feature matches
   - Adjust RANSAC threshold
   - Try different feature extractors

3. **Poor Spectral Reconstruction**:
   - Increase spectral loss weight
   - Use more PCA components
   - Check data normalization

## Citation

If you use this code, please cite:

```bibtex
@article{hsi-gaussian2025,
  title={HSI-Gaussian: Hyperspectral Imaging 3D Reconstruction},
  author={Your Name},
  year={2025}
}
```

## Acknowledgments

- GaussianAnything team for the base architecture
- HS-NeRF authors for HSI processing insights
- HLOC team for robust pose estimation tools

## License

This project is licensed under the MIT License.

## Contact

For questions or issues, please open a GitHub issue or contact the maintainers.


# THIS CODE NEW BY CODEX


How to run locally

Activate env: .venv\Scripts\activate
Run quickstart example: python examples/quickstart.py
Outputs

Image: quickstart_visualization.png:1
Console: Completed all steps (load HSI, spectral PCA, VAE forward, pose estimation, visualization) on CPU.
Notable changes

hsi_gaussian/init.py:1 updated to only export existing subpackages (data, models, utils, pose_estimation) to avoid ModuleNotFoundError.
If you want, I can:

Run the full test suite with python test_hsi_system.py
Kick off training via python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml
Package this into a simple make.bat/PowerShell script for one‑command setup and run.
