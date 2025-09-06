#!/bin/bash
# Setup script for running HSI 3D reconstruction on remote GPU server

echo "========================================"
echo "HSI 3D Reconstruction - GPU Setup Script"
echo "========================================"

# Check if running on remote server
if [ "$USER" == "archita" ]; then
    echo "✓ Detected remote GPU server (user: archita)"
else
    echo "⚠ Warning: This script is optimized for archita@domino"
fi

# Step 1: Create project directory if needed
if [ ! -d "$HOME/HSI3D" ]; then
    echo "Creating HSI3D directory..."
    mkdir -p $HOME/HSI3D
fi

cd $HOME/HSI3D

# Step 2: Check Python version
echo -e "\n[1/7] Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo "✓ Python found: $PYTHON_VERSION"
else
    echo "✗ Python3 not found. Please install Python 3.8+"
    exit 1
fi

# Step 3: Check CUDA availability
echo -e "\n[2/7] Checking CUDA installation..."
if command -v nvidia-smi &> /dev/null; then
    echo "✓ NVIDIA GPU detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "⚠ nvidia-smi not found. GPU may not be available."
fi

# Step 4: Create virtual environment
echo -e "\n[3/7] Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate

# Step 5: Upgrade pip
echo -e "\n[4/7] Upgrading pip..."
pip install --upgrade pip wheel setuptools -q

# Step 6: Install PyTorch with CUDA support
echo -e "\n[5/7] Installing PyTorch with CUDA support..."
# Detect CUDA version and install appropriate PyTorch
if nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d. -f1,2)
    echo "Detected CUDA version: $CUDA_VERSION"
    
    if [[ "$CUDA_VERSION" == "11."* ]]; then
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    elif [[ "$CUDA_VERSION" == "12."* ]]; then
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    else
        pip install torch torchvision
    fi
else
    echo "Installing CPU-only PyTorch"
    pip install torch torchvision
fi

# Step 7: Install project dependencies
echo -e "\n[6/7] Installing project dependencies..."
cat > requirements_gpu.txt << 'EOF'
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=1.0.0
opencv-python>=4.5.0
Pillow>=9.0.0
tqdm>=4.62.0
matplotlib>=3.5.0
tensorboard>=2.8.0
PyYAML>=6.0
open3d>=0.15.0
trimesh>=3.10.0
h5py>=3.6.0
EOF

pip install -r requirements_gpu.txt

# Step 8: Verify installation
echo -e "\n[7/7] Verifying installation..."
python3 -c "
import torch
import numpy as np
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA device count:', torch.cuda.device_count())
    print('Current device:', torch.cuda.get_device_name(0))
    print('Memory allocated:', torch.cuda.memory_allocated(0) / 1024**3, 'GB')
    print('Memory available:', torch.cuda.get_device_properties(0).total_memory / 1024**3, 'GB')
"

echo -e "\n========================================"
echo "Setup complete! GPU environment is ready."
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Copy the project files to $HOME/HSI3D/"
echo "2. Copy your HSI data to $HOME/HSI3D/sample_data/"
echo "3. Run: source venv/bin/activate"
echo "4. Run: python train_hsi_gaussian.py --config configs/gpu_config.yaml"
echo ""
echo "For inference with GPU:"
echo "  python inference_3d_advanced.py --data sample_data --output outputs/gpu_3d --device cuda"
echo ""
echo "For high-resolution with GPU:"
echo "  python inference_3d_advanced.py --data sample_data --output outputs/gpu_highres --high-resolution --use-diffusion --device cuda"