#!/bin/bash
# Deployment script for GPU server

echo "========================================"
echo "HSI 3D Reconstruction - GPU Deployment"
echo "========================================"

# Configuration
REMOTE_USER="archita"
REMOTE_HOST="domino"
REMOTE_DIR="~/HSI3D"
LOCAL_ARCHIVE="/home/dell/upwork/hsi_gaussian_3d.tar.gz"

# Step 1: Check if archive exists
if [ ! -f "$LOCAL_ARCHIVE" ]; then
    echo "Creating archive..."
    cd /home/dell/upwork
    tar -czf hsi_gaussian_3d.tar.gz \
        --exclude='hsi_gaussian_3d/venv' \
        --exclude='hsi_gaussian_3d/*.pt' \
        --exclude='hsi_gaussian_3d/outputs' \
        --exclude='hsi_gaussian_3d/logs' \
        --exclude='hsi_gaussian_3d/__pycache__' \
        --exclude='hsi_gaussian_3d/.git' \
        hsi_gaussian_3d/
fi

echo "Archive size: $(du -h $LOCAL_ARCHIVE | cut -f1)"

# Step 2: Transfer to GPU server
echo -e "\n[1/3] Transferring files to GPU server..."
echo "Target: $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/"

# Create remote directory
ssh $REMOTE_USER@$REMOTE_HOST "mkdir -p $REMOTE_DIR"

# Transfer archive
scp $LOCAL_ARCHIVE $REMOTE_USER@$REMOTE_HOST:$REMOTE_DIR/

# Step 3: Extract and setup on remote
echo -e "\n[2/3] Setting up on GPU server..."

ssh $REMOTE_USER@$REMOTE_HOST << 'REMOTE_SCRIPT'
cd ~/HSI3D

# Extract archive
echo "Extracting files..."
tar -xzf hsi_gaussian_3d.tar.gz
cd hsi_gaussian_3d

# Make scripts executable
chmod +x setup_remote_gpu.sh
chmod +x deploy_to_gpu.sh

# Check for Python
if command -v python3 &> /dev/null; then
    echo "✓ Python3 found: $(python3 --version)"
else
    echo "✗ Python3 not found. Please install Python 3.8+"
    exit 1
fi

# Check for CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "✓ GPU detected:"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠ GPU not detected"
fi

echo -e "\nSetup complete on GPU server!"
echo "Next steps:"
echo "1. SSH to server: ssh archita@domino"
echo "2. Navigate: cd ~/HSI3D/hsi_gaussian_3d"
echo "3. Run setup: ./setup_remote_gpu.sh"
echo "4. Activate env: source venv/bin/activate"
echo "5. Run training: python run_gpu_training.py"

REMOTE_SCRIPT

echo -e "\n[3/3] Deployment complete!"
echo "========================================"
echo "Connect to GPU server with:"
echo "  ssh $REMOTE_USER@$REMOTE_HOST"
echo "  cd $REMOTE_DIR/hsi_gaussian_3d"
echo "========================================"