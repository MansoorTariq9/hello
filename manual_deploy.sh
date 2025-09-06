#!/bin/bash
# Manual deployment with IP address

echo "========================================"
echo "HSI 3D Reconstruction - GPU Deployment"
echo "========================================"

# Get the GPU server details from user
echo "Please enter your GPU server details:"
read -p "Server IP or hostname (e.g., 192.168.1.100 or server.domain.com): " SERVER_HOST
read -p "Username (default: archita): " SERVER_USER
SERVER_USER=${SERVER_USER:-archita}

echo ""
echo "Using: $SERVER_USER@$SERVER_HOST"
echo ""

# Check connection first
echo "Testing connection..."
if ssh -o ConnectTimeout=5 $SERVER_USER@$SERVER_HOST "echo 'Connection successful'" 2>/dev/null; then
    echo "✓ Connection successful"
else
    echo "✗ Cannot connect to $SERVER_USER@$SERVER_HOST"
    echo "Please check:"
    echo "  1. Server IP/hostname is correct"
    echo "  2. You have SSH access"
    echo "  3. Your SSH key is set up (or you'll need to enter password)"
    exit 1
fi

# Transfer files
echo ""
echo "[1/2] Transferring files..."
echo "Archive: /home/dell/upwork/hsi_gaussian_3d.tar.gz (1.9GB)"

# Create remote directory
ssh $SERVER_USER@$SERVER_HOST "mkdir -p ~/HSI3D"

# Transfer archive
scp /home/dell/upwork/hsi_gaussian_3d.tar.gz $SERVER_USER@$SERVER_HOST:~/HSI3D/

# Transfer model if it exists
if [ -f "logs/checkpoints/best_model.pt" ]; then
    echo "Transferring trained model..."
    scp logs/checkpoints/best_model.pt $SERVER_USER@$SERVER_HOST:~/HSI3D/
fi

echo ""
echo "[2/2] Transfer complete!"
echo ""
echo "========================================"
echo "Next steps on GPU server:"
echo "========================================"
echo ""
echo "1. SSH to server:"
echo "   ssh $SERVER_USER@$SERVER_HOST"
echo ""
echo "2. Extract and setup:"
echo "   cd ~/HSI3D"
echo "   tar -xzf hsi_gaussian_3d.tar.gz"
echo "   cd hsi_gaussian_3d"
echo "   bash setup_remote_gpu.sh"
echo ""
echo "3. Activate environment:"
echo "   source venv/bin/activate"
echo ""
echo "4. Test GPU:"
echo "   python -c \"import torch; print('GPU:', torch.cuda.get_device_name(0))\""
echo ""
echo "5. Run inference:"
echo "   python inference_3d_advanced.py --data sample_data --output outputs/gpu_test --device cuda"
echo ""
echo "========================================"