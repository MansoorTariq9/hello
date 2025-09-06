#!/bin/bash
# Deployment to GPU server at 212.219.241.140

echo "========================================"
echo "HSI 3D Reconstruction - GPU Deployment"
echo "========================================"

SERVER_IP="212.219.241.140"
SERVER_USER="archita"

echo "Deploying to: $SERVER_USER@$SERVER_IP"
echo ""

# Step 1: Transfer files
echo "[1/3] Transferring project archive (1.9GB)..."
echo "You will need to enter password: archita1234#"
echo ""

# Create remote directory
sshpass -p "archita1234#" ssh $SERVER_USER@$SERVER_IP "mkdir -p ~/HSI3D" 2>/dev/null || ssh $SERVER_USER@$SERVER_IP "mkdir -p ~/HSI3D"

# Transfer archive
scp /home/dell/upwork/hsi_gaussian_3d.tar.gz $SERVER_USER@$SERVER_IP:~/HSI3D/

# Transfer model if exists
if [ -f "logs/checkpoints/best_model.pt" ]; then
    echo ""
    echo "[2/3] Transferring trained model (702MB)..."
    scp logs/checkpoints/best_model.pt $SERVER_USER@$SERVER_IP:~/HSI3D/
else
    echo "[2/3] No trained model found, skipping..."
fi

echo ""
echo "[3/3] Files transferred successfully!"
echo ""
echo "========================================"
echo "NEXT STEPS - Run these commands:"
echo "========================================"
echo ""
echo "1. Connect to GPU server:"
echo "   ssh $SERVER_USER@$SERVER_IP"
echo "   Password: archita1234#"
echo ""
echo "2. Navigate and extract:"
echo "   cd ~/HSI3D"
echo "   tar -xzf hsi_gaussian_3d.tar.gz"
echo "   cd hsi_gaussian_3d"
echo ""
echo "3. Set up environment:"
echo "   bash setup_remote_gpu.sh"
echo ""
echo "4. Activate and test:"
echo "   source venv/bin/activate"
echo "   python -c \"import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')\""
echo ""
echo "5. Copy model if transferred:"
echo "   mkdir -p logs/checkpoints"
echo "   cp ~/HSI3D/best_model.pt logs/checkpoints/"
echo ""
echo "6. Run inference on GPU:"
echo "   python inference_3d_advanced.py --data sample_data --output outputs/gpu_test --high-resolution --device cuda"
echo ""
echo "========================================"