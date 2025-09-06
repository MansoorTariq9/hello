#!/bin/bash
# Simple deployment commands

echo "Transferring files to GPU server..."
scp /home/dell/upwork/hsi_gaussian_3d.tar.gz archita@domino:~/HSI3D/

echo "Transferring trained model..."
scp /home/dell/upwork/hsi_gaussian_3d/logs/checkpoints/best_model.pt archita@domino:~/HSI3D/

echo "Files transferred!"
echo ""
echo "Now SSH to the server and run:"
echo "  ssh archita@domino"
echo "  cd ~/HSI3D"
echo "  tar -xzf hsi_gaussian_3d.tar.gz"
echo "  cd hsi_gaussian_3d"
echo "  ./setup_remote_gpu.sh"