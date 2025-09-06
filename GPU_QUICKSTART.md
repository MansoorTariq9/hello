# GPU Server Quick Start Guide

## Step 1: Deploy to GPU Server (from your local machine)

```bash
# Make deployment script executable
chmod +x deploy_to_gpu.sh

# Run deployment (this will transfer and setup)
./deploy_to_gpu.sh
```

Or manually:
```bash
# Transfer archive (already created at /home/dell/upwork/hsi_gaussian_3d.tar.gz)
scp /home/dell/upwork/hsi_gaussian_3d.tar.gz archita@domino:~/HSI3D/

# Transfer models separately (if you want to use existing trained models)
scp logs/checkpoints/best_model.pt archita@domino:~/HSI3D/
```

## Step 2: On GPU Server (archita@domino)

```bash
# Connect to GPU server
ssh archita@domino

# Navigate to project
cd ~/HSI3D

# Extract files
tar -xzf hsi_gaussian_3d.tar.gz
cd hsi_gaussian_3d

# Run automated setup
chmod +x setup_remote_gpu.sh
./setup_remote_gpu.sh

# Activate environment
source venv/bin/activate
```

## Step 3: Quick Test GPU

```bash
# Test GPU is working
python -c "
import torch
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
"
```

## Step 4: Run Inference (Quick Test)

```bash
# If you copied the trained model
mkdir -p logs/checkpoints
mv ~/HSI3D/best_model.pt logs/checkpoints/

# Run standard inference
python inference_3d.py \
  --checkpoint logs/checkpoints/best_model.pt \
  --data sample_data \
  --output outputs/gpu_test

# Run high-resolution with GPU
python inference_3d_advanced.py \
  --checkpoint logs/checkpoints/best_model.pt \
  --data sample_data \
  --output outputs/gpu_highres \
  --high-resolution \
  --device cuda
```

## Step 5: Train New Model on GPU

```bash
# Use GPU-optimized training
python run_gpu_training.py --config configs/gpu_config.yaml

# Or use standard training with GPU
python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml
```

## Monitor GPU Usage

In a separate terminal:
```bash
ssh archita@domino
watch -n 1 nvidia-smi
```

## File Transfer Commands

### Send files to GPU server:
```bash
# Single file
scp file.py archita@domino:~/HSI3D/hsi_gaussian_3d/

# Directory
scp -r directory/ archita@domino:~/HSI3D/hsi_gaussian_3d/
```

### Get results from GPU server:
```bash
# Get output files
scp -r archita@domino:~/HSI3D/hsi_gaussian_3d/outputs ./gpu_outputs

# Get trained model
scp archita@domino:~/HSI3D/hsi_gaussian_3d/logs/checkpoints/best_model.pt ./
```

## Troubleshooting

### If CUDA not available:
```bash
# Check CUDA installation
nvcc --version
nvidia-smi

# Reinstall PyTorch with correct CUDA version
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### If out of memory:
Edit `configs/gpu_config.yaml`:
```yaml
training:
  batch_size: 4  # Reduce from 8
model:
  use_checkpoint: true  # Enable gradient checkpointing
```

### For persistent sessions:
```bash
# Use tmux
tmux new -s training
python run_gpu_training.py
# Detach: Ctrl+B then D
# Reattach: tmux attach -t training
```

## Expected GPU Performance

With GPU acceleration you should see:
- **Training**: 5-10 min/epoch → 30-60 sec/epoch
- **Inference**: 10 sec/view → 1-2 sec/view  
- **Batch Size**: 2-4 → 8-16
- **Resolution**: 256×256 → 332×324 easily

---

**Your archive is ready at:**
`/home/dell/upwork/hsi_gaussian_3d.tar.gz` (1.9GB)

**Transfer it with:**
```bash
scp /home/dell/upwork/hsi_gaussian_3d.tar.gz archita@domino:~/HSI3D/
```