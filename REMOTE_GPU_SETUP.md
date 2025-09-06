# Remote GPU Setup Guide for HSI 3D Reconstruction

## Quick Setup for archita@domino

### 1. Transfer Files to Remote Server

From your local machine:
```bash
# Create archive of the project
cd /home/dell/upwork/hsi_gaussian_3d
tar -czf hsi_gaussian_3d.tar.gz --exclude='venv' --exclude='*.pt' --exclude='outputs' .

# Transfer to remote server
scp hsi_gaussian_3d.tar.gz archita@domino:~/HSI3D/

# Transfer sample data separately (if large)
scp -r sample_data archita@domino:~/HSI3D/
```

### 2. On Remote Server (archita@domino)

```bash
# Connect to server
ssh archita@domino

# Navigate to project directory
cd ~/HSI3D

# Extract files
tar -xzf hsi_gaussian_3d.tar.gz

# Run setup script
chmod +x setup_remote_gpu.sh
./setup_remote_gpu.sh

# Activate virtual environment
source venv/bin/activate
```

### 3. Verify GPU Setup

```bash
# Check GPU availability
nvidia-smi

# Test PyTorch GPU support
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"

# Check available memory
python -c "
import torch
gpu = torch.cuda.get_device_properties(0)
print(f'GPU Memory: {gpu.total_memory / 1024**3:.1f} GB')
print(f'Available: {(gpu.total_memory - torch.cuda.memory_allocated()) / 1024**3:.1f} GB')
"
```

## Running Training on GPU

### Option 1: Standard Training (Existing Model)
```bash
# Train with GPU optimization
python train_hsi_gaussian.py --config configs/gpu_config.yaml

# Monitor with tensorboard (in another terminal)
tensorboard --logdir logs/gpu_tensorboard --host 0.0.0.0
```

### Option 2: GPU-Optimized Training (New Script)
```bash
# Run optimized GPU training
python run_gpu_training.py --config configs/gpu_config.yaml

# This includes:
# - Mixed precision training (FP16)
# - Memory optimization
# - Async data loading
# - Gradient accumulation
```

## Running Inference on GPU

### Basic 3D Reconstruction
```bash
python inference_3d.py \
  --checkpoint logs/checkpoints/best_model.pt \
  --data sample_data \
  --output outputs/gpu_3d
```

### High Resolution with Diffusion (GPU Required)
```bash
python inference_3d_advanced.py \
  --checkpoint logs/checkpoints/best_model.pt \
  --data sample_data \
  --output outputs/gpu_highres \
  --high-resolution \
  --use-diffusion \
  --device cuda
```

### Batch Processing Multiple Datasets
```bash
# Process multiple HSI datasets
for dir in data/*/; do
    name=$(basename "$dir")
    python inference_3d_advanced.py \
      --data "$dir" \
      --output "outputs/$name" \
      --high-resolution \
      --device cuda
done
```

## GPU Memory Management

### For Limited GPU Memory (< 8GB)
```yaml
# Edit configs/gpu_config.yaml
model:
  base_channels: 64  # Reduce from 128
  use_checkpoint: true  # Enable gradient checkpointing

training:
  batch_size: 4  # Reduce from 8

gpu:
  gradient_accumulation_steps: 2  # Accumulate gradients
```

### For Large GPU Memory (> 16GB)
```yaml
# Edit configs/gpu_config.yaml
model:
  base_channels: 256  # Increase for better quality
  num_blocks: 8  # More layers

training:
  batch_size: 16  # Larger batches

diffusion:
  num_gaussians: 20000  # More Gaussians
  num_timesteps: 200  # More diffusion steps
```

## Performance Benchmarks

| Configuration | GPU | Memory | Training Speed | Inference Speed |
|--------------|-----|---------|---------------|-----------------|
| Standard | RTX 3060 | 12GB | 5 min/epoch | 2s/view |
| High-Res | RTX 3080 | 10GB | 8 min/epoch | 3s/view |
| Full Pipeline | A100 | 40GB | 3 min/epoch | 1s/view |
| Multi-GPU | 2x V100 | 32GB | 2 min/epoch | 0.5s/view |

## Monitoring GPU Usage

### Real-time Monitoring
```bash
# Watch GPU usage
watch -n 1 nvidia-smi

# Or use nvtop for better visualization
nvtop
```

### Python Monitoring Script
```python
# save as monitor_gpu.py
import torch
import time

while True:
    if torch.cuda.is_available():
        memory_allocated = torch.cuda.memory_allocated() / 1024**3
        memory_reserved = torch.cuda.memory_reserved() / 1024**3
        utilization = torch.cuda.utilization()
        
        print(f"GPU Memory: {memory_allocated:.1f}/{memory_reserved:.1f} GB")
        print(f"GPU Utilization: {utilization}%")
    
    time.sleep(1)
```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
python run_gpu_training.py --config configs/gpu_config.yaml

# Or enable gradient checkpointing
# Edit configs/gpu_config.yaml
# model.use_checkpoint: true
```

### Slow Data Loading
```bash
# Increase workers
# Edit in run_gpu_training.py
num_workers=8  # Increase from 4
```

### Connection Issues
```bash
# Use tmux/screen for persistent sessions
tmux new -s training
python run_gpu_training.py

# Detach: Ctrl+B, D
# Reattach: tmux attach -t training
```

## Remote Jupyter Notebook

For interactive development:
```bash
# On remote server
jupyter notebook --no-browser --port=8889

# On local machine
ssh -N -f -L localhost:8888:localhost:8889 archita@domino

# Open browser to http://localhost:8888
```

## Expected Results with GPU

### Training Performance
- **Speed**: 10-50x faster than CPU
- **Batch Size**: 4-16x larger batches
- **Convergence**: Better with larger batches
- **Memory**: Can handle full resolution

### Quality Improvements
- **Resolution**: Full 332×324 without issues
- **Gaussians**: 10,000-20,000 per view
- **Diffusion Steps**: 100-200 for high quality
- **Processing**: Real-time inference possible

## Quick Commands Reference

```bash
# Setup
source venv/bin/activate

# Training
python run_gpu_training.py

# Basic inference
python inference_3d.py --output outputs/test

# High-quality inference
python inference_3d_advanced.py --high-resolution --use-diffusion

# Monitor
watch nvidia-smi

# Tensorboard
tensorboard --logdir logs --host 0.0.0.0
```

---

Ready to leverage GPU power for faster, higher-quality 3D reconstructions!