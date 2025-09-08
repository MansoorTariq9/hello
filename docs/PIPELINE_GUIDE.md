# End‑to‑End Pipeline: Train → Test → 2D/3D Visualization

This guide shows how to run the full workflow on this repo: training, quick tests/qualitative comparisons, and 3D reconstruction/visualization.

## 1) Environment

```
# Create and activate a venv (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\activate

# Install core deps (CPU ok)
pip install -U pip
pip install numpy scikit-learn matplotlib opencv-contrib-python torch torchvision

# Optional: full set from req.txt (may be heavy)
# pip install -r req.txt
```

## 2) Data Layout

The dataset should be ENVI format with per‑view folders:

```
sample_data/
  0degree_001/
    0degree_raw        # ENVI data file (no extension)
    0degree_raw.hdr    # ENVI header file
  8degree_001/
    8degree_raw
    8degree_raw.hdr
  ...
```

- Minimum: ≥2 views recommended so train split isn’t empty.
- If you only have one view, duplicate it into multiple angle folders to unblock a smoke test.

## 3) Quick CPU Demo (1 epoch)

We include a CPU‑friendly config for a fast demo:

```
python run_pipeline.py --config hsi_gaussian/configs/quick_cpu.yaml --epochs 1
```

This performs:
- Train a small VAE for the requested epochs
- Save a checkpoint to `logs/checkpoints/best_model.pt`
- Generate 2D qualitative comparisons (train/test vs. reconstruction)
- Run 3D reconstruction and save PLY/OBJ/latents/poses

Outputs:
- 2D visuals: `outputs/pipeline/qualitative/{train_recon.png,test_recon.png}`
- 3D: `outputs/reconstruction/{reconstruction.ply,reconstruction_mesh.obj,latents.npy,poses.npz}`

## 4) Full Training (base config)

CPU will be slow; a CUDA GPU is recommended.

```
# Base config as documented in README
python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml

# Tip (Windows/CPU): clone base config, set device to cpu, num_workers=0
# or use: hsi_gaussian/configs/quick_cpu.yaml
```

Checkpoints and logs are written under `./logs/`.

## 5) 3D Reconstruction + Save/Visualize

After training, run the 3D reconstructor (uses the VAE + pose estimation and a simplified point‑cloud pipeline):

```
# Reconstruct from multi‑view data and save outputs
python inference_3d.py \
  --checkpoint logs/checkpoints/best_model.pt \
  --config hsi_gaussian/configs/base_config.yaml \
  --data sample_data \
  --output outputs/reconstruction \
  --visualize        # optional, opens a viewer if available
```

To view saved results later (without running inference):

```
python visualize_3d.py --input outputs/reconstruction
```

## 6) Standalone Qualitative 2D Comparisons

These are created by `run_pipeline.py` automatically. To re‑run only the qualitative step, you can reuse the saved checkpoint via `run_pipeline.py` (it retrains by default). If you prefer, extract the logic to a new script or reduce `--epochs` to 0 and skip training by adding a guard in code.

## 7) Tips & Troubleshooting

- Empty validation set (NaN val loss): With tiny datasets, fixed splits may yield zero validation items. Add more views or change splits in `HSIDataModule`.
- Windows/CPU: Set `optimization.device: cpu` and `num_workers: 0` in your config to avoid DataLoader issues.
- Pose estimation: If feature matching fails (warnings), the reconstructor will fall back to default circular poses.
- Performance: Increase epochs, batch size, and enable CUDA for meaningful quality.

## Key Commands Summary

```
# Quick demo (end‑to‑end)
python run_pipeline.py --config hsi_gaussian/configs/quick_cpu.yaml --epochs 1

# Full training (base)
python train_hsi_gaussian.py --config hsi_gaussian/configs/base_config.yaml

# 3D reconstruction (from checkpoint)
python inference_3d.py --checkpoint logs/checkpoints/best_model.pt \
  --config hsi_gaussian/configs/base_config.yaml --data sample_data --output outputs/reconstruction

# Visualize saved 3D outputs
python visualize_3d.py --input outputs/reconstruction
```

