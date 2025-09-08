#!/usr/bin/env python
"""
End-to-end pipeline: train -> evaluate -> visualize 2D -> reconstruct + save 3D

Usage examples:
  python run_pipeline.py --config hsi_gaussian/configs/quick_cpu.yaml --epochs 1
  python run_pipeline.py --config hsi_gaussian/configs/base_config.yaml --epochs 5
"""

import argparse
from pathlib import Path
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt

from train_hsi_gaussian import HSIGaussianTrainer
from hsi_gaussian.data.hsi_dataset import HSIMultiViewDataset
from hsi_gaussian.data.envi_loader import ENVILoader
from inference_3d import HSI3DReconstructor


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def pick_samples(subset, k=4):
    n = len(subset)
    if n == 0:
        return []
    idxs = list(range(min(k, n)))
    return idxs


def visualize_recon_grid(dataset: HSIMultiViewDataset, subset, indices, model, device, out_path: Path, title: str):
    # Build a grid comparing processed input vs reconstruction (first 3 channels)
    if len(indices) == 0:
        return
    rows = len(indices)
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))
    if rows == 1:
        axes = np.array([axes])

    model.eval()

    for r, i in enumerate(indices):
        sample = subset[i]
        x = sample['hsi'].unsqueeze(0).to(device)  # (1, C, H, W)
        # Match training crop to 256x256
        if x.shape[-2:] != (256, 256):
            x = x[:, :, :256, :256]
        with torch.no_grad():
            out = model(x)
        recon = out['reconstruction'][0].cpu().numpy()  # (C,H,W)
        inp = sample['hsi'][:, :256, :256].numpy()

        # Take first 3 channels and normalize to [0,1] for display
        def to_vis(img_chw):
            c = img_chw.shape[0]
            if c >= 3:
                vis = img_chw[:3].transpose(1, 2, 0)
            else:
                # pad if <3 channels
                pad = np.zeros((3, img_chw.shape[1], img_chw.shape[2]))
                pad[:c] = img_chw
                vis = pad.transpose(1, 2, 0)
            vmin, vmax = np.percentile(vis, [2, 98])
            vis = (vis - vmin) / (vmax - vmin + 1e-8)
            vis = np.clip(vis, 0, 1)
            return vis

        inp_vis = to_vis(inp)
        rec_vis = to_vis(recon)

        # Also show RGB proxy from original HSI
        # Map subset index back to base dataset index to access hdr path
        base_ds = subset.dataset  # torch.utils.data.Subset wraps base dataset
        base_idx = subset.indices[i]
        hdr_path = dataset.data_index[base_idx]['hdr_path']
        rgb = ENVILoader(hdr_path).to_rgb()

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title('Original RGB proxy')
        axes[r, 0].axis('off')

        axes[r, 1].imshow(inp_vis)
        axes[r, 1].set_title('Processed input (3 comps)')
        axes[r, 1].axis('off')

        axes[r, 2].imshow(rec_vis)
        axes[r, 2].set_title('Reconstruction (3 comps)')
        axes[r, 2].axis('off')

    plt.suptitle(title)
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Run full HSI-Gaussian pipeline')
    parser.add_argument('--config', type=str, default='hsi_gaussian/configs/quick_cpu.yaml')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--output', type=str, default='outputs/pipeline')
    args = parser.parse_args()

    out_dir = Path(args.output)
    _ensure_dir(out_dir)

    # Train (lightweight loop with explicit checkpoint save at end)
    trainer = HSIGaussianTrainer(args.config)
    device = trainer.device

    best_val = float('inf')
    for epoch in range(args.epochs):
        trainer.current_epoch = epoch
        train_loss = trainer.train_epoch()
        val_loss = trainer.validate()
        if trainer.scheduler:
            trainer.scheduler.step()
        if val_loss < best_val:
            best_val = val_loss
        print(f"Epoch {epoch}: train={train_loss:.4f} val={val_loss:.4f}")

    # Save final checkpoint and a best_model for downstream inference
    trainer.save_checkpoint(is_best=True)
    ckpt_dir = Path(trainer.checkpoint_dir)
    best_ckpt = ckpt_dir / 'best_model.pt'

    # Build qualitative visualizations
    full_ds = trainer.data_module.train_dataset.dataset  # HSIMultiViewDataset
    train_subset = trainer.data_module.train_dataset
    test_subset = trainer.data_module.test_dataset

    train_idxs = pick_samples(train_subset, k=4)
    test_idxs = pick_samples(test_subset, k=4)

    q_dir = out_dir / 'qualitative'
    _ensure_dir(q_dir)

    visualize_recon_grid(full_ds, train_subset, train_idxs, trainer.vae, device, q_dir / 'train_recon.png', 'Train vs Reconstruction')
    visualize_recon_grid(full_ds, test_subset, test_idxs, trainer.vae, device, q_dir / 'test_recon.png', 'Test vs Reconstruction')

    # 3D reconstruction and save outputs
    cfg = yaml.safe_load(Path(args.config).read_text())
    data_root = cfg['data']['root_dir']
    recon_out = Path('outputs/reconstruction')
    _ensure_dir(recon_out)

    recon = HSI3DReconstructor(str(best_ckpt), args.config)
    results = recon.reconstruct_from_multiview(data_root)
    recon.save_results(results, str(recon_out))

    print('\nPipeline complete.')
    print(f"- Checkpoint: {best_ckpt}")
    print(f"- Train viz: {q_dir / 'train_recon.png'}")
    print(f"- Test viz:  {q_dir / 'test_recon.png'}")
    print(f"- 3D outputs in: {recon_out}")


if __name__ == '__main__':
    main()
