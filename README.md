# SentiMAE: Unsupervised Anomaly Detection using Masked Autoencoders

> Unsupervised anomaly detection using a Masked Autoencoder built from scratch in PyTorch.  
> Train only on **normal images** — anomalies are detected via high reconstruction error.

---

## Architecture

```
Input Image → PatchEmbedding → +PositionalEncoding → RandomMask(75%)
    → ViT Encoder (12 blocks) → [mask tokens inserted]
    → ViT Decoder (8 blocks) → PixelHead → MSE Loss (masked patches only)

Inference: reconstruct ALL patches → per-patch error map → threshold → anomaly score
```

## Project Structure

```
SentiMAE/
├── models/
│   ├── patch_embed.py        # Conv2d patch tokenizer
│   ├── attention.py          # Fused QKV Multi-Head Self-Attention
│   ├── transformer_block.py  # Pre-LN block (MHSA + MLP/GELU)
│   └── mae.py                # Full MAE encoder–decoder
├── utils/
│   ├── masking.py            # Random masking utilities
│   └── visualization.py     # Heatmap + score distribution plots
├── configs/
│   ├── config.yaml           # Full-scale config (224×224, ViT-Base)
│   └── cifar10.yaml          # Quick-start config (64×64, 6-layer encoder)
├── train.py                  # Training loop (AdamW + warmup + cosine LR)
├── evaluate.py               # Threshold calibration + AUROC evaluation
├── infer.py                  # Per-image anomaly heatmap visualizer
├── setup_data.py             # CIFAR-10 one-class setup helper
└── requirements.txt
```

## Quick Start

### 1. Environment (Python 3.12 required for PyTorch GPU support)

```powershell
# Create venv with Python 3.12
py -3.12 -m venv vit_env
.\vit_env\Scripts\Activate.ps1

# Install PyTorch with CUDA 12.1 (GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining dependencies
pip install -r requirements.txt
```

### 2. Prepare Data (CIFAR-10 one-class setup)

```powershell
python setup_data.py --normal_class 0   # airplane = normal, rest = anomalous
```

### 3. Train

```powershell
# Quick prototype (CIFAR-10, 64×64)
python train.py --config configs/cifar10.yaml

# Full scale (224×224, requires your own data in data/)
python train.py --config configs/config.yaml
```

### 4. Calibrate Threshold + Evaluate

```powershell
python evaluate.py --config configs/cifar10.yaml --checkpoint checkpoints/cifar10/mae_latest.pth --k 3.0
```

### 5. Visualize Anomaly Heatmaps

```powershell
# Single image
python infer.py --image data/test/anomalous/000001.png --save_dir results/

# Whole folder
python infer.py --folder data/test/ --save_dir results/
```

---

## Key Hyperparameters

| Parameter | CIFAR-10 | Full Scale |
|-----------|----------|-----------|
| img_size | 64 | 224 |
| patch_size | 8 | 16 |
| embed_dim | 256 | 768 |
| encoder_depth | 6 | 12 |
| mask_ratio | 0.75 | 0.75 |
| epochs | 100 | 200–800 |

## References

- [An Image is Worth 16×16 Words (ViT)](https://arxiv.org/abs/2010.11929)
- [Masked Autoencoders Are Scalable Vision Learners (MAE)](https://arxiv.org/abs/2111.06377)
- [PatchCore](https://arxiv.org/abs/2106.08265)

---

## Results (CIFAR-10 Airplane Class 0)

Using the quick prototype configuration (`configs/cifar10.yaml`) with image size `64x64` and patch size `8`, trained for 100 epochs on a GPU:

* **Final Training Reconstruction Loss**: `0.2744`
* **Threshold Calibration (Val)**: $\mu = 1.671527$, $\sigma = 0.838820$
* **Test Performance Metrics** ($k = 0.0$):
  - **AUROC**: `0.5224`
  - **Accuracy**: `0.4777`
  - **Precision**: `0.9078`
  - **Recall**: `0.4671`
  - **F1-Score**: `0.6168`

The anomaly heatmap plots are saved in the `results/` directory as:
- `normal_{0-4}_anomaly.png`
- `anomalous_{0-4}_anomaly.png`
