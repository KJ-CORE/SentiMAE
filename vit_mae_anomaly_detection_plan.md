# Anomaly Detection Vision Transformer — Full Walkthrough & Architecture Plan

> **Project Summary:** Build a ViT-based Masked Autoencoder (MAE) from scratch in PyTorch that learns to reconstruct normal images and detects anomalies via per-patch reconstruction error thresholding — without any pretrained weights or labeled anomaly data.

---

## 🧠 What This Project Is About

The resume bullet points describe three tightly linked ideas:

| Concept | What It Means |
|---|---|
| **ViT from scratch** | Patch embedding → positional encodings → multi-head self-attention (QKV) → transformer blocks, all hand-coded in `torch.nn` |
| **MAE pretraining** | Mask 75% of patches, reconstruct them — the model learns the "normal" distribution of pixel patterns |
| **Anomaly detection** | At inference time, anomalous patches can't be reconstructed well → high MSE → compare vs. learned normal distribution → threshold |

This is **unsupervised anomaly detection**: you only need clean/normal training images, no anomaly labels.

---

## 🔬 Core Research & Papers

| Paper | Key Contribution |
|---|---|
| **[An Image is Worth 16x16 Words (Dosovitskiy et al., 2020)](https://arxiv.org/abs/2010.11929)** | Original ViT: split image into patches, treat as token sequence for a transformer |
| **[Masked Autoencoders Are Scalable Vision Learners (He et al., 2021)](https://arxiv.org/abs/2111.06377)** | MAE: asymmetric encoder-decoder, mask 75% of patches, reconstruct only masked ones |
| **[PatchCore (Roth et al., 2022)](https://arxiv.org/abs/2106.08265)** | Per-patch anomaly scoring via nearest-neighbour memory banks — popular baseline |
| **[SimpleNet (Liu et al., 2023)](https://arxiv.org/abs/2303.15140)** | Lightweight anomaly detection with feature perturbation — good comparison point |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["📁 Input Image\n(e.g. 224×224 RGB)"] --> B["🔲 Patch Embedding\nSplit into 16×16 patches\n→ 196 tokens × D_embed"]
    B --> C["📍 Positional Encoding\nLearnable 1D sinusoidal\nadded to each patch token"]
    C --> D["🎲 Random Masking\n75% of patches removed\n(only 49 visible tokens pass)"]

    subgraph ENCODER ["🟦 ViT Encoder (Deep)"]
        E1["Transformer Block 1\nLayerNorm → MHSA → LayerNorm → MLP"]
        E2["Transformer Block 2"]
        EN["... × N blocks (e.g. 12)"]
        E1 --> E2 --> EN
    end
    D --> ENCODER

    ENCODER --> F["🪙 Mask Tokens Inserted\nLearnable vectors for\nmasked positions re-added"]

    subgraph DECODER ["🟧 Lightweight ViT Decoder (Shallow)"]
        D1["Transformer Block 1"]
        D2["... × M blocks (e.g. 4-8)"]
        D1 --> D2
    end
    F --> DECODER

    DECODER --> G["📊 Pixel Reconstruction Head\nLinear → patch pixel values"]
    G --> H["📉 MSE Loss\n(only on masked patches)"]

    subgraph INFERENCE ["🔍 Inference / Anomaly Detection"]
        I1["Reconstruct ALL patches\n(no masking at test time)"]
        I2["Per-patch MSE error map\n‖original - reconstructed‖²"]
        I3["Compare vs Normal Distribution\nμ + k·σ threshold"]
        I4["🚨 Anomaly Heatmap + Score"]
        I1 --> I2 --> I3 --> I4
    end
    G --> INFERENCE
```

---

## 📂 Recommended Project Structure

```
vision_transformer_anomaly/
├── data/
│   ├── normal/               # Only normal images for training
│   └── test/
│       ├── normal/
│       └── anomalous/
├── models/
│   ├── patch_embed.py        # PatchEmbedding module
│   ├── attention.py          # MultiHeadSelfAttention
│   ├── transformer_block.py  # TransformerBlock (norm + attn + MLP)
│   ├── vit_encoder.py        # Full ViT Encoder
│   ├── mae_decoder.py        # Lightweight decoder
│   └── mae.py                # Complete MAE model (masking logic)
├── train.py                  # Training loop (AdamW + CosineAnnealing)
├── evaluate.py               # Threshold fitting + AUROC computation
├── infer.py                  # Visualize anomaly heatmaps
├── utils/
│   ├── masking.py            # Random masking + unmasking utilities
│   └── visualization.py     # Heatmap overlays
├── configs/
│   └── config.yaml           # Hyperparameters
└── requirements.txt
```

---

## 🧩 Component Deep-Dive

### 1. Patch Embedding (`patch_embed.py`)

```python
import torch.nn as nn

class PatchEmbedding(nn.Module):
    """
    Splits image into non-overlapping patches using a Conv2d with 
    stride == patch_size (equivalent to linear projection of each patch).
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2  # 196 for 224x224
        # Conv2d trick: kernel_size=patch_size, stride=patch_size
        # projects each patch from (3*16*16=768 pixels) → embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)              # → (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # → (B, num_patches, embed_dim)
        return self.norm(x)
```

**Why Conv2d instead of Linear?** Mathematically identical but faster — the kernel acts as a sliding linear projection over each patch window.

---

### 2. Multi-Head Self-Attention (`attention.py`)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    """
    QKV projection: each token generates Query, Key, Value vectors.
    Attention score = softmax(QK^T / sqrt(d_head)) * V
    """
    def __init__(self, embed_dim=768, num_heads=12, dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads  # 64 for 768/12
        self.scale = self.head_dim ** -0.5

        # Single fused projection for Q, K, V
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        # Project and split into Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, head_dim)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)  # (B, N, D)
        return self.out_proj(x)
```

---

### 3. Transformer Block (`transformer_block.py`)

```python
class TransformerBlock(nn.Module):
    """
    Pre-normalization variant (like the original ViT paper).
    Residual connections around both attention and MLP.
    """
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        mlp_dim = int(embed_dim * mlp_ratio)  # Typically 4x embed_dim

        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),                    # Smoother than ReLU for transformers
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # Attention with residual
        x = x + self.mlp(self.norm2(x))    # MLP with residual
        return x
```

---

### 4. MAE Full Model (`mae.py`)

```python
import torch
import torch.nn as nn

class MAE(nn.Module):
    """
    Asymmetric Masked Autoencoder:
    - Encoder: full ViT depth, processes only VISIBLE patches (25%)
    - Decoder: shallow ViT, reconstructs ALL patch pixel values
    """
    def __init__(self, img_size=224, patch_size=16, embed_dim=768,
                 encoder_depth=12, encoder_heads=12,
                 decoder_embed_dim=512, decoder_depth=8, decoder_heads=16,
                 mask_ratio=0.75):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        num_patches = (img_size // patch_size) ** 2

        # --- Encoder ---
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.encoder_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, encoder_heads) for _ in range(encoder_depth)
        ])
        self.encoder_norm = nn.LayerNorm(embed_dim)

        # --- Decoder ---
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, decoder_heads) for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        # Reconstruct each patch: patch_size^2 * 3 pixels
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * 3)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def random_masking(self, x):
        """Randomly mask mask_ratio of patches. Returns visible tokens + shuffle indices."""
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))

        # Binary mask: 1 = masked, 0 = visible
        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x, mask, ids_restore = self.random_masking(x)
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)
        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        B, N_vis, D = x.shape
        N_total = ids_restore.shape[1]

        # Fill masked positions with learnable mask token
        mask_tokens = self.mask_token.expand(B, N_total - N_vis, -1)
        x_full = torch.cat([x, mask_tokens], dim=1)
        # Restore original patch order
        x_full = torch.gather(x_full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))

        x_full = x_full + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x_full = block(x_full)
        x_full = self.decoder_norm(x_full)
        return self.decoder_pred(x_full)  # (B, N, patch_size^2 * 3)

    def patchify(self, imgs):
        """Convert image tensor to patch tensor for MSE target computation."""
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(imgs.shape[0], h * w, 3 * p * p)
        return x

    def forward(self, imgs):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)
        target = self.patchify(imgs)

        # MSE loss ONLY on masked patches (mask==1)
        loss = ((pred - target) ** 2).mean(dim=-1)  # (B, N) per-patch loss
        loss = (loss * mask).sum() / mask.sum()
        return loss, pred, mask
```

---

### 5. Training Loop (`train.py`)

```python
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Data — only normal images
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
train_dataset = datasets.ImageFolder("data/normal/", transform=transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)

# Model + Optimizer + Scheduler
model = MAE().cuda()
optimizer = AdamW(model.parameters(), lr=1.5e-4, weight_decay=0.05, betas=(0.9, 0.95))
scheduler = CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-6)

# Training
for epoch in range(200):
    model.train()
    for imgs, _ in train_loader:
        imgs = imgs.cuda()
        loss, pred, mask = model(imgs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scheduler.step()
    print(f"Epoch {epoch} | Loss: {loss.item():.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")

torch.save(model.state_dict(), "mae_trained.pth")
```

**Why AdamW?** Decoupled weight decay (regularization on weights, not gradient-scaled) → better generalization for transformers than plain Adam.

**Why Cosine Annealing?** Smoothly reduces LR from peak → near zero, avoiding harsh drops that can destabilize attention layers.

---

### 6. Anomaly Detection & Thresholding (`evaluate.py`)

```python
import torch
import numpy as np
from sklearn.metrics import roc_auc_score

def get_reconstruction_errors(model, loader):
    """Returns per-image mean reconstruction MSE scores."""
    model.eval()
    scores, labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.cuda()
            # At inference: set mask_ratio=0 (reconstruct all patches)
            pred = model.reconstruct_all(imgs)   # implement this variant
            target = model.patchify(imgs)
            error = ((pred - target) ** 2).mean(dim=-1)  # (B, N_patches)
            scores.extend(error.mean(dim=-1).cpu().numpy())  # mean over patches
            labels.extend(lbls.numpy())
    return np.array(scores), np.array(labels)

# Fit normal distribution on validation normal data
normal_scores, _ = get_reconstruction_errors(model, val_normal_loader)
mu = normal_scores.mean()
sigma = normal_scores.std()

# Threshold: μ + 3σ (captures 99.7% of normal variation)
threshold = mu + 3 * sigma

# Evaluate on test set
test_scores, test_labels = get_reconstruction_errors(model, test_loader)
predictions = (test_scores > threshold).astype(int)

auroc = roc_auc_score(test_labels, test_scores)
print(f"Threshold: {threshold:.4f} | AUROC: {auroc:.4f}")
```

---

## 📊 Anomaly Localization Heatmap

```python
import matplotlib.pyplot as plt
import numpy as np

def visualize_anomaly(model, img_tensor, patch_size=16):
    """Generate per-patch error heatmap overlaid on original image."""
    model.eval()
    with torch.no_grad():
        pred = model.reconstruct_all(img_tensor.unsqueeze(0).cuda())
        target = model.patchify(img_tensor.unsqueeze(0).cuda())
        per_patch_error = ((pred - target) ** 2).mean(dim=-1)  # (1, N_patches)

    # Reshape to spatial grid: 14×14 for 224/16
    grid_size = 224 // patch_size
    heatmap = per_patch_error.reshape(grid_size, grid_size).cpu().numpy()

    # Upsample to 224×224
    heatmap_upsampled = np.kron(heatmap, np.ones((patch_size, patch_size)))

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img_tensor.permute(1, 2, 0).numpy())
    axes[0].set_title("Original")
    axes[1].imshow(heatmap_upsampled, cmap='hot')
    axes[1].set_title("Anomaly Heatmap")
    # Overlay
    axes[2].imshow(img_tensor.permute(1, 2, 0).numpy())
    axes[2].imshow(heatmap_upsampled, cmap='hot', alpha=0.5)
    axes[2].set_title("Overlay")
    plt.savefig("anomaly_visualization.png", dpi=150, bbox_inches='tight')
    plt.show()
```

---

## ⚙️ Hyperparameter Reference

| Parameter | Recommended Value | Rationale |
|---|---|---|
| `img_size` | 224 | Standard ViT input |
| `patch_size` | 16 | 196 patches per image — good resolution vs. compute |
| `embed_dim` | 768 | ViT-Base standard |
| `encoder_depth` | 12 | ViT-Base (reduce to 6 for faster training) |
| `encoder_heads` | 12 | 64 dim/head at embed_dim=768 |
| `decoder_embed_dim` | 512 | Lighter than encoder — decoder is asymmetric |
| `decoder_depth` | 8 | Facebook MAE paper recommendation |
| `mask_ratio` | 0.75 | From original MAE paper — optimal for learning |
| `learning_rate` | 1.5e-4 | Base LR; scale with batch: `lr * batch/256` |
| `weight_decay` | 0.05 | Standard for ViT with AdamW |
| `epochs` | 200–800 | More epochs → better representations |
| `batch_size` | 32–256 | Larger → more stable gradients |

---

## 🧪 Recommended Datasets

| Dataset | Description | Why Good |
|---|---|---|
| **MVTec-AD** | 15 industrial categories (leather, bottle, etc.) | Industry standard for anomaly detection benchmarks |
| **CIFAR-10** | Use 1 class as normal, rest as anomalies | Easy to start; well-known |
| **STL-10** | Higher resolution one-class classification | Good for ViT (larger images) |
| **Medical (CheXpert, etc.)** | Chest X-rays; normal vs pathological | High-impact real-world use case |

---

## 🔧 Requirements

```txt
torch>=2.0.0
torchvision>=0.15.0
einops>=0.6.1        # Clean tensor reshape operations
numpy>=1.24.0
matplotlib>=3.7.0
scikit-learn>=1.3.0  # AUROC, roc_auc_score
Pillow>=9.5.0
tqdm>=4.65.0
PyYAML>=6.0
```

---

## 📈 Training Stages Explained

```mermaid
sequenceDiagram
    participant D as 📁 Data (Normal Only)
    participant E as 🟦 Encoder
    participant Dec as 🟧 Decoder
    participant L as 📉 Loss (MSE)
    participant T as 🔍 Threshold Fitting
    participant A as 🚨 Anomaly Score

    Note over D,L: PHASE 1 — Pretraining (200+ epochs)
    D->>E: Visible patches (25%)
    E->>Dec: Encoded representations
    Dec->>L: Reconstructed pixels (all patches)
    L-->>E: Backprop gradient (AdamW + CosineAnnealing)

    Note over D,T: PHASE 2 — Threshold Calibration
    D->>E: Full normal validation images
    E->>Dec: Reconstruct all
    Dec->>T: Per-patch MSE errors
    T->>T: Fit μ, σ → threshold = μ + 3σ

    Note over A: PHASE 3 — Inference
    A->>E: Test image (unknown)
    E->>Dec: Reconstruct all patches
    Dec->>A: Per-patch error map
    A->>A: Score > threshold? → Anomaly!
```

---

## 🚀 Step-by-Step Replication Guide

1. **Setup environment**
   ```bash
   python -m venv vit_anomaly_env
   vit_anomaly_env\Scripts\activate    # Windows
   pip install -r requirements.txt
   ```

2. **Prepare data** — put normal images in `data/normal/train/` and mixed test set in `data/test/`

3. **Build the model** — implement files in `models/` following the code snippets above (start with `patch_embed.py` → `attention.py` → `transformer_block.py` → `mae.py`)

4. **Train**
   ```bash
   python train.py --epochs 200 --batch_size 32 --lr 1.5e-4
   ```

5. **Calibrate threshold** on normal validation data

6. **Evaluate**
   ```bash
   python evaluate.py --checkpoint mae_trained.pth --test_dir data/test/
   ```

7. **Visualize** anomaly heatmaps with `infer.py`

---

## 🌟 Extensions & Enhancements

| Enhancement | Impact |
|---|---|
| **Use `einops` library** | Cleaner patch reshaping, less error-prone |
| **Add warmup epochs** (10 epochs linear warmup) | More stable early training |
| **SSIM loss** instead of MSE | More sensitive to structural defects |
| **Multiple masking runs** at inference (ensemble) | More robust anomaly score via averaging |
| **PatchCore memory bank** comparison | State-of-the-art alternative to retrain against |
| **MVTec-AD benchmark** evaluation | Industry-standard AUROC reporting |
| **Anomalib integration** | Compare your model to 20+ SOTA methods easily |

---

> [!TIP]
> **Start small!** Train on CIFAR-10 (one class) first at 32×32 with `patch_size=4` and a 6-layer encoder. Once it works conceptually, scale up to MVTec-AD at 224×224 with full ViT-Base.

> [!NOTE]
> **No pretrained weights** is intentional here — it forces you to understand every component. However, once you've built it from scratch, fine-tuning from a pretrained MAE checkpoint (e.g., `facebookresearch/mae`) will dramatically improve your AUROC.

> [!IMPORTANT]
> The key insight of MAE for anomaly detection: **the model can only reconstruct what it has "seen" during training.** Anomalous textures/structures never appeared during training on normal data, so the decoder fails to reconstruct them → high MSE → anomaly flag.
