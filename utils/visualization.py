import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

def plot_reconstruction(original, reconstructed, mask, patch_size=16, save_path=None):
    H, W, C = original.shape
    grid = H // patch_size
    masked = original.copy()
    mask_2d = mask.reshape(grid, grid)
    for i in range(grid):
        for j in range(grid):
            if mask_2d[i, j] == 1:
                masked[i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size, :] = 0.5
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    titles = ['Original', 'Masked Input (75%)', 'Reconstruction']
    images = [original, masked, reconstructed]
    for ax, img, title in zip(axes, images, titles):
        ax.imshow(img.clip(0, 1))
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

def plot_score_distribution(normal_scores, anomaly_scores, threshold, save_path=None):
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = 60
    ax.hist(normal_scores, bins=bins, alpha=0.7, color='#2196F3', label='Normal', density=True)
    ax.hist(anomaly_scores, bins=bins, alpha=0.7, color='#F44336', label='Anomalous', density=True)
    ax.axvline(threshold, color='gold', linewidth=2.5, linestyle='--', label=f'Threshold = {threshold:.4f}')
    ax.set_xlabel('Reconstruction MSE Score', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Score Distribution: Normal vs Anomalous', fontsize=12)
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'  Score distribution → {save_path}')
    else:
        plt.show()
    plt.close()
