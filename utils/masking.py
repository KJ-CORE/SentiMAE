import torch
import numpy as np

def random_mask(num_patches: int, mask_ratio: float=0.75, seed: int=None):
    if seed is not None:
        np.random.seed(seed)
    ids = np.random.permutation(num_patches)
    num_mask = int(num_patches * mask_ratio)
    mask = np.zeros(num_patches, dtype=np.float32)
    mask[ids[:num_mask]] = 1.0
    return mask

def apply_mask_to_image(img_np: np.ndarray, mask: np.ndarray, patch_size: int, fill=0.5):
    H, W, C = img_np.shape
    grid = H // patch_size
    masked = img_np.copy()
    mask_2d = mask.reshape(grid, grid)
    for i in range(grid):
        for j in range(grid):
            if mask_2d[i, j] == 1:
                masked[i * patch_size:(i + 1) * patch_size, j * patch_size:(j + 1) * patch_size, :] = fill
    return masked
