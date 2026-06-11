import os
import argparse
import numpy as np
import torch
import yaml
from pathlib import Path
from models.mae import MAE
from infer import load_config, load_model, preprocess, compute_anomaly_map, visualize_and_save

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    config_path = 'configs/cifar10.yaml'
    checkpoint_path = 'checkpoints/cifar10/mae_latest.pth'
    save_dir = 'results'
    cfg = load_config(config_path)
    model = load_model(cfg, checkpoint_path, device)
    img_size = cfg['data']['img_size']
    patch_size = cfg['model']['patch_size']
    if os.path.exists('checkpoints/threshold.npy'):
        arr = np.load('checkpoints/threshold.npy')
        threshold = float(arr[0])
        print(f'Loaded threshold={threshold:.6f} from checkpoints/threshold.npy')
    else:
        threshold = 0.05
        print(f'No threshold found. Using default={threshold}')
    normal_dir = Path('data/test/normal')
    anomalous_dir = Path('data/test/anomalous')
    normal_imgs = sorted(list(normal_dir.glob('*.png')))[:5]
    anomalous_imgs = sorted(list(anomalous_dir.glob('*.png')))[:5]
    print('\n--- Running normal test images ---')
    for i, path in enumerate(normal_imgs):
        img_tensor = preprocess(str(path), img_size)
        score, heatmap_hr, img_display = compute_anomaly_map(model, img_tensor, device, patch_size, img_size)
        save_path = os.path.join(save_dir, f'normal_{i}_anomaly.png')
        is_anomaly = visualize_and_save(img_display, heatmap_hr, score, threshold, save_path, f'Normal {i} ({path.name})')
        status = 'ANOMALY' if is_anomaly else 'NORMAL'
        print(f'  {path.name:15s} | score={score:.5f} | {status} | Saved -> {save_path}')
    print('\n--- Running anomalous test images ---')
    for i, path in enumerate(anomalous_imgs):
        img_tensor = preprocess(str(path), img_size)
        score, heatmap_hr, img_display = compute_anomaly_map(model, img_tensor, device, patch_size, img_size)
        save_path = os.path.join(save_dir, f'anomalous_{i}_anomaly.png')
        is_anomaly = visualize_and_save(img_display, heatmap_hr, score, threshold, save_path, f'Anomalous {i} ({path.name})')
        status = 'ANOMALY' if is_anomaly else 'NORMAL'
        print(f'  {path.name:15s} | score={score:.5f} | {status} | Saved -> {save_path}')
if __name__ == '__main__':
    main()
