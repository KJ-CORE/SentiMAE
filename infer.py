import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms
import yaml
from models.mae import MAE

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def load_model(cfg, checkpoint, device):
    mc = cfg['model']
    model = MAE(img_size=cfg['data']['img_size'], patch_size=mc['patch_size'], embed_dim=mc['embed_dim'], encoder_depth=mc['encoder_depth'], encoder_heads=mc['encoder_heads'], decoder_embed_dim=mc['decoder_embed_dim'], decoder_depth=mc['decoder_depth'], decoder_heads=mc['decoder_heads'], mask_ratio=mc['mask_ratio']).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model

def preprocess(img_path, img_size):
    transform = transforms.Compose([transforms.Resize(img_size), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    img = Image.open(img_path).convert('RGB')
    return transform(img).unsqueeze(0)

def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (tensor.squeeze(0) * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()

@torch.no_grad()
def compute_anomaly_map(model, img_tensor, device, patch_size, img_size):
    img = img_tensor.to(device)
    pred = model.reconstruct_all(img)
    target = model.patchify(img)
    per_patch_mse = ((pred - target) ** 2).mean(dim=-1)
    per_patch_mse = per_patch_mse.squeeze(0).cpu().numpy()
    score = float(per_patch_mse.mean())
    grid = img_size // patch_size
    heatmap = per_patch_mse.reshape(grid, grid)
    heatmap_hr = np.kron(heatmap, np.ones((patch_size, patch_size)))
    img_display = denormalize(img_tensor.cpu())
    return (score, heatmap_hr, img_display)

def visualize_and_save(img_display, heatmap_hr, score, threshold, save_path=None, title=''):
    is_anomaly = score > threshold
    verdict = '[!] ANOMALY' if is_anomaly else '[OK] NORMAL'
    color = 'red' if is_anomaly else 'green'
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(f'{title}  |  Score: {score:.5f}  |  {verdict}', fontsize=13, color=color, fontweight='bold')
    axes[0].imshow(img_display)
    axes[0].set_title('Original', fontsize=11)
    axes[0].axis('off')
    im = axes[1].imshow(heatmap_hr, cmap='hot', vmin=0)
    axes[1].set_title('Anomaly Heatmap (MSE)', fontsize=11)
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    axes[2].imshow(img_display)
    axes[2].imshow(heatmap_hr, cmap='hot', alpha=0.55, vmin=0)
    axes[2].set_title('Overlay', fontsize=11)
    axes[2].axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'  Saved -> {save_path}')
    else:
        plt.show()
    plt.close()
    return is_anomaly

def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    cfg = load_config(args.config)
    model = load_model(cfg, args.checkpoint, device)
    img_size = cfg['data']['img_size']
    patch_size = cfg['model']['patch_size']
    if args.threshold is not None:
        threshold = args.threshold
    elif os.path.exists('checkpoints/threshold.npy'):
        arr = np.load('checkpoints/threshold.npy')
        threshold = float(arr[0])
        print(f'Loaded threshold={threshold:.6f} from checkpoints/threshold.npy')
    else:
        threshold = 0.05
        print(f'No threshold found. Using default={threshold}')
    if args.image:
        img_paths = [args.image]
    elif args.folder:
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        img_paths = [os.path.join(args.folder, f) for f in os.listdir(args.folder) if os.path.splitext(f)[1].lower() in exts]
    else:
        print('Provide --image or --folder')
        return
    print(f'\nRunning inference on {len(img_paths)} image(s)...\n')
    for img_path in img_paths:
        img_tensor = preprocess(img_path, img_size)
        score, heatmap_hr, img_display = compute_anomaly_map(model, img_tensor, device, patch_size, img_size)
        title = os.path.basename(img_path)
        save_path = None
        if args.save_dir:
            name = os.path.splitext(title)[0] + '_anomaly.png'
            save_path = os.path.join(args.save_dir, name)
        is_anomaly = visualize_and_save(img_display, heatmap_hr, score, threshold, save_path, title)
        status = 'ANOMALY' if is_anomaly else 'NORMAL'
        print(f'  {title:40s} | score={score:.5f} | {status}')
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MAE Anomaly Inference + Heatmap Visualizer')
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/mae_latest.pth')
    parser.add_argument('--image', default=None, help='Path to single image')
    parser.add_argument('--folder', default=None, help='Path to folder of images')
    parser.add_argument('--save_dir', default=None, help='Directory to save output plots')
    parser.add_argument('--threshold', type=float, default=None, help='Override threshold (default: load from checkpoints/)')
    args = parser.parse_args()
    run(args)
