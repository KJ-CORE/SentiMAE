import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from models.mae import MAE

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def build_dataloader(data_dir, img_size, batch_size, num_workers):
    transform = transforms.Compose([transforms.Resize(img_size), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    print(f"  {len(dataset)} images from '{data_dir}'")
    return (loader, dataset.class_to_idx)

@torch.no_grad()
def get_reconstruction_scores(model, loader, device):
    model.eval()
    scores, labels, patch_errors = ([], [], [])
    for imgs, lbls in tqdm(loader, desc='  Computing errors', ncols=80):
        imgs = imgs.to(device)
        pred = model.reconstruct_all(imgs)
        target = model.patchify(imgs)
        per_patch = ((pred - target) ** 2).mean(dim=-1).cpu().numpy()
        scores.extend(per_patch.mean(axis=1).tolist())
        labels.extend(lbls.numpy().tolist())
        patch_errors.extend(per_patch.tolist())
    return (np.array(scores), np.array(labels), patch_errors)

def fit_threshold(normal_scores, k=3.0):
    mu = normal_scores.mean()
    sigma = normal_scores.std()
    return (mu + k * sigma, mu, sigma)

def evaluate(cfg, checkpoint, k):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'=' * 60}\n  MAE Evaluation | Device: {device}\n{'=' * 60}\n")
    mc = cfg['model']
    model = MAE(img_size=cfg['data']['img_size'], patch_size=mc['patch_size'], embed_dim=mc['embed_dim'], encoder_depth=mc['encoder_depth'], encoder_heads=mc['encoder_heads'], decoder_embed_dim=mc['decoder_embed_dim'], decoder_depth=mc['decoder_depth'], decoder_heads=mc['decoder_heads'], mask_ratio=mc['mask_ratio']).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'  Checkpoint loaded: {checkpoint}\n')
    img_size = cfg['data']['img_size']
    bs = cfg['training']['batch_size']
    nw = cfg['data']['num_workers']
    print('Phase 2: Threshold calibration...')
    val_loader, val_cls = build_dataloader(cfg['data']['val_dir'], img_size, bs, nw)
    val_scores, val_labels, _ = get_reconstruction_scores(model, val_loader, device)
    normal_idx = val_cls.get('normal', val_cls.get('good', 0))
    normal_scores = val_scores[val_labels == normal_idx]
    threshold, mu, sigma = fit_threshold(normal_scores, k)
    print(f'\n  mu={mu:.6f}  sigma={sigma:.6f}  threshold={threshold:.6f} (mu+{k}*sigma)')
    os.makedirs('checkpoints', exist_ok=True)
    np.save('checkpoints/threshold.npy', np.array([threshold, mu, sigma]))
    print('  Threshold saved -> checkpoints/threshold.npy')
    print('\nPhase 3: Test evaluation...')
    test_loader, test_cls = build_dataloader(cfg['data']['test_dir'], img_size, bs, nw)
    test_scores, test_labels, _ = get_reconstruction_scores(model, test_loader, device)
    normal_idx_test = test_cls.get('normal')
    anomaly_idx_test = test_cls.get('anomalous')
    binary = (test_labels == anomaly_idx_test).astype(int)
    preds = (test_scores > threshold).astype(int)
    auroc = roc_auc_score(binary, test_scores)
    acc = accuracy_score(binary, preds)
    prec = precision_score(binary, preds, zero_division=0)
    rec = recall_score(binary, preds, zero_division=0)
    f1 = f1_score(binary, preds, zero_division=0)
    print(f"\n{'-' * 50}")
    print(f'  AUROC:     {auroc:.4f}')
    print(f'  Accuracy:  {acc:.4f}')
    print(f'  Precision: {prec:.4f}')
    print(f'  Recall:    {rec:.4f}')
    print(f'  F1:        {f1:.4f}')
    print(f"{'-' * 50}")
    np.savez('checkpoints/eval_results.npz', scores=test_scores, labels=binary, preds=preds)
    print('  Results saved -> checkpoints/eval_results.npz')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/config.yaml')
    parser.add_argument('--checkpoint', default='checkpoints/mae_latest.pth')
    parser.add_argument('--k', type=float, default=3.0)
    args = parser.parse_args()
    evaluate(load_config(args.config), args.checkpoint, args.k)
