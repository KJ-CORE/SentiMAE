import os
import sys
import argparse
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import yaml
from tqdm import tqdm
from models.mae import MAE

def load_config(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def merge_args(cfg: dict, args: argparse.Namespace) -> dict:
    if args.epochs:
        cfg['training']['epochs'] = args.epochs
    if args.batch_size:
        cfg['training']['batch_size'] = args.batch_size
    if args.lr:
        cfg['training']['lr'] = args.lr
    return cfg

def get_lr(epoch: int, base_lr: float, warmup_epochs: int, total_epochs: int, eta_min: float=1e-06) -> float:
    if epoch < warmup_epochs:
        return base_lr * (epoch + 1) / warmup_epochs
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    return eta_min + 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * progress))

def build_dataloader(data_dir: str, img_size: int, batch_size: int, num_workers: int, shuffle: bool=True) -> DataLoader:
    transform = transforms.Compose([transforms.Resize(img_size), transforms.CenterCrop(img_size), transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    dataset = datasets.ImageFolder(data_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, drop_last=True)
    print(f"  Loaded {len(dataset)} images from '{data_dir}'")
    return loader

def save_checkpoint(model, optimizer, epoch: int, loss: float, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f'mae_epoch_{epoch:04d}.pth')
    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'loss': loss}, path)
    torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(), 'loss': loss}, os.path.join(save_dir, 'mae_latest.pth'))
    return path

def load_checkpoint(model, optimizer, save_dir: str):
    latest = os.path.join(save_dir, 'mae_latest.pth')
    if os.path.exists(latest):
        ckpt = torch.load(latest, map_location='cpu')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"  Resumed from checkpoint: epoch {ckpt['epoch']}, loss={ckpt['loss']:.4f}")
        return start_epoch
    return 0

def train(cfg: dict):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'=' * 60}")
    print(f'  MAE Anomaly Detection - Training')
    print(f'  Device: {device}')
    print(f"{'=' * 60}\n")
    model_cfg = cfg['model']
    model = MAE(img_size=cfg['data']['img_size'], patch_size=model_cfg['patch_size'], embed_dim=model_cfg['embed_dim'], encoder_depth=model_cfg['encoder_depth'], encoder_heads=model_cfg['encoder_heads'], decoder_embed_dim=model_cfg['decoder_embed_dim'], decoder_depth=model_cfg['decoder_depth'], decoder_heads=model_cfg['decoder_heads'], mask_ratio=model_cfg['mask_ratio'], dropout=model_cfg['dropout']).to(device)
    total_params = sum((p.numel() for p in model.parameters())) / 1000000.0
    print(f'  Model parameters: {total_params:.2f}M\n')
    train_cfg = cfg['training']
    optimizer = AdamW(model.parameters(), lr=train_cfg['lr'], weight_decay=train_cfg['weight_decay'], betas=tuple(train_cfg['betas']))
    print('Loading data...')
    train_loader = build_dataloader(cfg['data']['train_dir'], cfg['data']['img_size'], train_cfg['batch_size'], cfg['data']['num_workers'], shuffle=True)
    save_dir = train_cfg['checkpoint_dir']
    start_epoch = load_checkpoint(model, optimizer, save_dir)
    epochs = train_cfg['epochs']
    base_lr = train_cfg['lr']
    warmup_epochs = train_cfg['warmup_epochs']
    eta_min = train_cfg['eta_min']
    save_every = train_cfg['save_every']
    print(f'\nStarting training from epoch {start_epoch} / {epochs}\n')
    for epoch in range(start_epoch, epochs):
        model.train()
        lr = get_lr(epoch, base_lr, warmup_epochs, epochs, eta_min)
        for g in optimizer.param_groups:
            g['lr'] = lr
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch [{epoch + 1}/{epochs}]', ncols=90)
        for imgs, _ in pbar:
            imgs = imgs.to(device, non_blocking=True)
            loss, _, _ = model(imgs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}', lr=f'{lr:.2e}')
        avg_loss = epoch_loss / len(train_loader)
        print(f'  Epoch {epoch + 1:4d} | Avg Loss: {avg_loss:.4f} | LR: {lr:.2e}')
        if (epoch + 1) % save_every == 0 or epoch + 1 == epochs:
            path = save_checkpoint(model, optimizer, epoch, avg_loss, save_dir)
            print(f'  Checkpoint saved -> {path}')
    print('\nTraining complete!')
    print(f"Final model saved at: {os.path.join(save_dir, 'mae_latest.pth')}")
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train MAE Anomaly Detection Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg = merge_args(cfg, args)
    train(cfg)
