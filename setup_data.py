import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from tqdm import tqdm
CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

def save_images(imgs, labels_arr, target_label, save_dir: Path, desc: str, resize: int=64, exclude=False):
    save_dir.mkdir(parents=True, exist_ok=True)
    if exclude:
        indices = [i for i, l in enumerate(labels_arr) if l != target_label]
    else:
        indices = [i for i, l in enumerate(labels_arr) if l == target_label]
    existing = len(list(save_dir.glob('*.png')))
    if existing == len(indices):
        print(f'  {desc.strip()}: already done ({existing} images), skipping.')
        return
    for j, i in enumerate(tqdm(indices, desc=desc, ncols=80)):
        img = imgs[i]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.array(img))
        img = img.resize((resize, resize), Image.BILINEAR)
        img.save(save_dir / f'{j:06d}.png')

def setup_cifar10(normal_class: int=0, val_split: float=0.1, img_size: int=64):
    from datasets import load_dataset
    print(f'\nSetting up CIFAR-10')
    print(f'Normal class : [{normal_class}] {CIFAR10_CLASSES[normal_class]}')
    print(f'Anomalous    : all other classes\n')
    print('  Loading CIFAR-10 via Hugging Face datasets...')
    ds_train = load_dataset('uoft-cs/cifar10', split='train')
    ds_test = load_dataset('uoft-cs/cifar10', split='test')
    train_imgs = ds_train['img']
    train_labels = ds_train['label']
    test_imgs = ds_test['img']
    test_labels = ds_test['label']
    train_normal_count = sum((1 for l in train_labels if l == normal_class))
    n_val = int(train_normal_count * val_split)
    n_train = train_normal_count - n_val
    print(f'  Train normal:   {n_train}')
    print(f'  Val normal:     {n_val}')
    print(f'  Test normal:    {sum((1 for l in test_labels if l == normal_class))}')
    print(f'  Test anomalous: {sum((1 for l in test_labels if l != normal_class))}\n')
    base = Path('data')
    normal_train_indices = [i for i, l in enumerate(train_labels) if l == normal_class]
    val_indices = normal_train_indices[:n_val]
    train_indices = normal_train_indices[n_val:]

    def save_by_indices(indices, save_dir, desc):
        save_dir.mkdir(parents=True, exist_ok=True)
        existing = len(list(save_dir.glob('*.png')))
        if existing == len(indices):
            print(f'  {desc.strip()}: already done ({existing} images), skipping.')
            return
        for j, i in enumerate(tqdm(indices, desc=desc, ncols=80)):
            img = train_imgs[i]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(np.array(img))
            img.resize((img_size, img_size), Image.BILINEAR).save(save_dir / f'{j:06d}.png')
    save_by_indices(train_indices, base / 'normal' / 'train' / 'good', 'Train normal  ')
    save_by_indices(val_indices, base / 'normal' / 'val' / 'good', 'Val normal    ')
    save_images(test_imgs, test_labels, normal_class, base / 'test' / 'normal', 'Test normal   ', img_size, exclude=False)
    save_images(test_imgs, test_labels, normal_class, base / 'test' / 'anomalous', 'Test anomalous', img_size, exclude=True)
    print('\nData ready:')
    for path in sorted(base.rglob('*')):
        if path.is_dir() and '.cifar10_cache' not in str(path):
            count = len(list(path.glob('*.png')))
            if count:
                print(f'  {path}  ({count} images)')
    print('\nNext -> run training:')
    print('  python train.py --config configs/cifar10.yaml')
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--normal_class', type=int, default=0)
    parser.add_argument('--val_split', type=float, default=0.1)
    parser.add_argument('--img_size', type=int, default=64)
    args = parser.parse_args()
    setup_cifar10(args.normal_class, args.val_split, args.img_size)
