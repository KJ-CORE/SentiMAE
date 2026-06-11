import torch
import torch.nn as nn

class PatchEmbedding(nn.Module):

    def __init__(self, img_size: int=224, patch_size: int=16, in_channels: int=3, embed_dim: int=768):
        super().__init__()
        assert img_size % patch_size == 0, f'Image size ({img_size}) must be divisible by patch size ({patch_size})'
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H == self.img_size and W == self.img_size, f"Input image size ({H}×{W}) doesn't match expected ({self.img_size}×{self.img_size})"
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)
if __name__ == '__main__':
    batch = torch.randn(4, 3, 224, 224)
    embed = PatchEmbedding(img_size=224, patch_size=16, embed_dim=768)
    out = embed(batch)
    print(f'Input:  {batch.shape}')
    print(f'Output: {out.shape}')
    assert out.shape == (4, 196, 768), 'Shape mismatch!'
    print('PatchEmbedding ✓')
