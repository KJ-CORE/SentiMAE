import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):

    def __init__(self, embed_dim: int=768, num_heads: int=12, dropout: float=0.0, bias: bool=True):
        super().__init__()
        assert embed_dim % num_heads == 0, f'embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})'
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = q @ k.transpose(-2, -1) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        x = self.out_proj(x)
        x = self.proj_drop(x)
        return x
if __name__ == '__main__':
    tokens = torch.randn(4, 196, 768)
    mhsa = MultiHeadSelfAttention(embed_dim=768, num_heads=12)
    out = mhsa(tokens)
    print(f'Input:  {tokens.shape}')
    print(f'Output: {out.shape}')
    assert out.shape == tokens.shape, 'Shape mismatch!'
    print('MultiHeadSelfAttention ✓')
