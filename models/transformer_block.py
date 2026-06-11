import torch
import torch.nn as nn
from models.attention import MultiHeadSelfAttention

class MLP(nn.Module):

    def __init__(self, in_features: int, hidden_features: int, dropout: float=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_features, hidden_features), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_features, in_features), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class TransformerBlock(nn.Module):

    def __init__(self, embed_dim: int=768, num_heads: int=12, mlp_ratio: float=4.0, dropout: float=0.0):
        super().__init__()
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
if __name__ == '__main__':
    tokens = torch.randn(4, 196, 768)
    block = TransformerBlock(embed_dim=768, num_heads=12, mlp_ratio=4.0)
    out = block(tokens)
    print(f'Input:  {tokens.shape}')
    print(f'Output: {out.shape}')
    assert out.shape == tokens.shape, 'Shape mismatch!'
    print('TransformerBlock ✓')
