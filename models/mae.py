import torch
import torch.nn as nn
from models.patch_embed import PatchEmbedding
from models.transformer_block import TransformerBlock

class MAE(nn.Module):

    def __init__(self, img_size: int=224, patch_size: int=16, in_channels: int=3, embed_dim: int=768, encoder_depth: int=12, encoder_heads: int=12, decoder_embed_dim: int=512, decoder_depth: int=8, decoder_heads: int=16, mask_ratio: float=0.75, mlp_ratio: float=4.0, dropout: float=0.0):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.num_patches = (img_size // patch_size) ** 2
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim))
        self.encoder_blocks = nn.ModuleList([TransformerBlock(embed_dim, encoder_heads, mlp_ratio, dropout) for _ in range(encoder_depth)])
        self.encoder_norm = nn.LayerNorm(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, decoder_embed_dim))
        self.decoder_blocks = nn.ModuleList([TransformerBlock(decoder_embed_dim, decoder_heads, mlp_ratio, dropout) for _ in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_channels, bias=True)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def random_masking(self, x: torch.Tensor):
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_visible = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return (x_visible, mask, ids_restore)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        B, C, H, W = imgs.shape
        h, w = (H // p, W // p)
        x = imgs.reshape(B, C, h, p, w, p)
        x = x.permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(B, h * w, C * p * p)
        return x

    def unpatchify(self, patches: torch.Tensor, img_size: int=224) -> torch.Tensor:
        p = self.patch_size
        h = w = img_size // p
        B = patches.shape[0]
        C = patches.shape[-1] // (p * p)
        x = patches.reshape(B, h, w, C, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5)
        x = x.reshape(B, C, h * p, w * p)
        return x

    def forward_encoder(self, x: torch.Tensor):
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x, mask, ids_restore = self.random_masking(x)
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)
        return (x, mask, ids_restore)

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        x = self.decoder_embed(x)
        B, N_vis, D = x.shape
        N_total = ids_restore.shape[1]
        mask_tokens = self.mask_token.expand(B, N_total - N_vis, -1)
        x_full = torch.cat([x, mask_tokens], dim=1)
        x_full = torch.gather(x_full, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D))
        x_full = x_full + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x_full = block(x_full)
        x_full = self.decoder_norm(x_full)
        pred = self.decoder_pred(x_full)
        return pred

    def forward(self, imgs: torch.Tensor):
        latent, mask, ids_restore = self.forward_encoder(imgs)
        pred = self.forward_decoder(latent, ids_restore)
        target = self.patchify(imgs)
        loss_per_patch = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss_per_patch * mask).sum() / mask.sum()
        return (loss, pred, mask)

    @torch.no_grad()
    def reconstruct_all(self, imgs: torch.Tensor) -> torch.Tensor:
        self.eval()
        x = self.patch_embed(imgs)
        x = x + self.pos_embed
        for block in self.encoder_blocks:
            x = block(x)
        x = self.encoder_norm(x)
        x = self.decoder_embed(x)
        x = x + self.decoder_pos_embed
        for block in self.decoder_blocks:
            x = block(x)
        x = self.decoder_norm(x)
        pred = self.decoder_pred(x)
        return pred
if __name__ == '__main__':
    print('Testing MAE model...')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Using device: {device}')
    model = MAE(img_size=64, patch_size=8, embed_dim=256, encoder_depth=4, encoder_heads=8, decoder_embed_dim=128, decoder_depth=2, decoder_heads=8, mask_ratio=0.75).to(device)
    imgs = torch.randn(2, 3, 64, 64).to(device)
    loss, pred, mask = model(imgs)
    print(f'\nTraining forward:')
    print(f'  Loss:        {loss.item():.4f}')
    print(f'  Pred shape:  {pred.shape}')
    print(f'  Mask shape:  {mask.shape}')
    print(f'  Masked %:    {mask.mean().item() * 100:.1f}%')
    recon = model.reconstruct_all(imgs)
    print(f'\nInference forward:')
    print(f'  Recon shape: {recon.shape}')
    target = model.patchify(imgs)
    error = ((recon - target) ** 2).mean(dim=-1)
    print(f'  Error shape: {error.shape}')
    print(f'  Mean error:  {error.mean().item():.4f}')
    print('\nMAE ✓')
