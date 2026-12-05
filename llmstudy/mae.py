"""2.3 마스크 오토인코더(MAE).

2.3 노트북(01_build_mini_mae.ipynb)에서 만든 코드를 정리한 모듈입니다.
인코더는 2.2의 ViT(llmstudy.vit.ViT)를 그대로 쓰고, 보이는 조각만 넣습니다.
디코더는 1.10의 인코더 블록 몇 층으로 만든 작은 트랜스포머입니다.

    from llmstudy.mae import MAE, pretrain_mae, vit_from_mae
    mae = MAE()                              # 2.2의 ViT를 인코더로, 조각 16개 가운데 75%를 가림
    pretrain_mae(mae, X, steps=12000)        # 정답 없이 그림만으로 사전학습
    model = vit_from_mae(mae)                # 인코더를 꺼내 분류용 ViT로 (출구는 새로)
"""
import numpy as np
import torch
from torch import nn

from llmstudy.transformer import EncoderBlock
from llmstudy.vit import ViT, patchify

__all__ = ["random_masking", "unpatchify", "MAE", "pretrain_mae", "vit_from_mae"]


def random_masking(batch_size, n_patches, ratio, generator=None):
    """그림마다 조각을 무작위로 골라 가린다.

    반환: (ids_keep, mask)
      ids_keep: (B, 보이는 조각 수) 남겨 둘 조각의 번호
      mask:     (B, N) 가린 조각은 1, 보이는 조각은 0
    """
    n_keep = int(round(n_patches * (1 - ratio)))
    ids = torch.rand(batch_size, n_patches, generator=generator).argsort(dim=1)   # 그림마다 조각 순서를 섞기
    ids_keep = ids[:, :n_keep]
    mask = torch.ones(batch_size, n_patches)
    mask.scatter_(1, ids_keep, 0.0)
    return ids_keep, mask


def unpatchify(patches, patch_size=7, image_size=28):
    """patchify의 반대: (B, N, P·P) → (B, 1, H, W). 흑백 그림만 다룬다."""
    B = len(patches)
    g, P = image_size // patch_size, patch_size
    x = patches.reshape(B, g, g, P, P).permute(0, 1, 3, 2, 4)                 # (B, 세로 조각, P, 가로 조각, P)
    return x.reshape(B, 1, image_size, image_size)


class MAE(nn.Module):
    """마스크 오토인코더: 조각의 일부만 인코더(ViT)에 넣고, 작은 디코더가 가린 조각의 픽셀을 복원한다.

    인코더: 보이는 조각 + [CLS]만 처리한다(가림 토큰은 넣지 않는다).
    디코더: 인코더 출력을 d_dec차원으로 바꾸고, 가린 자리에 가림 토큰을 채운 뒤 위치 임베딩을 더해
            인코더 블록 n_dec_layers층을 지나, 조각마다 픽셀 P·P개를 예측한다.
    손실: 가린 조각에서만 잰 평균 제곱 오차.
    """

    def __init__(self, encoder=None, d_dec=64, n_dec_layers=2, n_heads=4, d_ff=128, ratio=0.75, patch_size=7):
        super().__init__()
        self.encoder = encoder if encoder is not None else ViT(patch_size=patch_size, dropout=0.0)
        d = self.encoder.pos_embed.size(-1)
        self.n_patches = self.encoder.grid ** 2
        self.ratio, self.patch_size = ratio, patch_size
        self.dec_embed = nn.Linear(d, d_dec)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_dec))
        self.dec_pos = nn.Parameter(torch.randn(1, self.n_patches + 1, d_dec) * 0.02)
        self.dec_blocks = nn.ModuleList([EncoderBlock(d_dec, n_heads, d_ff, 0.0, pre_ln=True)
                                         for _ in range(n_dec_layers)])
        self.dec_norm = nn.LayerNorm(d_dec)
        self.pred = nn.Linear(d_dec, patch_size * patch_size)

    def encode(self, x, ids_keep):
        """보이는 조각만 인코더에 넣는다. 반환: (B, 1 + 보이는 조각 수, d)"""
        enc = self.encoder
        z = enc.patch_embed(x) + enc.pos_embed[:, 1:]                             # 조각마다 자기 위치를 더한 뒤
        z = torch.gather(z, 1, ids_keep[..., None].expand(-1, -1, z.size(-1)))    # 보이는 조각만 골라
        cls = (enc.cls_token + enc.pos_embed[:, :1]).expand(len(z), -1, -1)
        z = enc.drop(torch.cat([cls, z], dim=1))
        for block in enc.blocks:
            z = block(z, None)
        return enc.norm(z)

    def decode(self, latent, ids_keep):
        """인코더 출력과 가림 토큰으로 모든 조각의 픽셀을 예측한다. 반환: (B, N, P·P)"""
        B = len(latent)
        y = self.dec_embed(latent)
        full = self.mask_token.expand(B, self.n_patches, -1)                       # 모든 자리를 가림 토큰으로 채우고
        full = full.scatter(1, ids_keep[..., None].expand(-1, -1, y.size(-1)), y[:, 1:])   # 보이는 자리만 되돌려 놓기
        z = torch.cat([y[:, :1], full], dim=1) + self.dec_pos
        for block in self.dec_blocks:
            z = block(z, None)
        return self.pred(self.dec_norm(z)[:, 1:])

    def forward(self, x, ratio=None, generator=None):
        """반환: (손실, 예측 (B, N, P·P), 가림 표시 (B, N))"""
        ids_keep, mask = random_masking(len(x), self.n_patches, self.ratio if ratio is None else ratio, generator)
        pred = self.decode(self.encode(x, ids_keep), ids_keep)
        per_patch = ((pred - patchify(x, self.patch_size)) ** 2).mean(dim=-1)     # 조각마다 평균 제곱 오차
        loss = (per_patch * mask).sum() / mask.sum()                               # 가린 조각에서만
        return loss, pred, mask


def pretrain_mae(mae, X, steps, batch_size=256, lr=1.5e-3, weight_decay=0.05, seed=0, log_every=0):
    """정답 없이 그림 X만으로 MAE를 사전학습한다. 학습률은 처음 5% 동안 올렸다가 끝까지 내린다.

    log_every > 0이면 그 걸음마다의 평균 손실을 (걸음, 손실) 목록으로 돌려준다.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(mae.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    history, running = [], []
    for step in range(1, steps + 1):
        mae.train()
        idx = torch.randint(len(X), (batch_size,), generator=gen)
        loss, _, _ = mae(X[idx], generator=gen)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history


def vit_from_mae(mae, **vit_kwargs):
    """MAE의 인코더 가중치를 새 ViT에 옮긴다. 출구(head)는 사전학습하지 않았으므로 새로 만든 그대로 둔다."""
    model = ViT(**vit_kwargs)
    state = {k: v for k, v in mae.encoder.state_dict().items() if not k.startswith("head.")}
    model.load_state_dict(state, strict=False)
    return model
