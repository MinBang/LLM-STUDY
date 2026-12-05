"""2.2 비전 트랜스포머(ViT).

2.2 노트북(01_build_vit.ipynb)에서 만든 코드를 정리한 모듈입니다.
몸통은 1.10의 인코더 블록(llmstudy.transformer.EncoderBlock)을 Pre-LN 배치로 그대로 불러다 씁니다.
새로 만든 것은 입구(패치 임베딩, [CLS] 토큰, 위치 임베딩)와 출구(분류 헤드)뿐입니다.

    from llmstudy.vit import ViT
    model = ViT()                       # MNIST 28×28, 7×7 패치 16개 + [CLS]
    logits = model(x)                   # x: (B, 1, 28, 28) → (B, 10)
    attns = model.attention_maps()      # 층마다 (B, 헤드 수, 17, 17)
"""
import torch
from torch import nn

from llmstudy.transformer import EncoderBlock

__all__ = ["patchify", "PatchEmbedding", "ViT", "attention_rollout", "mean_attention_distance"]


def patchify(x, patch_size):
    """(B, C, H, W) 그림을 P×P 조각으로 잘라 한 줄로 늘어놓고, 조각마다 픽셀을 한 줄로 편다.

    반환: (B, N, C·P·P). N = (H/P)·(W/P)이고, 조각은 왼쪽 위에서 오른쪽으로, 위에서 아래로 늘어선다.
    """
    B, C, H, W = x.shape
    P = patch_size
    x = x.reshape(B, C, H // P, P, W // P, P)              # (B, C, 세로 조각, P, 가로 조각, P)
    x = x.permute(0, 2, 4, 1, 3, 5)                        # (B, 세로 조각, 가로 조각, C, P, P)
    return x.reshape(B, (H // P) * (W // P), C * P * P)


class PatchEmbedding(nn.Module):
    """조각을 한 줄로 편 벡터에 행렬 E를 곱해 d_model차원 토큰으로 만든다.

    '조각마다 같은 행렬을 곱하기'는 '필터 크기와 스트라이드가 모두 P인 합성곱'과 같은 계산이라
    nn.Conv2d로 구현한다. 반환: (B, N, d_model)
    """

    def __init__(self, patch_size=7, in_channels=1, d_model=64):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)      # (B, d, H/P, W/P) → (B, N, d)


class ViT(nn.Module):
    """비전 트랜스포머: 패치 임베딩 → [CLS] + 위치 임베딩 → 인코더 블록(Pre-LN) × n_layers → LN → 분류 헤드."""

    def __init__(self, image_size=28, patch_size=7, in_channels=1, n_classes=10, d_model=64, n_heads=4,
                 n_layers=4, d_ff=128, dropout=0.1):
        super().__init__()
        self.grid = image_size // patch_size                 # 한 변의 조각 수
        n_patches = self.grid ** 2
        self.patch_embed = PatchEmbedding(patch_size, in_channels, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def features(self, x):
        """마지막 층을 지난 모든 토큰 (B, 1 + N, d_model). 0번 자리가 [CLS]."""
        z = self.patch_embed(x)
        z = torch.cat([self.cls_token.expand(len(z), -1, -1), z], dim=1) + self.pos_embed
        z = self.drop(z)
        for block in self.blocks:
            z = block(z, None)                               # 마스크 없음: 모든 조각이 모든 조각을 본다
        return self.norm(z)

    def forward(self, x):
        return self.head(self.features(x)[:, 0])             # [CLS] 자리의 벡터로 분류

    def attention_maps(self):
        """마지막 forward에서 층마다 저장된 어텐션 가중치 목록. 각각 (B, 헤드 수, 1 + N, 1 + N).

        dropout이 섞이지 않도록 model.eval()로 forward한 뒤에 부른다.
        """
        return [block.attn for block in self.blocks]


def attention_rollout(attns, residual_weight=0.5):
    """어텐션 롤아웃(Abnar & Zuidema, 2020): 층마다의 어텐션을 이어 곱해, 출력 토큰이 입력 토큰에서
    정보를 얼마나 받았는지 어림한다.

    층마다 헤드를 평균한 A에 곁길(잔차 연결)을 반영해 Ā = (1 - w)·A + w·I로 바꾸고, 행의 합을 1로 맞춘 뒤
    아래층부터 곱한다: R = Ā_L ··· Ā_2 Ā_1.
    attns: 층마다 (B, h, S, S). 반환: (B, S, S)
    """
    R = None
    for A in attns:
        A = A.mean(dim=1)                                    # 헤드 평균 (B, S, S)
        A = (1 - residual_weight) * A + residual_weight * torch.eye(A.size(-1), device=A.device)
        A = A / A.sum(dim=-1, keepdim=True)
        R = A if R is None else A @ R
    return R


def mean_attention_distance(attn, grid, patch_size):
    """헤드마다 '조각이 평균 몇 픽셀 떨어진 조각을 보는가'(ViT 논문의 attention distance).

    attn: (B, h, 1 + N, 1 + N) 한 층의 어텐션. [CLS] 줄과 칸은 빼고, 조각 사이의 어텐션만 다시 합이 1이
    되게 맞춘 뒤, 조각 중심 사이의 거리(픽셀)로 가중평균한다. 반환: (h,)
    """
    a = attn[:, :, 1:, 1:]
    a = a / a.sum(dim=-1, keepdim=True)
    ys, xs = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    pos = torch.stack([ys.flatten(), xs.flatten()], dim=1).float() * patch_size      # (N, 2) 픽셀 좌표
    dist = torch.cdist(pos, pos).to(a.device)                                         # (N, N)
    return (a * dist).sum(dim=-1).mean(dim=(0, 2))
