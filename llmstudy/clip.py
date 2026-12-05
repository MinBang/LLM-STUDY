"""2.4 미니 CLIP: 손글씨 숫자 그림과 한국어 설명 글을 한 공간에 놓기.

2.4 노트북(01_build_mini_clip.ipynb)에서 만든 코드를 정리한 모듈입니다.
그림 인코더는 2.2의 ViT, 글 인코더는 1.10의 인코더 블록으로 만든 작은 트랜스포머입니다.
MNIST에는 설명 글이 없으므로, 숫자와 획의 굵기·기울기로 설명 글을 지어 붙입니다.

    from llmstudy.clip import MiniCLIP, caption_vocab, stroke_attributes, train_clip
    vocab = caption_vocab()
    thick, slant = stroke_attributes(Xtr, Ytr)
    model = MiniCLIP(len(vocab))
    train_clip(model, vocab, Xtr, Ytr, thick, slant, steps=3000)
"""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.attention import padding_mask
from llmstudy.transformer import EncoderBlock
from llmstudy.vision import MNIST_MEAN, MNIST_STD
from llmstudy.vit import ViT

__all__ = ["NAMES", "NAME_FORMS", "THICK", "SLANT", "stroke_attributes", "make_caption", "CharVocab",
           "caption_vocab", "TextEncoder", "MiniCLIP", "clip_loss", "train_clip", "image_embeddings",
           "text_embeddings"]

# 숫자 이름 네 가지 꼴: 아라비아 숫자, 한자어, 고유어(0은 '공'), 영어
NAMES = {
    0: ["0", "영", "공", "zero"], 1: ["1", "일", "하나", "one"], 2: ["2", "이", "둘", "two"],
    3: ["3", "삼", "셋", "three"], 4: ["4", "사", "넷", "four"], 5: ["5", "오", "다섯", "five"],
    6: ["6", "육", "여섯", "six"], 7: ["7", "칠", "일곱", "seven"], 8: ["8", "팔", "여덟", "eight"],
    9: ["9", "구", "아홉", "nine"],
}
NAME_FORMS = ["아라비아 숫자", "한자어", "고유어", "영어"]
THICK = {0: "가는", 2: "굵은"}                       # 굵기를 숫자마다 세 등분: 0 가늚, 1 보통(말하지 않음), 2 굵음
SLANT = {0: "왼쪽으로 기운", 2: "오른쪽으로 기운"}     # 기울기도 세 등분
HEADS = ["", "숫자 ", "손으로 쓴 "]
MAX_LEN = 24


def stroke_attributes(X, Y):
    """그림마다 획의 굵기와 기울기를 숫자별 세 등분(0, 1, 2)으로 나눈다.

    굵기: 잉크(밝기)의 합. 기울기: 위로 갈수록 오른쪽으로 치우치는 정도(잉크 분포의 공분산 / 세로 분산).
    반환: (thick, slant), 둘 다 (N,) long 텐서
    """
    img = (X[:, 0] * MNIST_STD + MNIST_MEAN).clamp(0, 1)            # (N, 28, 28), 잉크 0~1
    ink = img.sum((1, 2))
    ys, xs = torch.meshgrid(torch.arange(28.0), torch.arange(28.0), indexing="ij")
    cx = (img * xs).sum((1, 2)) / ink
    cy = (img * ys).sum((1, 2)) / ink
    dx, dy = xs - cx[:, None, None], ys - cy[:, None, None]
    lean = -(img * dx * dy).sum((1, 2)) / (img * dy ** 2).sum((1, 2))  # 위(작은 y)로 갈수록 오른쪽이면 +
    thick = torch.zeros(len(X), dtype=torch.long)
    slant = torch.zeros(len(X), dtype=torch.long)
    for d in range(10):
        idx = Y == d
        for value, out in ((ink, thick), (lean, slant)):
            q1, q2 = torch.quantile(value[idx], torch.tensor([1 / 3, 2 / 3]))
            out[idx] = (value[idx] > q1).long() + (value[idx] > q2).long()
    return thick, slant


def make_caption(digit, thick, slant, rng, hide_thick=False):
    """그림 한 장의 설명 글을 무작위로 짓는다. 예: '오른쪽으로 기운 굵은 숫자 일곱'.

    기울기와 굵기는 보통이 아닐 때만, 각각 반반의 확률로 말한다. hide_thick이면 굵기는 말하지 않는다.
    """
    words = []
    if slant in SLANT and rng.random() < 0.5:
        words.append(SLANT[slant])
    if thick in THICK and not hide_thick and rng.random() < 0.5:
        words.append(THICK[thick])
    head = rng.choice(HEADS)
    name = rng.choice(NAMES[digit])
    if head == "손으로 쓴 ":                                          # '손으로 쓴 굵은 7'처럼 맨 앞에
        return " ".join(["손으로 쓴"] + words + [name])
    return " ".join(words + [head + name])                          # '굵은 숫자 7', '굵은 7'


class CharVocab:
    """글자 단위 어휘집. 0 = [PAD], 1 = [CLS], 2 = [UNK]."""

    def __init__(self, texts):
        self.itos = ["[PAD]", "[CLS]", "[UNK]"] + sorted(set("".join(texts)))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, texts, max_len=MAX_LEN):
        """글 목록 → (번호 (B, max_len), 길이 (B,)). 맨 앞에 [CLS]를 붙인다."""
        ids = torch.zeros(len(texts), max_len, dtype=torch.long)
        lengths = []
        for i, text in enumerate(texts):
            seq = [1] + [self.stoi.get(c, 2) for c in text][: max_len - 1]
            ids[i, : len(seq)] = torch.tensor(seq)
            lengths.append(len(seq))
        return ids, torch.tensor(lengths)


def caption_vocab():
    """지을 수 있는 모든 설명 글에 나오는 글자로 어휘집을 만든다."""
    words = [w for names in NAMES.values() for w in names] + list(THICK.values()) + list(SLANT.values()) + HEADS
    return CharVocab([" ".join(words)])


class TextEncoder(nn.Module):
    """글 인코더: 글자 임베딩 + 학습하는 위치 임베딩 → 인코더 블록(Pre-LN) × n_layers → [CLS] 벡터."""

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_len=MAX_LEN, dropout=0.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, ids, lengths):
        z = self.embed(ids) + self.pos[:, : ids.size(1)]
        mask = padding_mask(lengths, ids.size(1))                    # 빈자리([PAD])는 보지 않는다
        for block in self.blocks:
            z = block(z, mask)
        return self.norm(z)[:, 0]                                    # [CLS] 자리, (B, d_model)


class MiniCLIP(nn.Module):
    """그림 인코더(2.2의 ViT)와 글 인코더를 같은 d_embed차원 공간으로 잇는다."""

    def __init__(self, vocab_size, d_embed=64, temperature=0.07, learn_temperature=True):
        super().__init__()
        self.image_encoder = ViT(dropout=0.0)
        self.text_encoder = TextEncoder(vocab_size)
        self.image_proj = nn.Linear(64, d_embed, bias=False)
        self.text_proj = nn.Linear(64, d_embed, bias=False)
        log_scale = torch.tensor(math.log(1 / temperature))
        if learn_temperature:
            self.logit_scale = nn.Parameter(log_scale)               # CLIP처럼 1/τ의 로그를 학습한다
        else:
            self.register_buffer("logit_scale", log_scale)

    @property
    def temperature(self):
        return 1 / self.logit_scale.exp().item()

    def encode_image(self, x):
        return F.normalize(self.image_proj(self.image_encoder.features(x)[:, 0]), dim=-1)

    def encode_text(self, ids, lengths):
        return F.normalize(self.text_proj(self.text_encoder(ids, lengths)), dim=-1)

    def forward(self, x, ids, lengths):
        """그림 B장과 설명 B개 → (B, B) 점수 행렬 s_ij = u_i · v_j / τ."""
        u, v = self.encode_image(x), self.encode_text(ids, lengths)
        return self.logit_scale.exp().clamp(max=100) * u @ v.T


def clip_loss(logits):
    """대칭 InfoNCE: 행(그림 → 글)과 열(글 → 그림) 모두에서 대각선이 정답인 분류."""
    target = torch.arange(len(logits))
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def train_clip(model, vocab, X, Y, thick, slant, steps, batch_size=256, lr=1e-3, weight_decay=0.05, seed=0,
               hide=None, log_every=0):
    """미니 CLIP 학습. 걸음마다 그림 batch_size장을 뽑아 설명 글을 새로 짓는다.

    hide=(숫자, 굵기)이면 그 숫자의 그 굵기 그림에는 굵기를 말하지 않는다(처음 보는 조합 실험).
    log_every > 0이면 (걸음, 평균 손실, 온도) 목록을 돌려준다.
    """
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    history, running = [], []
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(X), (batch_size,), generator=gen)
        captions = [make_caption(int(Y[i]), int(thick[i]), int(slant[i]), rng,
                                 hide_thick=hide is not None and (int(Y[i]), int(thick[i])) == tuple(hide))
                    for i in idx]
        ids, lengths = vocab.encode(captions)
        loss = clip_loss(model(X[idx], ids, lengths))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running)), model.temperature))
            running = []
    return history


@torch.no_grad()
def image_embeddings(model, X, batch_size=1000):
    model.eval()
    return torch.cat([model.encode_image(X[i:i + batch_size]) for i in range(0, len(X), batch_size)])


@torch.no_grad()
def text_embeddings(model, vocab, texts):
    model.eval()
    return model.encode_text(*vocab.encode(texts))
