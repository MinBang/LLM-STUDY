"""2.7 말하는 트랜스포머: 벡터 양자화, 잔차 벡터 양자화(RVQ), 코덱 토큰으로 숫자를 말하는 미니 코덱 언어 모델.

2.7 노트북(01_build_vector_quantization.ipynb, 02_build_codec_lm.ipynb)에서 만든 코드를 정리한 모듈입니다.

    from llmstudy.codec import train_rvq, rvq_encode, rvq_decode, CodecLM, train_codec_lm
    books = train_rvq(frames, n_stages=8, k=256)       # 로그 멜 프레임 → 코드북 8개
    codes = rvq_encode(frames, books)                  # (N, 8) 정수 토큰
    approx = rvq_decode(codes[:, :2], books)           # 앞의 두 단계만으로 되돌리기
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.attention import causal_mask
from llmstudy.transformer import EncoderBlock

__all__ = ["kmeans", "vq_encode", "vq_decode", "train_rvq", "rvq_encode", "rvq_decode", "to_24k", "to_16k",
           "encodec_encode", "encodec_decode", "CodecLM", "train_codec_lm"]


def _sq_dist(x, books):
    """(N, d)와 (K, d) 사이의 제곱 거리 (N, K)."""
    return (x * x).sum(1, keepdim=True) - 2 * x @ books.T + (books * books).sum(1)[None]


def vq_encode(x, codebook, batch_size=65536):
    """벡터 양자화: 벡터마다 코드북에서 가장 가까운 대표 벡터의 번호. x: (N, d) → (N,) 정수."""
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.cat([_sq_dist(x[i:i + batch_size], codebook).argmin(1) for i in range(0, len(x), batch_size)])


def vq_decode(idx, codebook):
    """번호 → 대표 벡터."""
    return codebook[idx]


def kmeans(x, k, iters=25, seed=0, history=None):
    """k-평균으로 코드북 학습(로이드 알고리즘). ① 가장 가까운 대표에 나누고 ② 대표를 그 무리의 평균으로 옮기기를 되풀이한다.

    x: (N, d). 반환: (k, d) 코드북. history에 리스트를 주면 단계마다의 평균 제곱 오차를 적어 둔다.
    빈 무리가 생기면 오차가 가장 큰 점으로 그 대표를 옮긴다.
    """
    x = torch.as_tensor(x, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    books = x[torch.randperm(len(x), generator=g)[:k]].clone()
    for _ in range(iters):
        idx = vq_encode(x, books)
        err = ((x - books[idx]) ** 2).sum(1)
        if history is not None:
            history.append(err.mean().item())
        sums = torch.zeros_like(books).index_add_(0, idx, x)
        counts = torch.bincount(idx, minlength=k).float()
        empty = counts == 0
        books = torch.where(empty[:, None], books, sums / counts.clamp(min=1)[:, None])
        if empty.any():
            far = err.topk(int(empty.sum())).indices
            books[empty] = x[far]
    return books


def train_rvq(x, n_stages, k, iters=25, seed=0):
    """잔차 벡터 양자화(RVQ) 학습: 단계마다 앞 단계가 남긴 오차(잔차)에 대해 k-평균 코드북을 학습한다."""
    r = torch.as_tensor(x, dtype=torch.float32).clone()
    books = []
    for s in range(n_stages):
        b = kmeans(r, k, iters, seed + s)
        r = r - b[vq_encode(r, b)]
        books.append(b)
    return books


def rvq_encode(x, books):
    """(N, d) → (N, 단계 수) 정수 토큰. 단계마다 남은 잔차를 양자화하고 뺀다."""
    r = torch.as_tensor(x, dtype=torch.float32).clone()
    codes = []
    for b in books:
        idx = vq_encode(r, b)
        r = r - b[idx]
        codes.append(idx)
    return torch.stack(codes, 1)


def rvq_decode(codes, books):
    """(N, s) 토큰 → (N, d). 앞의 s단계 대표 벡터를 더한다(s는 codes의 열 수)."""
    return sum(books[s][codes[:, s]] for s in range(codes.size(1)))


def to_24k(waves16):
    """16kHz 소리 (N, L) int16 또는 float → 24kHz float32 (N, 1.5L). EnCodec은 24kHz 소리를 받는다."""
    from scipy.signal import resample_poly
    x = np.asarray(waves16)
    x = x.astype(np.float32) / 32768 if x.dtype == np.int16 else x.astype(np.float32)
    return resample_poly(x, 3, 2, axis=-1).astype(np.float32)


def to_16k(audio24):
    """24kHz float (N, L) → 16kHz float32."""
    from scipy.signal import resample_poly
    return resample_poly(np.asarray(audio24, dtype=np.float32), 2, 3, axis=-1).astype(np.float32)


@torch.no_grad()
def encodec_encode(codec, waves16, bandwidth=1.5, batch_size=100):
    """16kHz 소리 (N, L) → EnCodec 토큰 (N, 코드북 수, 프레임 수). 1.5kbps면 코드북 2개, 1초에 프레임 75개."""
    out = []
    for i in range(0, len(waves16), batch_size):
        x = torch.tensor(to_24k(waves16[i:i + batch_size]))[:, None]
        out.append(codec.encode(x, bandwidth=bandwidth).audio_codes[0])
    return torch.cat(out)


@torch.no_grad()
def encodec_decode(codec, codes, batch_size=100):
    """EnCodec 토큰 (N, 코드북 수, 프레임 수) → 16kHz 소리 (N, L) float32. 앞의 코드북만 주면 그만큼만 써서 되돌린다."""
    out = []
    for i in range(0, len(codes), batch_size):
        out.append(codec.decode(codes[None, i:i + batch_size], [None]).audio_values[:, 0].numpy())
    return to_16k(np.concatenate(out))


class CodecLM(nn.Module):
    """숫자를 말하는 미니 코덱 언어 모델: [숫자 토큰] 다음에 EnCodec 토큰을 하나씩 이어 쓴다(GPT처럼 다음 토큰 맞히기).

    프레임마다 코드북 n_q개의 토큰을 차례로 펼쳐(프레임 1의 코드북 1, 코드북 2, 프레임 2의 코드북 1, …) 한 줄로 만든다.
    토큰 번호는 코드북마다 겹치지 않게 코드북 번호 × codebook_size를 더해 임베딩하고, 출력은 코드북마다 따로 둔 헤드로 낸다.
    몸통은 1.10의 인코더 블록에 인과 마스크(1.9)를 씌운 것, 곧 디코더 전용 트랜스포머다.
    """

    def __init__(self, n_q=2, codebook_size=1024, n_frames=75, n_labels=10, d_model=128, n_heads=4, n_layers=4,
                 d_ff=256, dropout=0.0):
        super().__init__()
        self.n_q, self.K, self.T = n_q, codebook_size, n_frames
        self.L = n_frames * n_q
        self.label = nn.Embedding(n_labels, d_model)
        self.tok = nn.Embedding(n_q * codebook_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.L + 1, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.heads = nn.ModuleList([nn.Linear(d_model, codebook_size) for _ in range(n_q)])
        self.register_buffer("mask", causal_mask(self.L + 1))

    def flatten(self, codes):
        """(B, n_q, T) 토큰 → (B, T × n_q) 한 줄. 코드북 번호만큼 번호를 밀어 둔다."""
        offset = (torch.arange(self.n_q, device=codes.device) * self.K)[None, :, None]
        return (codes + offset).transpose(1, 2).reshape(codes.size(0), -1)

    def forward(self, labels, flat):
        """labels: (B,) 숫자, flat: (B, n) 지금까지의 토큰 → (B, n + 1, K): 자리 i에서 i번째 토큰(코드북 i % n_q)의 점수."""
        x = torch.cat([self.label(labels)[:, None], self.tok(flat)], 1)
        n = x.size(1)
        x = self.drop(x + self.pos[:, :n])
        for block in self.blocks:
            x = block(x, self.mask[:n, :n])
        h = self.norm(x)
        out = h.new_empty(h.size(0), n, self.K)
        for q, head in enumerate(self.heads):
            out[:, q::self.n_q] = head(h[:, q::self.n_q])
        return out

    def loss(self, labels, codes):
        flat = self.flatten(codes)
        logits = self(labels, flat[:, :-1])
        target = codes.transpose(1, 2).reshape(codes.size(0), -1)
        return F.cross_entropy(logits.reshape(-1, self.K), target.reshape(-1))

    @torch.no_grad()
    def generate(self, labels, temperature=1.0, top_k=None, generator=None):
        """숫자마다 토큰 T × n_q개를 하나씩 뽑아 (B, n_q, T) EnCodec 토큰으로 돌려준다."""
        self.eval()
        flat = torch.zeros(len(labels), 0, dtype=torch.long, device=labels.device)
        for i in range(self.L):
            logits = self(labels, flat)[:, -1] / temperature
            if top_k:
                kth = logits.topk(top_k, -1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
            flat = torch.cat([flat, (nxt + (i % self.n_q) * self.K)[:, None]], 1)
        offset = (torch.arange(self.n_q, device=flat.device) * self.K)[None, :, None]
        return flat.reshape(len(labels), self.T, self.n_q).transpose(1, 2) - offset


def train_codec_lm(model, codes, labels, steps, batch_size=64, lr=2e-3, weight_decay=0.01, seed=0, log_every=0):
    """코덱 언어 모델 학습(다음 토큰 맞히기의 교차 엔트로피). codes: (N, n_q, T) 정수, labels: (N,). 반환: [(걸음, 평균 손실)]"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    codes, labels = torch.as_tensor(codes).long(), torch.as_tensor(labels).long()
    history, running = [], []
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(codes), (batch_size,), generator=gen)
        loss = model.loss(labels[idx], codes[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history
