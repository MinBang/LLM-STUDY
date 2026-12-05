"""2.5 소리를 숫자로: 스펙트로그램, 멜 필터뱅크, 말한 숫자 알아듣기.

2.5 노트북(01_build_spectrogram.ipynb, 02_build_keyword_spotting.ipynb)에서 만든 코드를 정리한 모듈입니다.

    from llmstudy.audio import log_mel_spectrogram, AudioTransformer, train_audio_classifier
    feats = log_mel_spectrogram(waves)          # (N, 16000) → (N, 98, 40): 프레임 98개, 멜 채널 40개
    model = AudioTransformer()                 # 프레임 4개(40ms)를 토큰 하나로: 토큰 24개 + [CLS]
    train_audio_classifier(model, feats, labels, steps=3000)
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.transformer import EncoderBlock

__all__ = ["SAMPLE_RATE", "to_float", "hann_window", "frames", "power_spectrogram", "hz_to_mel", "mel_to_hz",
           "mel_filterbank", "log_mel_spectrogram", "mfcc", "spec_augment", "AudioTransformer",
           "train_audio_classifier", "accuracy"]

SAMPLE_RATE = 16_000


def to_float(waves):
    """int16 소리 → -1~1 사이의 float32 텐서."""
    return torch.as_tensor(np.asarray(waves), dtype=torch.float32) / 32768.0


def hann_window(n):
    """해닝(Hann) 창: 가운데는 1, 양 끝은 0으로 부드럽게 줄어드는 종 모양."""
    k = torch.arange(n, dtype=torch.float32)
    return 0.5 - 0.5 * torch.cos(2 * math.pi * k / n)


def frames(x, win=400, hop=160):
    """(N, L) 소리를 창 길이 win, 간격 hop으로 잘라 (N, 프레임 수, win)으로. 프레임 수 = 1 + (L - win) // hop."""
    return x.unfold(-1, win, hop)


def power_spectrogram(x, win=400, hop=160, n_fft=512):
    """STFT의 크기 제곱. (N, L) → (N, 프레임 수, n_fft // 2 + 1). 창에 해닝 창을 곱하고 n_fft로 0을 덧대어 FFT."""
    fr = frames(x, win, hop) * hann_window(win)
    spec = torch.fft.rfft(fr, n=n_fft)
    return spec.real ** 2 + spec.imag ** 2


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(n_mels=40, n_fft=512, sample_rate=SAMPLE_RATE, fmin=0.0, fmax=None):
    """멜 필터뱅크: (n_fft // 2 + 1, n_mels) 행렬. 멜 눈금에서 같은 간격으로 놓은 세모꼴 필터들."""
    fmax = sample_rate / 2 if fmax is None else fmax
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)   # 필터의 왼쪽 끝, 꼭대기, 오른쪽 끝
    hz_points = mel_to_hz(mel_points)
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)                     # FFT 칸마다의 주파수(Hz)
    fb = np.zeros((len(bins), n_mels))
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (bins - left) / (center - left)
        down = (right - bins) / (right - center)
        fb[:, m] = np.clip(np.minimum(up, down), 0, None)
    return torch.tensor(fb, dtype=torch.float32)


def log_mel_spectrogram(waves, n_mels=40, win=400, hop=160, n_fft=512, batch_size=2000):
    """int16 또는 float 소리 (N, L) → 로그 멜 스펙트로그램 (N, 프레임 수, n_mels)."""
    fb = mel_filterbank(n_mels, n_fft)
    out = []
    for i in range(0, len(waves), batch_size):
        x = waves[i:i + batch_size]
        x = to_float(x) if not torch.is_tensor(x) or x.dtype != torch.float32 else x
        out.append(torch.log(power_spectrogram(x, win, hop, n_fft) @ fb + 1e-6))
    return torch.cat(out)


def mfcc(log_mel, n_mfcc=13):
    """로그 멜 스펙트로그램 (..., n_mels) → MFCC (..., n_mfcc). 멜 채널 축으로 DCT-II(직교 정규화)를 한다."""
    n = log_mel.size(-1)
    k = torch.arange(n_mfcc, dtype=torch.float32)[:, None]
    m = torch.arange(n, dtype=torch.float32)[None, :]
    dct = torch.cos(math.pi * k * (2 * m + 1) / (2 * n)) * math.sqrt(2 / n)
    dct[0] /= math.sqrt(2)
    return log_mel @ dct.T


def spec_augment(x, freq_mask=8, time_mask=20, n_masks=2, generator=None):
    """SpecAugment: 그림마다 주파수 띠와 시간 띠를 무작위로 n_masks개씩 가려 평균값으로 채운다. x: (B, T, F)."""
    x = x.clone()
    B, T, Fq = x.shape
    fill = x.mean()
    for b in range(B):
        for _ in range(n_masks):
            f = int(torch.randint(0, freq_mask + 1, (1,), generator=generator))
            f0 = int(torch.randint(0, Fq - f + 1, (1,), generator=generator))
            x[b, :, f0:f0 + f] = fill
            t = int(torch.randint(0, time_mask + 1, (1,), generator=generator))
            t0 = int(torch.randint(0, T - t + 1, (1,), generator=generator))
            x[b, t0:t0 + t, :] = fill
    return x


class AudioTransformer(nn.Module):
    """시간 조각 하나를 토큰 하나로: 프레임 stack개(기본 4개, 40ms)를 이어 붙여 선형 층으로 d_model차원 토큰을 만들고,
    [CLS] + 위치 임베딩 → 인코더 블록(Pre-LN) × n_layers → [CLS]로 분류한다. 2.2의 ViT를 시간 축으로 옮긴 꼴."""

    def __init__(self, n_in=40, n_frames=98, stack=4, n_classes=10, d_model=64, n_heads=4, n_layers=4, d_ff=128,
                 dropout=0.1):
        super().__init__()
        self.stack = stack
        self.n_tokens = n_frames // stack
        self.inp = nn.Linear(n_in * stack, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens + 1, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def tokens(self, x):
        """(B, 프레임 수, n_in) → (B, 토큰 수, n_in × stack): 이웃한 프레임 stack개를 한 줄로 잇는다(남는 프레임은 버림)."""
        B, T, Fq = x.shape
        T = self.n_tokens * self.stack
        return x[:, :T].reshape(B, self.n_tokens, self.stack * Fq)

    def features(self, x):
        z = self.inp(self.tokens(x))
        z = torch.cat([self.cls_token.expand(len(z), -1, -1), z], dim=1) + self.pos_embed
        z = self.drop(z)
        for block in self.blocks:
            z = block(z, None)
        return self.norm(z)

    def forward(self, x):
        return self.head(self.features(x)[:, 0])


@torch.no_grad()
def accuracy(model, X, Y, batch_size=1000):
    model.eval()
    pred = torch.cat([model(X[i:i + batch_size]).argmax(1) for i in range(0, len(X), batch_size)])
    return 100 * (pred == Y).float().mean().item()


def train_audio_classifier(model, X, Y, steps, batch_size=128, lr=2e-3, weight_decay=0.01, augment=None, seed=0,
                           log_every=0):
    """소리 분류기 학습. 걸음마다 batch_size개를 뽑고, augment가 있으면 그 배치에 적용한다(예: spec_augment).

    입력 X는 학습 데이터 전체로 미리 평균 0, 표준편차 1로 맞춰 두는 것을 권한다.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    history, running = [], []
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(len(X), (batch_size,), generator=gen)
        x = X[idx]
        if augment is not None:
            x = augment(x, generator=gen)
        loss = F.cross_entropy(model(x), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history
