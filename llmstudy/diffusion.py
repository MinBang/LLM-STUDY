"""2.12 그림을 그리는 트랜스포머: 노이즈 스케줄, 순방향 과정, 미니 DiT(adaLN-Zero), 노이즈 예측 학습, DDPM·DDIM 샘플링과 CFG.

2.12 노트북(01_build_mini_dit.ipynb)에서 만든 코드를 정리한 모듈입니다. 그림은 [-1, 1] 범위의 (N, 1, 28, 28)입니다.

    from llmstudy.diffusion import Schedule, MiniDiT, train_diffusion, ddim_sample
    sched = Schedule(T=1000)
    model = MiniDiT()
    train_diffusion(model, sched, X, Y, steps=6000)
    images = ddim_sample(model, sched, labels=torch.tensor([7] * 16), steps=50, w=2.0)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["Schedule", "timestep_embedding", "DiTBlock", "MiniDiT", "train_diffusion", "ddpm_sample", "ddim_sample",
           "to_unit", "from_unit"]


class Schedule:
    """노이즈 스케줄. kind="linear"면 β_t가 beta_1에서 beta_T까지 고르게 늘어나고(DDPM), kind="cosine"이면
    ᾱ_t = cos²((t/T + s)/(1 + s) · π/2)를 따라 중간 세기의 노이즈에 걸음을 더 쓴다(Nichol & Dhariwal, 2021).
    어느 쪽이든 ᾱ_t = Π(1 − β_s)."""

    def __init__(self, T=1000, beta_1=1e-4, beta_T=0.02, kind="linear", s=0.008):
        self.T, self.kind = T, kind
        if kind == "cosine":
            steps = torch.arange(T + 1, dtype=torch.float64) / T
            f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
            self.betas = (1 - f[1:] / f[:-1]).clamp(max=0.999).float()
        else:
            self.betas = torch.linspace(beta_1, beta_T, T)
        self.alphas = 1 - self.betas
        self.alpha_bar = torch.cumprod(self.alphas, 0)

    def q_sample(self, x0, t, eps):
        """순방향 과정을 한 번에: x_t = √ᾱ_t x_0 + √(1 − ᾱ_t) ε. t는 0부터 T − 1까지의 번호(그림마다 하나)."""
        a = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * eps


def timestep_embedding(t, dim, max_period=10000):
    """시간 단계 t(정수)를 1.10의 사인파 위치 인코딩처럼 dim차원 벡터로."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """DiT 블록(adaLN-Zero): 조건 c에서 블록마다 shift, scale, gate를 6개 계산해
    x ← x + gate₁ · Attn(LN(x)·(1 + scale₁) + shift₁), x ← x + gate₂ · MLP(LN(x)·(1 + scale₂) + shift₂).
    조건을 바꾸는 선형층은 0에서 시작하므로, 처음에는 블록이 아무것도 하지 않는(항등) 상태다."""

    def __init__(self, d, n_heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(approximate="tanh"), nn.Linear(mlp_ratio * d, d))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.ada(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_a, scale_a)                 # γ = 1 + scale, β = shift
        x = x + gate_a.unsqueeze(1) * self.attn(h, h, h, need_weights=False)[0]
        h = modulate(self.norm2(x), shift_m, scale_m)
        return x + gate_m.unsqueeze(1) * self.mlp(h)


class MiniDiT(nn.Module):
    """미니 DiT: 28×28 그림을 4×4 조각 49개로 잘라(2.2의 ViT처럼) 토큰으로 만들고, 시간 단계와 숫자(클래스)를
    더한 조건 c로 adaLN-Zero 블록을 조절해, 그림에 섞인 노이즈 ε를 맞힌다. 클래스 n_classes번은 '조건 없음'(∅)이다."""

    def __init__(self, img=28, patch=4, channels=1, d=128, depth=6, n_heads=4, n_classes=10):
        super().__init__()
        self.img, self.patch, self.channels, self.n_classes = img, patch, channels, n_classes
        self.grid = img // patch
        self.embed = nn.Conv2d(channels, d, patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, self.grid ** 2, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.y_embed = nn.Embedding(n_classes + 1, d)
        self.blocks = nn.ModuleList([DiTBlock(d, n_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, patch * patch * channels)
        for layer in [self.final_ada[1], self.out]:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def unpatchify(self, x):
        B, p, g, C = x.shape[0], self.patch, self.grid, self.channels
        x = x.view(B, g, g, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return x.reshape(B, C, g * p, g * p)

    def forward(self, x, t, y):
        """x: (B, C, H, W) 노이즈 낀 그림, t: (B,) 시간 단계, y: (B,) 숫자(n_classes면 조건 없음) → (B, C, H, W) 노이즈 예측."""
        h = self.embed(x).flatten(2).transpose(1, 2) + self.pos          # (B, 49, d)
        c = self.t_mlp(timestep_embedding(t, 256)) + self.y_embed(y)     # (B, d)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_ada(c).chunk(2, dim=-1)
        return self.unpatchify(self.out(modulate(self.norm(h), shift, scale)))


def train_diffusion(model, sched, X, Y, steps, batch_size=128, lr=1e-3, p_uncond=0.1, seed=0, log_every=0, target="eps"):
    """노이즈 예측 학습: 그림 x_0, 무작위 시간 단계 t, 노이즈 ε로 x_t를 만들고 ‖ε − ε_θ(x_t, t, y)‖²를 줄인다.
    p_uncond의 확률로 숫자를 '조건 없음'으로 바꿔, 한 모델이 조건 있는/없는 예측을 모두 배우게 한다(CFG용).
    X는 [-1, 1] 범위의 (N, 1, 28, 28). 반환: [(걸음, 평균 손실)]."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    lr_sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    history, running = [], []
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(len(X), (batch_size,), generator=gen)
        x0, y = X[idx], Y[idx].clone()
        y[torch.rand(batch_size, generator=gen) < p_uncond] = model.n_classes
        t = torch.randint(sched.T, (batch_size,), generator=gen)
        eps = torch.randn(x0.shape, generator=gen)
        loss = F.mse_loss(model(sched.q_sample(x0, t, eps), t, y), eps if target == "eps" else x0)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lr_sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    model.eval()
    return history


@torch.no_grad()
def guided_eps(model, x, t, y, w, sched=None, target="eps"):
    """분류기 없는 가이던스: ε̃ = ε(x, ∅) + w (ε(x, y) − ε(x, ∅)). w = 1이면 조건만, w = 0이면 조건 없이.
    target="x0"으로 학습한 모델이면 예측한 원본 x̂_0을 ε̂ = (x_t − √ᾱ_t x̂_0) / √(1 − ᾱ_t)로 바꿔 쓴다."""
    if w == 1:
        out = model(x, t, y)
    else:
        null = torch.full_like(y, model.n_classes)
        o_c, o_u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).chunk(2)
        out = o_u + w * (o_c - o_u)
    if target == "eps":
        return out
    ab = sched.alpha_bar[t].view(-1, 1, 1, 1)
    return (x - ab.sqrt() * out) / (1 - ab).sqrt()


@torch.no_grad()
def ddpm_sample(model, sched, labels, w=1.0, generator=None, keep=(), target="eps"):
    """DDPM 샘플링: x_T ~ N(0, I)에서 시작해 t = T − 1, …, 0마다
    x_{t−1} = (x_t − β_t / √(1 − ᾱ_t) · ε̃) / √α_t + √β_t · z (t > 0일 때만 z ~ N(0, I)).
    keep에 든 시간 단계의 x_t와 그때 예측한 x_0를 함께 돌려준다."""
    model.eval()
    n = len(labels)
    x = torch.randn((n, model.channels, model.img, model.img), generator=generator)
    traj = {}
    for i in reversed(range(sched.T)):
        t = torch.full((n,), i, dtype=torch.long)
        eps = guided_eps(model, x, t, labels, w, sched, target)
        a, ab, b = sched.alphas[i], sched.alpha_bar[i], sched.betas[i]
        if i in keep:
            traj[i] = (x.clone(), ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1))
        x = (x - b / (1 - ab).sqrt() * eps) / a.sqrt()
        if i > 0:
            x = x + b.sqrt() * torch.randn(x.shape, generator=generator)
    return x.clamp(-1, 1), traj


@torch.no_grad()
def ddim_sample(model, sched, labels, steps=50, w=1.0, generator=None, keep=(), target="eps"):
    """DDIM 샘플링(η = 0, 결정적): T개 가운데 steps개의 시간 단계만 골라 건너뛴다.
    x_0을 예측하고 x̂_0 = (x_t − √(1 − ᾱ_t) ε̃) / √ᾱ_t, 다음 단계로 x_s = √ᾱ_s x̂_0 + √(1 − ᾱ_s) ε̃."""
    model.eval()
    n = len(labels)
    x = torch.randn((n, model.channels, model.img, model.img), generator=generator)
    ts = torch.linspace(sched.T - 1, 0, steps).round().long().tolist()
    traj = {}
    for j, i in enumerate(ts):
        t = torch.full((n,), i, dtype=torch.long)
        eps = guided_eps(model, x, t, labels, w, sched, target)
        ab = sched.alpha_bar[i]
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()                     # 자른 x̂_0과 맞도록 ε를 다시 계산
        if i in keep:
            traj[i] = (x.clone(), x0.clone())
        if j + 1 < len(ts):
            ab_next = sched.alpha_bar[ts[j + 1]]
            x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        else:
            x = x0
    return x, traj


def to_unit(images):
    """[-1, 1] → [0, 1]."""
    return (images + 1) / 2


def from_unit(images):
    """[0, 1] → [-1, 1]."""
    return images * 2 - 1
