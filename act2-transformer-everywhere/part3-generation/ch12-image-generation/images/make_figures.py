"""2.12 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part3-generation/ch12-image-generation/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다. 노이즈를 더하고 걷어 내는 그림과 생성 결과는 노트북 01~02가 그립니다.
fig05의 두 경로는 개념을 보이려고 그린 2차원 장난감 예이고 실측이 아닙니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 3부(생성)의 주인공 색은 보라입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text, fc, ec=INK_2, fs=10, color=INK, weight="normal", lw=1.0, round_=True, **kw):
    style = "round,pad=0,rounding_size=0.08" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, **kw)


def fig01_families():
    """생성 모델의 네 갈래: VAE, GAN, 자기회귀, 확산."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    for ax in axes:
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4.2)
        ax.axis("off")
    ax = axes[0]
    ax.text(2, 3.95, "VAE (2013)", ha="center", fontsize=12, weight="bold")
    box(ax, 0.1, 2.0, 0.9, 0.9, "그림", NEUTRAL_FILL, fs=9)
    box(ax, 1.3, 2.05, 1.4, 0.8, "잠재 공간\nz ~ N(0, I)", DATA_SOFT, DATA, fs=9)
    box(ax, 3.0, 2.0, 0.9, 0.9, "그림", NEUTRAL_FILL, fs=9)
    arrow(ax, (1.0, 2.45), (1.3, 2.45), ms=9)
    arrow(ax, (2.7, 2.45), (3.0, 2.45), ms=9)
    ax.text(2, 1.45, "인코더로 누르고 디코더로 되살린다.\n생성: z를 뽑아 디코더에 넣는다", ha="center", fontsize=9, color=INK_2)
    ax.text(2, 0.5, "빠르지만 그림이 흐릿하기 쉽다", ha="center", fontsize=9.5, color=ACCENT)
    ax = axes[1]
    ax.text(2, 3.95, "GAN (2014)", ha="center", fontsize=12, weight="bold")
    box(ax, 0.1, 2.0, 1.3, 0.9, "생성자\n노이즈 → 그림", DATA_SOFT, DATA, fs=9)
    box(ax, 2.6, 2.0, 1.3, 0.9, "판별자\n진짜? 가짜?", ACCENT_SOFT, ACCENT, fs=9)
    arrow(ax, (1.4, 2.45), (2.6, 2.45), ms=9)
    ax.text(2, 1.45, "가짜를 만드는 쪽과 가려내는 쪽이\n겨루며 함께 배운다", ha="center", fontsize=9, color=INK_2)
    ax.text(2, 0.5, "선명하지만 학습이 불안정하다", ha="center", fontsize=9.5, color=ACCENT)
    ax = axes[2]
    ax.text(2, 3.95, "자기회귀 (DALL·E, 2021)", ha="center", fontsize=12, weight="bold")
    for i in range(6):
        fc = DATA if i < 4 else "white"
        ax.add_patch(Rectangle((0.3 + i * 0.58, 2.1), 0.5, 0.6, fc=fc, ec=DATA, lw=1))
    ax.text(0.3 + 4 * 0.58 + 0.25, 2.4, "?", ha="center", va="center", fontsize=12, color=DATA)
    ax.text(2, 1.45, "그림을 토큰(VQ-VAE)으로 바꾸고\nGPT처럼 하나씩 이어 쓴다(2.8)", ha="center", fontsize=9, color=INK_2)
    ax.text(2, 0.5, "글과 한 몸이 되기 쉽지만 느리다", ha="center", fontsize=9.5, color=ACCENT)
    ax = axes[3]
    ax.text(2, 3.95, "확산 (2015 → DDPM 2020)", ha="center", fontsize=12, weight="bold")
    rng = np.random.default_rng(0)
    for i, a in enumerate([1.0, 0.6, 0.25, 0.0]):
        img = rng.normal(size=(8, 8)) * (1 - a) + a * np.pad(np.eye(6)[::-1], 1)
        ax.imshow(img, extent=(0.2 + i * 0.95, 0.95 + i * 0.95, 2.0, 2.75), cmap="gray_r", aspect="auto")
    arrow(ax, (3.8, 1.85), (0.3, 1.85), color=DATA, ms=9)
    ax.text(2, 1.45, "노이즈에서 시작해 조금씩 노이즈를\n걷어 낸다(그 반대 과정을 배워서)", ha="center", fontsize=9, color=INK_2)
    ax.text(2, 0.5, "선명하고 다양하지만 단계가 많다", ha="center", fontsize=9.5, color=ACCENT)
    save(fig, "fig01_families.png")


def fig02_latent():
    """잠재 확산: 픽셀 대신 VAE가 누른 작은 잠재 공간에서 확산하고, 글은 크로스 어텐션으로 넣는다."""
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(0.2, 4.3, "잠재 확산(Stable Diffusion): 작게 눌러 둔 공간에서 그리고, 마지막에 펼친다", fontsize=12.5, weight="bold")
    box(ax, 0.2, 1.4, 1.7, 1.5, "노이즈\n64 × 64 × 4\n(잠재 공간)", NEUTRAL_FILL, fs=9.5)
    box(ax, 2.6, 1.2, 3.6, 1.9, "노이즈 걷어 내기 × 1~50단계\nU-Net 또는 DiT(트랜스포머)\n← 시간 단계 t", DATA_SOFT, DATA, fs=10)
    box(ax, 6.9, 1.4, 1.7, 1.5, "깨끗한 잠재\n64 × 64 × 4", DATA_SOFT, DATA, fs=9.5)
    box(ax, 9.3, 1.4, 1.5, 1.5, "VAE\n디코더", ACCENT_SOFT, ACCENT, fs=10)
    box(ax, 11.4, 1.2, 1.4, 1.9, "그림\n512 × 512 × 3", "white", INK_2, fs=9.5)
    for x0, x1 in [(1.9, 2.6), (6.2, 6.9), (8.6, 9.3), (10.8, 11.4)]:
        arrow(ax, (x0, 2.15), (x1, 2.15))
    box(ax, 1.9, 3.45, 5.0, 0.55, "글 '우주복을 입은 고양이' → 텍스트 인코더(CLIP, 2.4)", GOOD_SOFT, GOOD, fs=9.5)
    arrow(ax, (4.4, 3.45), (4.4, 3.1), color=GOOD, ms=10)
    ax.text(4.55, 3.22, "크로스 어텐션(1.10)", fontsize=9, color=GOOD)
    ax.text(0.2, 0.45, "512 × 512 × 3 = 786,432개의 수 대신 64 × 64 × 4 = 16,384개(48분의 1)에서 확산한다. VAE는 미리 따로 학습해 둔다.",
            fontsize=9.5, color=INK_2)
    save(fig, "fig02_latent.png")


def fig03_dit():
    """DiT: 2.2의 ViT에 시간 단계와 조건을 adaLN-Zero로 넣는다."""
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(0.2, 5.3, "DiT: 2.2의 ViT로 노이즈를 맞힌다 — 조건은 층 정규화를 조절해서(adaLN-Zero)", fontsize=12.5, weight="bold")
    box(ax, 0.2, 2.4, 1.5, 1.2, "노이즈 낀 그림\nx_t (28 × 28)", NEUTRAL_FILL, fs=9.5)
    box(ax, 2.2, 2.4, 1.5, 1.2, "조각 내기\n4 × 4 조각 49개\n→ 토큰", NEUTRAL_FILL, fs=9.5)
    box(ax, 4.2, 1.6, 4.2, 2.8, "", DATA_SOFT, DATA)
    ax.text(6.3, 4.15, "DiT 블록 × N", ha="center", fontsize=10.5, weight="bold", color=DATA)
    rows = ["층 정규화 → γ(c)·(·) + β(c)", "셀프 어텐션 → × α(c)", "층 정규화 → γ(c)·(·) + β(c)", "MLP → × α(c)"]
    for i, r in enumerate(rows):
        box(ax, 4.45, 3.55 - i * 0.48, 3.7, 0.38, r, "white", DATA if i % 2 else FADED, fs=8.8)
    box(ax, 9.0, 2.4, 1.6, 1.2, "선형층 →\n조각 되붙이기", NEUTRAL_FILL, fs=9.5)
    box(ax, 11.1, 2.4, 1.7, 1.2, "노이즈 예측\nε_θ(x_t, t, y)", ACCENT_SOFT, ACCENT, fs=9.5)
    for x0, x1 in [(1.7, 2.2), (3.7, 4.2), (8.4, 9.0), (10.6, 11.1)]:
        arrow(ax, (x0, 3.0), (x1, 3.0))
    box(ax, 4.2, 0.35, 4.2, 0.75, "조건 c = 시간 단계 t의 임베딩 + 숫자(클래스) y의 임베딩", GOOD_SOFT, GOOD, fs=9.5)
    arrow(ax, (6.3, 1.1), (6.3, 1.6), color=GOOD, ms=10)
    ax.text(8.6, 0.72, "c에서 블록마다 γ, β, α를 계산.\nα를 만드는 층을 0에서 시작하면\n처음에는 블록이 아무것도 안 함(Zero)", fontsize=9, color=INK_2, va="center")
    save(fig, "fig03_dit.png")


def fig04_cfg():
    """분류기 없는 가이던스: 조건 없는 예측에서 조건 있는 예측 쪽으로, 그 차이를 w배로 늘려 간다."""
    fig, ax = plt.subplots(figsize=(8.5, 5))
    o = np.array([0.0, 0.0])
    u = np.array([2.0, 1.0])
    c = np.array([3.0, 2.4])
    for w, col, lab in [(0, FADED, "w = 0: 조건 없이"), (1, DATA, "w = 1: 조건만"), (3, ACCENT, "w = 3: 차이를 3배로")]:
        p = u + w * (c - u)
        ax.annotate("", p, o, arrowprops=dict(arrowstyle="-|>", color=col, lw=2.2))
        ax.text(p[0] + 0.1, p[1], f"{lab}", fontsize=10, color=col, va="center")
    ax.annotate("", c, u, arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=1.6, ls="--"))
    ax.text((u[0] + c[0]) / 2 + 0.15, (u[1] + c[1]) / 2 - 0.15, "ε(x, y) − ε(x, ∅)\n= '숫자 y다움'의 방향", fontsize=9.5, color=GOOD)
    ax.plot([u[0], u[0] + 3 * (c - u)[0]], [u[1], u[1] + 3 * (c - u)[1]], color=FADED, ls=":", lw=1)
    ax.set_xlim(-0.3, 7.5)
    ax.set_ylim(-0.3, 6.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("분류기 없는 가이던스: ε̃ = ε(x, ∅) + w · (ε(x, y) − ε(x, ∅))", fontsize=11.5)
    save(fig, "fig04_cfg.png")


def fig05_flow():
    """확산(굽은 길, 많은 단계)과 플로 매칭(곧은 길, 적은 단계). 2차원 장난감 그림."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    rng = np.random.default_rng(3)
    noise = rng.normal(size=(12, 2)) * 0.9
    data = np.stack([np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False)) * 3 + 6,
                     np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False)) * 1.2 + 0.5], 1)
    for ax, title, curved in [(axes[0], "확산(DDPM): 노이즈를 조금씩 걷어 내는 굽은 길\n— 단계가 많이 필요하다", True),
                              (axes[1], "플로 매칭: 노이즈에서 데이터로 곧게 가는 길의\n속도를 배운다 — 적은 단계로 간다", False)]:
        for a, b in zip(noise, data):
            s = np.linspace(0, 1, 30)
            path = (1 - s)[:, None] * a + s[:, None] * b
            if curved:
                path = path + np.sin(np.pi * s)[:, None] * np.array([0.0, 1.6]) * np.sign(b[1] - 0.5 + 1e-9)
                path = path + rng.normal(scale=0.06, size=path.shape) * np.sin(np.pi * s)[:, None]
            ax.plot(path[:, 0], path[:, 1], color=DATA if not curved else ACCENT, lw=1, alpha=0.7)
        ax.scatter(noise[:, 0], noise[:, 1], color=FADED, s=25, zorder=3, label="노이즈 ~ N(0, I)")
        ax.scatter(data[:, 0], data[:, 1], color=INK, s=25, zorder=3, label="데이터(그림)")
        ax.set_title(title, fontsize=11)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.text(0.5, 0.02, "개념 그림(2차원 장난감 예, 실측 아님). 플로 매칭은 x0을 노이즈, x1을 데이터로 두고, x_t = (1 − t)·x0 + t·x1 위에서 속도 v ≈ x1 − x0을 학습",
             ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig05_flow.png")


if __name__ == "__main__":
    fig01_families()
    fig02_latent()
    fig03_dit()
    fig04_cfg()
    fig05_flow()
