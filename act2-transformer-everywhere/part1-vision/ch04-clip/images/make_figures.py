"""2.4 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part1-vision/ch04-clip/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig04)을 그립니다. MNIST 시험 데이터의 그림 몇 장을 쓰므로
llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
학습 결과 그림은 노트북 01과 02가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 그림 쪽은 주황, 글 쪽과 트랜스포머 몸통은 보라입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, ACCENT = "#6a4ce2", "#f47230"
DATA_SOFT = "#e4ddfb"
IMAGE_C, IMAGE_SOFT = ACCENT, "#fde3d6"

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


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                linespacing=1.4)


_MNIST = None


def digit(d, k=0):
    """MNIST 시험 데이터에서 숫자 d의 k번째 그림(0~1)."""
    global _MNIST
    if _MNIST is None:
        from llmstudy.data import load_mnist
        _MNIST = load_mnist("test")
    images, labels = _MNIST
    return images[np.flatnonzero(labels == d)[k]].astype(np.float64) / 255


def show(ax, img, x, y, size, ec=FADED, lw=0.8, z=2):
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x, x + size, y, y + size), interpolation="nearest",
              zorder=z)
    ax.add_patch(Rectangle((x, y), size, size, fill=False, ec=ec, lw=lw, zorder=z + 1))


# ---------------------------------------------------------------------------
def fig01_card_game():
    """비유: 그림과 설명 카드의 짝 맞추기. 연습을 되풀이하면 그림과 말이 같은 지도 위에 자리 잡는다."""
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 16.6)
    ax.set_ylim(-1.3, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")

    # ① 한 묶음의 카드: 그림 4장, 설명 카드 4장
    pics = [(7, 0), (2, 0), (0, 0), (4, 0)]
    cards = ["숫자 2", "굵은 일곱", "왼쪽으로 기운 사", "zero"]
    match = {0: 1, 1: 0, 2: 3, 3: 2}                  # 그림 i의 짝 = 카드 match[i]
    s = 0.95
    ys = [4.0, 2.85, 1.7, 0.55]
    for i, (d, k) in enumerate(pics):
        show(ax, digit(d, k), 0.4, ys[i] - 0.05, s, ec=IMAGE_C, lw=1.2)
    for j, text in enumerate(cards):
        box(ax, 4.6, ys[j] + 0.05, 2.1, 0.8, text, fc=DATA_SOFT, ec=DATA, fs=11)
    for i in range(4):
        for j in range(4):
            y1, y2 = ys[i] + 0.42, ys[j] + 0.45
            if match[i] == j:
                ax.plot([1.45, 4.55], [y1, y2], color=ACCENT, lw=2.4, zorder=3, solid_capstyle="round")
            else:
                ax.plot([1.45, 4.55], [y1, y2], color=FADED, lw=0.8, ls=(0, (2, 3)), zorder=1)
    ax.text(3.55, 5.15, "① 한 묶음 안에서 짝 맞추기", ha="center", fontsize=12, color=INK)
    ax.text(3.55, -0.55, "진짜 짝(주황)은 가깝게, 엉뚱한 짝(회색 점선)은 멀게", ha="center", fontsize=10.5,
            color=INK_2)

    arrow(ax, (7.3, 2.4), (8.6, 2.4), lw=1.8)
    ax.text(7.95, 2.7, "되풀이", ha="center", fontsize=10.5, color=INK_2)

    # ② 같은 지도 위의 그림과 말
    cx, cy, R = 12.4, 2.35, 2.75
    ax.add_patch(Circle((cx, cy), R, fc=NEUTRAL_FILL, ec="none", zorder=0))
    groups = [
        (7, (cx - 1.35, cy + 1.05), ["7", "일곱", "seven"]),
        (2, (cx + 1.1, cy + 1.2), ["2", "둘", "two"]),
        (0, (cx - 1.2, cy - 1.25), ["0", "영", "zero"]),
        (4, (cx + 1.15, cy - 1.15), ["4", "사", "four"]),
    ]
    for d, (gx, gy), words in groups:
        show(ax, digit(d, 1), gx - 0.85, gy - 0.3, 0.6, ec=IMAGE_C, lw=1.0, z=3)
        show(ax, digit(d, 2), gx - 0.7, gy - 0.85, 0.5, ec=IMAGE_C, lw=1.0, z=3)
        for m, w in enumerate(words):
            ax.text(gx + 0.15, gy + 0.22 - m * 0.36, w, ha="left", va="center", fontsize=10.5, color=DATA,
                    weight="bold", zorder=4)
    ax.text(cx, 5.15, "② 그림과 말이 같은 지도 위에", ha="center", fontsize=12, color=INK)
    ax.text(cx, -0.55, "같은 것을 가리키는 그림(주황)과 말(보라)이 가까이 모입니다", ha="center", fontsize=10.5,
            color=INK_2)
    save(fig, "fig01_card_game.png")


# ---------------------------------------------------------------------------
def fig02_two_encoders():
    """CLIP의 짜임새: 그림 인코더와 글 인코더가 같은 공간의 길이 1인 벡터를 낸다."""
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    ax.set_xlim(0, 17.2)
    ax.set_ylim(-0.9, 6.0)
    ax.set_aspect("equal")
    ax.axis("off")

    yi, yt = 3.9, 0.9                                    # 그림 줄, 글 줄의 아래 끝
    # 그림 줄
    show(ax, digit(7, 0), 0.2, yi, 1.3, ec=IMAGE_C, lw=1.3)
    ax.text(0.85, yi + 1.5, "그림", ha="center", fontsize=11, color=INK)
    arrow(ax, (1.7, yi + 0.65), (2.5, yi + 0.65))
    box(ax, 2.6, yi - 0.05, 3.4, 1.4, "그림 인코더\n(2.2의 ViT)", fc=IMAGE_SOFT, ec=IMAGE_C, fs=11)
    arrow(ax, (6.1, yi + 0.65), (6.9, yi + 0.65))
    box(ax, 7.0, yi + 0.2, 1.7, 0.9, "투영\n$W_I$", fc="white", ec=INK_2, fs=10.5)
    arrow(ax, (8.8, yi + 0.65), (9.6, yi + 0.65))
    for k in range(8):
        ax.add_patch(Rectangle((9.7 + k * 0.22, yi + 0.4), 0.2, 0.5, fc=IMAGE_C, ec="white", lw=0.6,
                               alpha=0.35 + 0.08 * (k % 4)))
    ax.text(10.58, yi + 1.15, r"$\mathbf{u}$ (길이 1)", ha="center", fontsize=11, color=IMAGE_C)

    # 글 줄
    box(ax, 0.0, yt + 0.25, 1.7, 0.8, "굵은 일곱", fc=DATA_SOFT, ec=DATA, fs=11)
    ax.text(0.85, yt + 1.3, "설명 글", ha="center", fontsize=11, color=INK)
    arrow(ax, (1.8, yt + 0.65), (2.5, yt + 0.65))
    box(ax, 2.6, yt - 0.05, 3.4, 1.4, "글 인코더\n(1.10의 인코더 블록)", fc=DATA_SOFT, ec=DATA, fs=11)
    arrow(ax, (6.1, yt + 0.65), (6.9, yt + 0.65))
    box(ax, 7.0, yt + 0.2, 1.7, 0.9, "투영\n$W_T$", fc="white", ec=INK_2, fs=10.5)
    arrow(ax, (8.8, yt + 0.65), (9.6, yt + 0.65))
    for k in range(8):
        ax.add_patch(Rectangle((9.7 + k * 0.22, yt + 0.4), 0.2, 0.5, fc=DATA, ec="white", lw=0.6,
                               alpha=0.35 + 0.08 * ((k + 2) % 4)))
    ax.text(10.58, yt - 0.05, r"$\mathbf{v}$ (길이 1)", ha="center", fontsize=11, color=DATA)

    # 공유 임베딩 공간: 단위원 위의 두 화살표
    cx, cy, R = 14.6, 2.75, 2.0
    ax.add_patch(Circle((cx, cy), R, fill=False, ec=FADED, lw=1.0, ls=(0, (3, 3))))
    a_u, a_v = np.deg2rad(62), np.deg2rad(38)
    arrow(ax, (cx, cy), (cx + R * np.cos(a_u), cy + R * np.sin(a_u)), color=IMAGE_C, lw=2.2)
    arrow(ax, (cx, cy), (cx + R * np.cos(a_v), cy + R * np.sin(a_v)), color=DATA, lw=2.2)
    ax.text(cx + 1.12 * R * np.cos(a_u) - 0.1, cy + 1.12 * R * np.sin(a_u), r"$\mathbf{u}$", fontsize=13,
            color=IMAGE_C, ha="center")
    ax.text(cx + 1.15 * R * np.cos(a_v) + 0.05, cy + 1.1 * R * np.sin(a_v), r"$\mathbf{v}$", fontsize=13,
            color=DATA, ha="center")
    th = np.linspace(a_v, a_u, 20)
    ax.plot(cx + 0.6 * np.cos(th), cy + 0.6 * np.sin(th), color=INK_2, lw=1.0)
    ax.text(cx + 0.78 * np.cos(np.deg2rad(50)), cy + 0.78 * np.sin(np.deg2rad(50)), r"$\theta$", fontsize=11,
            color=INK_2, ha="center", va="center")
    arrow(ax, (11.6, yi + 0.65), (12.7, cy + 1.2), color=FADED, lw=1.0)
    arrow(ax, (11.6, yt + 0.65), (12.7, cy - 0.9), color=FADED, lw=1.0)
    ax.text(cx, cy + R + 0.45, "공유 임베딩 공간", ha="center", fontsize=12, color=INK)
    ax.text(cx, cy - R - 0.5, r"유사도 $= \mathbf{u}\cdot\mathbf{v} = \cos\theta$", ha="center", fontsize=11.5,
            color=INK)
    ax.text(5.6, -0.75, "입구는 다르지만 출구는 같은 공간입니다. 짝이 맞는 그림과 글일수록 두 화살표의 각도가 좁아지도록 학습합니다.",
            ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig02_two_encoders.png")


# ---------------------------------------------------------------------------
def fig03_similarity_matrix():
    """N×N 유사도 행렬: 행마다(그림 → 글), 열마다(글 → 그림) 대각선이 정답인 N지선다."""
    S = np.array([[0.9, 0.2, 0.1], [0.3, 0.8, 0.4], [0.2, 0.5, 0.6]])
    tau = 0.1
    L = S / tau
    soft = lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum()  # noqa: E731
    row_p = np.array([soft(L[i])[i] for i in range(3)])
    col_p = np.array([soft(L[:, j])[j] for j in range(3)])
    texts = ["굵은 일곱", "숫자 2", "zero"]
    pics = [7, 2, 0]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(-3.4, 8.2)
    ax.set_ylim(-2.3, 5.5)
    ax.set_aspect("equal")
    ax.axis("off")
    c = 1.3                                                # 칸 크기
    x0, y0 = 0.0, 0.0
    for j, t in enumerate(texts):
        box(ax, x0 + j * c + 0.08, y0 + 3 * c + 0.25, c - 0.16, 0.6, t, fc=DATA_SOFT, ec=DATA, fs=10.5)
    for i, d in enumerate(pics):
        show(ax, digit(d, 0), x0 - 1.15, y0 + (2 - i) * c + 0.12, 1.0, ec=IMAGE_C, lw=1.1)
    for i in range(3):
        for j in range(3):
            diag = i == j
            ax.add_patch(Rectangle((x0 + j * c, y0 + (2 - i) * c), c, c, fc=IMAGE_SOFT if diag else "white",
                                   ec=ACCENT if diag else FADED, lw=2.0 if diag else 0.8, zorder=2 if diag else 1))
            ax.text(x0 + (j + 0.5) * c, y0 + (2.5 - i) * c, f"{S[i, j]:.1f}", ha="center", va="center", fontsize=13,
                    color=INK, weight="bold" if diag else "normal", zorder=3)
    ax.text(x0 + 1.5 * c, y0 + 3 * c + 1.35, r"설명 글 $T_j$ → 글 인코더 → $\mathbf{v}_j$", ha="center", fontsize=11,
            color=DATA)
    ax.text(x0 - 1.4, y0 + 1.5 * c, r"그림 $I_i$" + "\n→ " + r"$\mathbf{u}_i$", ha="right", va="center", fontsize=11,
            color=IMAGE_C, linespacing=1.5)

    # 오른쪽 설명
    tx = 4.6
    ax.text(tx, 3.9, r"칸마다 코사인 유사도 $\mathbf{u}_i \cdot \mathbf{v}_j$", fontsize=11, color=INK)
    ax.text(tx, 3.3, "대각선(주황) = 진짜 짝", fontsize=11, color=ACCENT)
    ax.text(tx, 2.45, r"행마다: 그림 → 글", fontsize=11, color=INK)
    ax.text(tx, 2.0, "각 그림이 3개의 글 가운데\n자기 짝을 고르는 3지선다", fontsize=10.5, color=INK_2, va="top",
            linespacing=1.4)
    ax.text(tx, 0.75, r"열마다: 글 → 그림", fontsize=11, color=INK)
    ax.text(tx, 0.3, "각 글이 3장의 그림 가운데\n자기 짝을 고르는 3지선다", fontsize=10.5, color=INK_2, va="top",
            linespacing=1.4)
    ax.text(x0 + 1.5 * c - 1.2, -0.75,
            rf"$\tau = {tau}$로 나눠 소프트맥스를 거치면 대각선의 확률은" + "\n"
            + f"행 방향 {row_p[0]:.3f}, {row_p[1]:.3f}, {row_p[2]:.3f} · 열 방향 {col_p[0]:.3f}, {col_p[1]:.3f}, {col_p[2]:.3f}",
            ha="center", va="top", fontsize=10.5, color=INK_2, linespacing=1.5)
    save(fig, "fig03_similarity_matrix.png")


# ---------------------------------------------------------------------------
def fig04_temperature():
    """온도 τ: 같은 유사도도 τ로 나눈 뒤 소프트맥스를 거치면 분포의 뾰족함이 달라진다."""
    sims = np.array([0.9, 0.7, 0.5, 0.2])
    labels = ["일곱", "하나", "아홉", "영"]
    taus = [1.0, 0.1, 0.01]
    titles = [r"$\tau = 1$: 고르게 퍼짐", r"$\tau = 0.1$", r"$\tau = 0.01$: 1등에 몰림"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for ax, tau, title in zip(axes, taus, titles):
        z = sims / tau
        p = np.exp(z - z.max())
        p /= p.sum()
        colors = [ACCENT] + [DATA] * 3
        bars = ax.bar(range(4), p, color=colors, width=0.62)
        for b, v in zip(bars, p):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=10, color=INK)
        ax.set_xticks(range(4), [f"{lab}\n({s:.1f})" for lab, s in zip(labels, sims)], fontsize=10)
        ax.set_title(title, fontsize=11.5)
        ax.set_ylim(0, 1.15)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("확률")
    fig.suptitle("손글씨 7 한 장과 설명 글 네 개: 괄호 안은 코사인 유사도, 막대는 소프트맥스(유사도 / τ)", fontsize=11.5,
                 y=1.04)
    plt.tight_layout()
    save(fig, "fig04_temperature.png")


if __name__ == "__main__":
    fig01_card_game()
    fig02_two_encoders()
    fig03_similarity_matrix()
    fig04_temperature()
