"""1.8 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch08-attention/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig04)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig05~fig07은 01 노트북, fig08~fig10은 02 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"
SOFT = "#f1eefd"     # DATA_LIGHT를 흰색에 옅게 섞은 바탕색
FADED = "#b3b3b3"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})

# README 3절의 숫자 예시: 원문 네 단어의 은닉 상태(2칸)와 디코더 상태
WORDS = ["철수는", "영희에게", "사과를", "건넸다"]
H = np.array([[1.0, 0.0], [1.0, -1.0], [2.0, 1.0], [0.0, 1.0]])
S = np.array([1.0, 1.0])
E = H @ S                                   # 점수 [1, 0, 3, 1]
ALPHA = np.exp(E) / np.exp(E).sum()         # 가중치 [0.10, 0.04, 0.76, 0.10]
C = ALPHA @ H                               # 문맥 벡터 [1.65, 0.82]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def highlight(a):
    """가중치 a(0~1)만큼 진한 형광펜 색."""
    r, g, b, _ = to_rgba(ACCENT)
    return (r, g, b, 0.08 + 0.85 * a)


# ---------------------------------------------------------------------------
def fig01_one_memo_vs_all_memos():
    """1.7은 마지막 메모 한 장만, 1.8은 모든 메모를 펼쳐 놓고 형광펜을 칠해 섞는다."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.9))
    ex = [0.8 + 1.5 * i for i in range(4)]
    dx = 9.6
    y = 1.0
    for ax in axes:
        ax.set_xlim(-0.2, 11.6)
        ax.set_ylim(-1.15, 2.75)
        ax.axis("off")

    def encoder(ax, fills, edge_colors):
        for i, (x, w) in enumerate(zip(ex, WORDS)):
            box(ax, x - 0.45, y - 0.3, 0.9, 0.6, r"$\mathbf{h}_%d$" % (i + 1), fc=fills[i], ec=edge_colors[i], fs=12)
            arrow(ax, (x, y - 0.95), (x, y - 0.3), color=INK_2, lw=1.0, ms=9)
            ax.text(x, y - 1.1, w, ha="center", va="center", fontsize=11, color=INK)
            if i:
                arrow(ax, (ex[i - 1] + 0.45, y), (x - 0.45, y), color=DATA_COLOR, lw=1.3)

    def decoder(ax, label):
        box(ax, dx - 0.5, y - 0.3, 1.0, 0.6, r"$\mathbf{s}_5$", fc="white", ec=DATA_COLOR, fs=12)
        arrow(ax, (dx, y - 0.95), (dx, y - 0.3), color=INK_2, lw=1.0, ms=9)
        ax.text(dx, y - 1.1, "an (앞에 쓴 토큰)", ha="center", va="center", fontsize=10, color=INK_2)
        arrow(ax, (dx, y + 0.3), (dx, y + 0.95), color=DATA_COLOR, lw=1.1, ms=10)
        ax.text(dx, y + 1.15, "apple", ha="center", va="center", fontsize=12, color=DATA_COLOR, weight="bold")
        ax.text(dx + 0.75, y + 1.15, label, ha="left", va="center", fontsize=10, color=INK_2)

    # 위: 1.7
    ax = axes[0]
    ax.set_title("1.7  메모 한 장: 디코더가 받는 것은 마지막 은닉 상태 c 하나뿐", fontsize=12.5, loc="left", color=INK)
    encoder(ax, [NEUTRAL_FILL, NEUTRAL_FILL, NEUTRAL_FILL, SOFT], [FADED, FADED, FADED, DATA_COLOR])
    for x in ex[:3]:
        ax.text(x, y + 0.55, "버림", ha="center", va="center", fontsize=9.5, color=FADED)
    cx = 7.4
    box(ax, cx - 0.35, y - 0.3, 0.7, 0.6, r"$\mathbf{c}$", fc=ACCENT, ec=ACCENT, color="white", fs=14, weight="bold")
    arrow(ax, (ex[-1] + 0.45, y), (cx - 0.35, y), color=DATA_COLOR, lw=1.3)
    arrow(ax, (cx + 0.35, y), (dx - 0.5, y), color=ACCENT, lw=1.6)
    ax.text(cx, y + 0.55, "어느 시점이든 같은 c", ha="center", fontsize=10, color=ACCENT)
    decoder(ax, "")

    # 아래: 1.8
    ax = axes[1]
    ax.set_title("1.8  메모를 모두 펼쳐 놓고: 단어를 쓸 때마다 형광펜을 칠해 새 문맥 벡터를 섞는다",
                 fontsize=12.5, loc="left", color=INK)
    encoder(ax, [highlight(a) for a in ALPHA], [DATA_COLOR] * 4)
    cx, cy = 7.4, 2.25
    box(ax, cx - 0.4, cy - 0.3, 0.8, 0.6, r"$\mathbf{c}_5$", fc=ACCENT, ec=ACCENT, color="white", fs=14,
        weight="bold")
    for x, a in zip(ex, ALPHA):
        ax.text(x, y + 0.5, f"{a:.2f}", ha="center", va="bottom", fontsize=11, color=ACCENT, weight="bold")
        ax.plot([x, cx - 0.4], [y + 0.85, cy], color=ACCENT, lw=0.6 + 5 * a, alpha=0.25 + 0.75 * a,
                solid_capstyle="round")
    arrow(ax, (cx + 0.4, cy), (dx - 0.1, y + 0.3), color=ACCENT, lw=1.6)
    ax.text(cx + 1.0, cy + 0.15, "가중합", ha="left", fontsize=10.5, color=ACCENT)
    arrow(ax, (ex[-1] + 0.45, y), (dx - 0.5, y), color=DATA_COLOR, lw=1.1, ls=(0, (3, 2)))
    ax.text((ex[-1] + dx) / 2 + 0.1, y - 0.28, "첫 상태", ha="center", fontsize=9.5, color=INK_2)
    ax.text(0.35, 2.45, "형광펜의 진하기 = 어텐션 가중치(모두 더하면 1)", fontsize=10.5, color=ACCENT)
    decoder(ax, "")
    fig.tight_layout(h_pad=1.5)
    save(fig, "fig01_one_memo_vs_all_memos.png")


# ---------------------------------------------------------------------------
def fig02_three_steps():
    """어텐션 3단계: ① 내적으로 점수 → ② 소프트맥스로 가중치 → ③ 가중합으로 문맥 벡터."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1, 1.05, 1]})

    # ① 점수
    ax = axes[0]
    for (hx, hy), w, e in zip(H, WORDS, E):
        arrow(ax, (0, 0), (hx, hy), color=DATA_COLOR, lw=1.6, ms=12)
        dxl = 0.12 if hx >= 0.5 else -0.12
        ax.text(hx + dxl, hy + (0.12 if hy >= 0 else -0.2), f"{w}\n점수 {e:.0f}", ha="left" if dxl > 0 else "right",
                va="center", fontsize=10, color=DATA_COLOR)
    arrow(ax, (0, 0), tuple(S), color=ACCENT, lw=2.2, ms=14)
    ax.text(S[0] - 0.08, S[1] + 0.16, r"$\mathbf{s}_t$ (지금 쓸 차례)", ha="right", fontsize=10.5, color=ACCENT)
    ax.set_xlim(-0.9, 2.9)
    ax.set_ylim(-1.5, 1.75)
    ax.set_aspect("equal")
    ax.axhline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.axvline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("① 점수: 디코더 상태와 각 은닉 상태의 내적\n같은 쪽을 가리킬수록 크다", fontsize=11.5)

    # ② 가중치
    ax = axes[1]
    xs = np.arange(4)
    ax.bar(xs - 0.2, E, width=0.38, color=DATA_LIGHT, label="점수 e")
    ax.bar(xs + 0.2, ALPHA, width=0.38, color=ACCENT, label="가중치 α")
    for x, e, a in zip(xs, E, ALPHA):
        ax.text(x - 0.2, e + 0.06, f"{e:.0f}", ha="center", fontsize=10, color=INK_2)
        ax.text(x + 0.2, a + 0.06, f"{a:.2f}", ha="center", fontsize=10, color=ACCENT, weight="bold")
    ax.set_xticks(xs, WORDS)
    ax.set_ylim(0, 3.4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.set_title("② 가중치: 점수에 소프트맥스\n모두 0~1, 합은 1, 큰 점수는 더 크게", fontsize=11.5)

    # ③ 가중합
    ax = axes[2]
    ax.fill(*H[[0, 2, 3, 1, 0]].T, color=SOFT, zorder=0)
    for (hx, hy), w, a in zip(H, WORDS, ALPHA):
        ax.scatter([hx], [hy], s=60 + 900 * a, color=DATA_COLOR, alpha=0.35 + 0.6 * a, zorder=2, lw=0)
        ax.plot([hx, C[0]], [hy, C[1]], color=FADED, lw=0.9, ls=(0, (3, 2)), zorder=1)
        off = {"철수는": (0.0, -0.32), "영희에게": (0.0, -0.32), "사과를": (0.0, 0.34), "건넸다": (0.0, 0.3)}[w]
        ax.text(hx + off[0], hy + off[1], f"{w} ×{a:.2f}", ha="center", va="center", fontsize=10, color=DATA_COLOR)
    ax.scatter([C[0]], [C[1]], s=260, marker="*", color=ACCENT, zorder=3)
    ax.text(C[0] + 0.02, C[1] - 0.3, r"$\mathbf{c}_t$" + f" = ({C[0]:.2f}, {C[1]:.2f})", ha="left", va="top",
            fontsize=10.5, color=ACCENT)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(-1.5, 1.75)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("③ 가중합: 가중치대로 은닉 상태를 섞는다\n무거운 쪽(사과를)으로 끌려간다", fontsize=11.5)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig02_three_steps.png")


# ---------------------------------------------------------------------------
def fig03_bahdanau_vs_luong():
    """어텐션을 디코더의 어디에 붙이나: 바다나우(먼저 보고 쓴다) vs 루옹(먼저 쓰고 본다)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax in axes:
        ax.set_xlim(0, 7)
        ax.set_ylim(-0.4, 6.1)
        ax.axis("off")

    def enc_strip(ax, x0, y0, label_dy=-0.3):
        for i in range(4):
            box(ax, x0 + 0.62 * i, y0, 0.52, 0.42, r"$\mathbf{h}_%d$" % (i + 1), fc=SOFT, ec=DATA_COLOR, fs=10)
        ax.text(x0 + 1.2, y0 + label_dy, "인코더의 은닉 상태 전부", ha="center", fontsize=9.5, color=INK_2)

    # 왼쪽: 바다나우
    ax = axes[0]
    ax.set_title("바다나우 등(2014): 먼저 보고, 그다음 쓴다", fontsize=12.5)
    enc_strip(ax, 0.3, 2.6, label_dy=0.6)
    box(ax, 4.3, 0.2, 1.4, 0.65, r"$\mathbf{s}_{t-1}$", fc="white", ec=DATA_COLOR, fs=12)
    ax.text(5.0, -0.18, "직전 상태", ha="center", fontsize=9.5, color=INK_2)
    box(ax, 2.0, 1.25, 1.6, 0.62, "어텐션", fc=ACCENT, ec=ACCENT, color="white", fs=11.5, weight="bold")
    arrow(ax, (4.3, 0.55), (3.6, 1.4), color=ACCENT, lw=1.4)
    arrow(ax, (1.5, 2.6), (2.4, 1.87), color=DATA_COLOR, lw=1.2)
    box(ax, 2.2, 3.65, 1.2, 0.55, r"$\mathbf{c}_t$", fc="white", ec=ACCENT, color=ACCENT, fs=12)
    arrow(ax, (2.95, 1.87), (2.95, 2.5), color=ACCENT, lw=1.4)
    ax.plot([2.95, 2.95], [2.5, 3.65], color=ACCENT, lw=1.4)
    box(ax, 4.3, 3.6, 1.4, 0.65, "GRU", fc=SOFT, ec=DATA_COLOR, fs=11.5)
    arrow(ax, (3.4, 3.92), (4.3, 3.92), color=ACCENT, lw=1.4)
    arrow(ax, (5.0, 0.85), (5.0, 3.6), color=DATA_COLOR, lw=1.3)
    ax.text(6.3, 3.92, r"$y_{t-1}$", ha="center", va="center", fontsize=11, color=INK_2)
    arrow(ax, (6.0, 3.92), (5.7, 3.92), color=INK_2, lw=1.0, ms=9)
    arrow(ax, (5.0, 4.25), (5.0, 4.95), color=DATA_COLOR, lw=1.3)
    box(ax, 4.3, 4.95, 1.4, 0.6, r"$\mathbf{s}_t$ → $y_t$", fc="white", ec=DATA_COLOR, fs=11.5)
    ax.text(3.5, 5.85, r"$\mathbf{c}_t$가 GRU의 입력이라, 학습할 때도 한 시점씩 차례로 계산", ha="center", fontsize=10,
            color=INK_2)

    # 오른쪽: 루옹
    ax = axes[1]
    ax.set_title("루옹 등(2015): 먼저 쓰고, 그다음 본다", fontsize=12.5)
    box(ax, 0.3, 0.2, 1.4, 0.65, "GRU", fc=SOFT, ec=DATA_COLOR, fs=11.5)
    ax.text(1.0, -0.18, r"입력 $y_{t-1}$", ha="center", fontsize=10, color=INK_2)
    box(ax, 0.3, 1.45, 1.4, 0.62, r"$\mathbf{s}_t$", fc="white", ec=DATA_COLOR, fs=12)
    arrow(ax, (1.0, 0.85), (1.0, 1.45), color=DATA_COLOR, lw=1.3)
    enc_strip(ax, 3.9, 0.35)
    box(ax, 2.55, 1.45, 1.5, 0.62, "어텐션", fc=ACCENT, ec=ACCENT, color="white", fs=11.5, weight="bold")
    arrow(ax, (1.7, 1.76), (2.55, 1.76), color=ACCENT, lw=1.4)
    arrow(ax, (4.8, 0.77), (3.9, 1.45), color=DATA_COLOR, lw=1.2)
    box(ax, 2.7, 2.75, 1.2, 0.55, r"$\mathbf{c}_t$", fc="white", ec=ACCENT, color=ACCENT, fs=12)
    arrow(ax, (3.3, 2.07), (3.3, 2.75), color=ACCENT, lw=1.4)
    box(ax, 0.9, 3.85, 2.6, 0.62, r"$\tilde{\mathbf{s}}_t = \tanh(W_c[\mathbf{c}_t; \mathbf{s}_t])$", fc="white",
        ec=DATA_COLOR, fs=11)
    arrow(ax, (3.3, 3.3), (2.9, 3.85), color=ACCENT, lw=1.3)
    arrow(ax, (1.0, 2.07), (1.4, 3.85), color=DATA_COLOR, lw=1.3)
    arrow(ax, (2.2, 4.47), (2.2, 5.0), color=DATA_COLOR, lw=1.3)
    ax.text(2.2, 5.22, r"$y_t$", ha="center", va="center", fontsize=12, color=DATA_COLOR, weight="bold")
    ax.text(3.5, 5.85, "GRU는 어텐션을 기다리지 않아, 학습할 때 모든 시점을 한꺼번에 계산", ha="center",
            fontsize=10, color=INK_2)
    fig.tight_layout(w_pad=3)
    save(fig, "fig03_bahdanau_vs_luong.png")


# ---------------------------------------------------------------------------
def fig04_soft_search():
    """쿼리·키·값: 하나를 골라 오는 검색과 잘 맞는 만큼 섞어 오는 어텐션.

    쿼리·키·값은 1.9~1.10과 같은 색(파랑·주황·청록)으로 칠한다(집필 가이드 6절).
    """
    q_color, k_color, v_color = "#257de0", "#f47230", "#00b894"
    vr, vg, vb, _ = to_rgba(v_color)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
    for ax in axes:
        ax.set_xlim(0, 7.2)
        ax.set_ylim(-0.3, 5.2)
        ax.axis("off")
    keys = WORDS
    values = [r"$\mathbf{h}_1$", r"$\mathbf{h}_2$", r"$\mathbf{h}_3$", r"$\mathbf{h}_4$"]

    def layout(ax, weights, title, result):
        ax.set_title(title, fontsize=12.5)
        box(ax, 0.1, 2.05, 1.6, 0.9, "쿼리\n" + r"$\mathbf{s}_t$", fc=q_color, ec=q_color, color="white", fs=11.5,
            weight="bold")
        ax.text(0.9, 1.7, "무엇을 찾나", ha="center", fontsize=9.5, color=INK_2)
        for i, (k, v, w) in enumerate(zip(keys, values, weights)):
            yy = 4.1 - 1.1 * i
            box(ax, 2.5, yy, 1.5, 0.62, "키 " + k, fc="white", ec=k_color, fs=10.5, lw=1.6)
            box(ax, 4.5, yy, 0.9, 0.62, v, fc=(vr, vg, vb, 0.08 + 0.6 * w), ec=v_color, fs=11, lw=1.6)
            ax.text(4.95, yy - 0.18, "값", ha="center", fontsize=8.5, color=INK_2)
            ax.plot([1.7, 2.5], [2.5, yy + 0.31], color=FADED, lw=0.9)
            ax.text(4.25, yy + 0.31, f"{w:.2f}" if 0 < w < 1 else f"{w:.0f}", ha="center", va="center", fontsize=10,
                    color=INK, weight="bold" if w > 0.5 else "normal")
            if w > 0:
                ax.plot([5.4, 6.0], [yy + 0.31, 2.5], color=v_color, lw=0.6 + 4 * w, alpha=0.3 + 0.7 * w)
        box(ax, 6.0, 2.1, 1.15, 0.8, result, fc="white", ec=v_color, color=INK, fs=11.5, lw=1.8)

    layout(axes[0], [0, 0, 1, 0], "보통 검색: 가장 잘 맞는 하나만 가져온다", r"$\mathbf{h}_3$")
    layout(axes[1], list(ALPHA), "어텐션(소프트 검색): 잘 맞는 만큼 섞어 가져온다", r"$\mathbf{c}_t$")
    fig.text(0.5, 0.0, "1.8의 모델에서는 키와 값이 모두 같은 은닉 상태 h입니다. 1.9에서는 둘을 따로 만듭니다.",
             ha="center", fontsize=10.5, color=INK_2)
    fig.tight_layout(w_pad=3)
    save(fig, "fig04_soft_search.png")


if __name__ == "__main__":
    fig01_one_memo_vs_all_memos()
    fig02_three_steps()
    fig03_bahdanau_vs_luong()
    fig04_soft_search()
