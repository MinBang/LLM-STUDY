"""2.1 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig03, fig05, fig06, fig09, fig10)을 그립니다. fig01은 MNIST 시험 데이터의
첫 번째 7을 쓰므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
데이터와 실험 결과 그림은 노트북 01이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 1부(그림)의 주인공 색은 주황입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, ACCENT = "#6a4ce2", "#f47230"
IMAGE_C, IMAGE_SOFT = ACCENT, "#fde3d6"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

# 손 계산 예시(README 핵심 수식 ①, 노트북 01과 같은 숫자): 5×5 칸에 그린 '7'과 가로 경계 필터
SMALL_SEVEN = np.array([[1, 1, 1, 1, 1],
                        [0, 0, 0, 1, 0],
                        [0, 0, 1, 0, 0],
                        [0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0]])
EDGE_K = np.array([[1, 1, 1],
                   [0, 0, 0],
                   [-1, -1, -1]])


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
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def correlate(x, k, stride=1):
    """합성곱 층이 실제로 하는 계산(교차 상관). 패딩 없음."""
    kh, kw = k.shape
    out_h = (x.shape[0] - kh) // stride + 1
    out_w = (x.shape[1] - kw) // stride + 1
    out = np.zeros((out_h, out_w))
    for i in range(out_h):
        for j in range(out_w):
            out[i, j] = (x[i * stride:i * stride + kh, j * stride:j * stride + kw] * k).sum()
    return out


def grid(ax, values, x0, y0, cell, fmt="{:d}", fc=None, ec=FADED, fs=11, color=INK, show=True, lw=0.8):
    """values를 (x0, y0)을 왼쪽 위로 하는 칸 격자로 그린다. fc는 칸마다의 색(2차원 목록) 또는 하나의 색."""
    rows, cols = values.shape
    for i in range(rows):
        for j in range(cols):
            face = fc[i][j] if isinstance(fc, (list, np.ndarray)) else (fc or "white")
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell, fc=face, ec=ec, lw=lw))
            if show:
                v = values[i, j]
                text = fmt.format(int(v)) if fmt == "{:d}" else fmt.format(v)
                ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, text.replace("-", "−"),
                        ha="center", va="center", fontsize=fs, color=color)


def first_seven():
    from llmstudy.data import load_mnist
    images, labels = load_mnist("test")
    return images[np.flatnonzero(labels == 7)[0]].astype(np.float64) / 255


# ---------------------------------------------------------------------------
def fig01_flashlight():
    """비유: 작은 손전등(필터) 하나로 그림 전체를 훑으며 '가로 경계'를 찾는다."""
    image = first_seven()
    out = correlate(image, EDGE_K)                 # (26, 26)
    fig = plt.figure(figsize=(13, 5.2))
    ax_img = fig.add_axes([0.02, 0.12, 0.33, 0.78])
    ax_mid = fig.add_axes([0.35, 0.0, 0.3, 1.0])
    ax_out = fig.add_axes([0.65, 0.12, 0.33, 0.78])

    ax_img.imshow(image, cmap="gray_r", vmin=0, vmax=1.6, extent=(0, 28, 28, 0))
    ax_img.set_title("입력: 손글씨 7 (28×28칸)", color=INK)
    windows = [((8, 7), IMAGE_C, "-", "획의 아래쪽 경계를 비출 때"), ((18, 1), INK_2, "--", "빈 곳을 비출 때")]
    for (r, c), col, ls, _ in windows:
        ax_img.add_patch(Rectangle((c, r), 3, 3, fc="none", ec=col, lw=2.6, ls=ls))
    ax_img.set_xticks([])
    ax_img.set_yticks([])

    ax_out.imshow(np.clip(out, 0, None), cmap="Oranges", vmin=0, vmax=3.2, extent=(1, 27, 27, 1))
    ax_out.set_xlim(0, 28)
    ax_out.set_ylim(28, 0)
    ax_out.set_title("출력: 특징 맵 (26×26칸, 양수만 칠함)", color=INK)
    for (r, c), col, ls, _ in windows:
        ax_out.add_patch(Rectangle((c + 1, r + 1), 1, 1, fc="none", ec=col, lw=2.4 if ls == "-" else 1.6))
    ax_out.set_xticks([])
    ax_out.set_yticks([])
    for a in (ax_img, ax_out):
        for s in a.spines.values():
            s.set_color(FADED)

    ax_mid.set_xlim(0, 10)
    ax_mid.set_ylim(0, 10)
    ax_mid.axis("off")
    ax_mid.text(5, 8.9, "손전등 = 필터(3×3)", ha="center", fontsize=12, color=INK, weight="bold")
    soft = [[IMAGE_SOFT] * 3, ["white"] * 3, [NEUTRAL_FILL] * 3]
    grid(ax_mid, EDGE_K, 3.65, 8.4, 0.9, fc=soft, ec=INK_2, fs=13)
    ax_mid.text(5, 5.25, "위 줄은 밝고(+1) 아래 줄은 어두운(−1)\n곳에서 값이 커지는 '가로 경계' 필터",
                ha="center", va="center", fontsize=10.5, color=INK_2, linespacing=1.5)
    r, c = out.shape
    v_on = out[windows[0][0]]
    v_off = out[windows[1][0]]
    ax_mid.text(5, 3.6, f"비춘 9칸 × 필터 9칸, 곱해서 모두 더하기", ha="center", fontsize=10.5, color=INK)
    ax_mid.text(5, 2.75, f"주황 창: {v_on:.2f}   (획 경계를 찾았다)", ha="center", fontsize=10.5, color=IMAGE_C)
    ax_mid.text(5, 2.05, f"회색 점선 창: {abs(v_off):.2f}   (아무것도 없다)", ha="center", fontsize=10.5, color=INK_2)
    ax_mid.text(5, 0.75, "같은 손전등을 한 칸씩 옮기며\n그림 전체를 비춥니다", ha="center", fontsize=11,
                color=INK, linespacing=1.5, weight="bold")
    arrow(ax_mid, (0.2, 4.35), (9.8, 4.35), color=FADED, lw=1.6)
    save(fig, "fig01_flashlight.png")


def fig03_conv_by_hand():
    """5×5 '7'에 3×3 가로 경계 필터를 대고 손으로 계산하기."""
    out = correlate(SMALL_SEVEN, EDGE_K)
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    cell = 0.62

    # 입력
    x0, y0 = 0.4, 4.75
    fc = [[IMAGE_SOFT if (i < 3 and j < 3) else "white" for j in range(5)] for i in range(5)]
    grid(ax, SMALL_SEVEN, x0, y0, cell, fc=fc, ec=INK_2, fs=13)
    ax.add_patch(Rectangle((x0, y0 - 3 * cell), 3 * cell, 3 * cell, fc="none", ec=IMAGE_C, lw=2.6))
    ax.add_patch(Rectangle((x0 + cell, y0 - 3 * cell), 3 * cell, 3 * cell, fc="none", ec=INK_2, lw=1.6, ls="--"))
    ax.text(x0 + 2.5 * cell, y0 + 0.3, "입력 X (5×5): 칸에 그린 7", ha="center", fontsize=11.5, color=INK)
    ax.text(x0 + 2.5 * cell, y0 - 5 * cell - 0.35, "점선: 한 칸 옮긴 다음 자리", ha="center", fontsize=10,
            color=INK_2)

    ax.text(4.05, y0 - 2.5 * cell, "×", ha="center", va="center", fontsize=22, color=INK_2)

    # 필터
    kx0 = 4.6
    soft = [[IMAGE_SOFT] * 3, ["white"] * 3, [NEUTRAL_FILL] * 3]
    grid(ax, EDGE_K, kx0, y0 - cell, cell, fc=soft, ec=INK_2, fs=13)
    ax.text(kx0 + 1.5 * cell, y0 + 0.3, "필터 K (3×3)", ha="center", fontsize=11.5, color=INK)

    ax.text(7.05, y0 - 2.5 * cell, "=", ha="center", va="center", fontsize=22, color=INK_2)

    # 출력
    ox0 = 7.6
    fco = [[IMAGE_SOFT if (i, j) == (0, 0) else "white" for j in range(3)] for i in range(3)]
    grid(ax, out.astype(int), ox0, y0 - cell, cell, fc=fco, ec=INK_2, fs=13)
    ax.add_patch(Rectangle((ox0, y0 - 2 * cell), cell, cell, fc="none", ec=IMAGE_C, lw=2.6))
    ax.add_patch(Rectangle((ox0 + cell, y0 - 2 * cell), cell, cell, fc="none", ec=INK_2, lw=1.6, ls="--"))
    ax.text(ox0 + 1.5 * cell, y0 + 0.3, "출력 (3×3): 특징 맵", ha="center", fontsize=11.5, color=INK)

    # 설명
    tx = 10.0
    ax.text(tx, 4.45, "주황 칸 하나의 계산", fontsize=11.5, color=IMAGE_C, weight="bold")
    lines = ["위 줄:  1×1 + 1×1 + 1×1 = 3",
             "가운데: 0×0 + 0×0 + 0×0 = 0",
             "아래 줄: 0×(−1) + 0×(−1) + 1×(−1) = −1",
             "모두 더하면  3 + 0 − 1 = 2"]
    for k, line in enumerate(lines):
        ax.text(tx, 3.85 - 0.5 * k, line, fontsize=10.5, color=INK if k < 3 else IMAGE_C,
                weight="normal" if k < 3 else "bold")
    ax.text(tx, 1.45, "출력의 맨 윗줄이 모두 2입니다.\n7의 가로획(맨 윗줄의 1들) 아래가\n비어 있는 자리, 곧 '가로 경계'를\n찾았다는 뜻입니다.",
            fontsize=10.5, color=INK_2, linespacing=1.5, va="center")
    save(fig, "fig03_conv_by_hand.png")


def fig05_padding_stride_pooling():
    """패딩, 스트라이드, 풀링이 출력 크기를 바꾸는 모습(네 칸)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.4))
    cases = [
        ("패딩 0, 스트라이드 1", 5, 0, 1, 3, r"$\lfloor(5+0-3)/1\rfloor+1=3$"),
        ("패딩 1, 스트라이드 1", 5, 1, 1, 3, r"$\lfloor(5+2-3)/1\rfloor+1=5$"),
        ("패딩 1, 스트라이드 2", 5, 1, 2, 3, r"$\lfloor(5+2-3)/2\rfloor+1=3$"),
    ]
    for ax in axes:
        ax.set_xlim(-0.6, 7.6)
        ax.set_ylim(-4.7, 8.6)
        ax.set_aspect("equal")
        ax.axis("off")
    for ax, (title, h, p, s, k, formula) in zip(axes[:3], cases):
        n = h + 2 * p
        x_off = (7 - n) / 2
        for i in range(n):
            for j in range(n):
                pad = i < p or j < p or i >= n - p or j >= n - p
                ax.add_patch(Rectangle((x_off + j, n - 1 - i), 1, 1, fc=NEUTRAL_FILL if pad else "white",
                                       ec=FADED if pad else INK_2, lw=0.8, ls="--" if pad else "-"))
                if pad:
                    ax.text(x_off + j + 0.5, n - 1 - i + 0.5, "0", ha="center", va="center", fontsize=9, color=FADED)
        ax.add_patch(Rectangle((x_off, n - k), k, k, fc="none", ec=IMAGE_C, lw=2.6))
        ax.add_patch(Rectangle((x_off + s, n - k), k, k, fc="none", ec=INK_2, lw=1.6, ls="--"))
        arrow(ax, (x_off + k / 2, n + 0.4), (x_off + k / 2 + s, n + 0.4), color=INK_2, lw=1.2, ms=10)
        ax.text(x_off + k / 2 + s + 0.25, n + 0.4, f"{s}칸씩", ha="left", va="center", fontsize=9.5, color=INK_2)
        ax.set_title(title, color=INK, pad=2)
        out = (h + 2 * p - k) // s + 1
        size = 0.5
        ox = 3.5 - out * size / 2
        for i in range(out):
            for j in range(out):
                ax.add_patch(Rectangle((ox + j * size, -1.05 - (i + 1) * size), size, size,
                                       fc=IMAGE_SOFT if (i, j) == (0, 0) else "white", ec=IMAGE_C, lw=0.9))
        ax.text(3.5, -0.35, f"출력 {out}×{out}", ha="center", va="top", fontsize=11, color=IMAGE_C, weight="bold")
        ax.text(3.5, -4.35, formula, ha="center", fontsize=10.5, color=INK_2)

    ax = axes[3]
    vals = np.array([[1, 3, 0, 2], [5, 2, 1, 0], [0, 1, 4, 6], [2, 0, 3, 1]])
    colors = [[IMAGE_SOFT if (i < 2 and j < 2) else "white" for j in range(4)] for i in range(4)]
    grid(ax, vals, 1.5, 5.8, 1.0, fc=colors, ec=INK_2, fs=12)
    for (i, j) in [(0, 0), (0, 2), (2, 0), (2, 2)]:
        ax.add_patch(Rectangle((1.5 + j, 5.8 - (i + 2)), 2, 2, fc="none", ec=IMAGE_C, lw=1.8))
    ax.set_title("최대 풀링 2×2, 스트라이드 2", color=INK, pad=2)
    ax.text(3.5, 0.75, "칸 넷 중 가장 큰 값만 남김", ha="center", fontsize=10, color=INK_2)
    pooled = vals.reshape(2, 2, 2, 2).max(axis=(1, 3))
    grid(ax, pooled, 2.65, -1.05, 0.85, fc=[[IMAGE_SOFT, "white"], ["white", "white"]], ec=IMAGE_C, fs=12)
    ax.text(3.5, -0.35, "출력 2×2", ha="center", va="top", fontsize=11, color=IMAGE_C, weight="bold")
    ax.text(3.5, -4.35, r"$\lfloor(4-2)/2\rfloor+1=2$", ha="center", fontsize=10.5, color=INK_2)
    fig.text(0.5, 0.02, "회색 점선 칸은 패딩으로 덧댄 0입니다. 주황 창이 첫 자리, 회색 점선 창이 스트라이드만큼 옮긴 다음 자리입니다.",
             ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig05_padding_stride_pooling.png")


def fig06_receptive_field():
    """층을 쌓을수록 위층의 한 칸이 보는 입력의 범위(수용 영역)가 넓어진다. 옆에서 본 1차원 그림."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    cases = [
        ("3×3 합성곱 세 층", [("합성곱 3×3", 3, 1)] * 3, 9),
        ("3×3 합성곱 → 2×2 풀링 → 3×3 합성곱", [("합성곱 3×3", 3, 1), ("풀링 2×2", 2, 2), ("합성곱 3×3", 3, 1)], 12),
    ]
    for ax, (title, layers, n_in) in zip(axes, cases):
        ax.set_xlim(-2.4, n_in + 1.3)
        ax.set_ylim(-1.1, 5.0)
        ax.axis("off")
        ax.set_title(title, color=INK)
        # 층마다 칸 수, 칸 간격(J), 수용 영역(rf)
        counts, jumps, rfs = [n_in], [1], [1]
        for _, k, s in layers:
            counts.append((counts[-1] - k) // s + 1)
            rfs.append(rfs[-1] + (k - 1) * jumps[-1])
            jumps.append(jumps[-1] * s)
        # 맨 위 가운데 칸에서 아래로 내려가며 보이는 칸들을 모은다
        seen = [None] * (len(layers) + 1)
        seen[-1] = {counts[-1] // 2}
        for lvl in range(len(layers), 0, -1):
            _, k, s = layers[lvl - 1]
            seen[lvl - 1] = {c * s + t for c in seen[lvl] for t in range(k)}
        for lvl in range(len(layers) + 1):
            y = lvl * 1.3
            J, rf = jumps[lvl], rfs[lvl]
            for c in range(counts[lvl]):
                left = c * J + (rf - 1) / 2 - (J - 1) / 2 + 0.05
                inside = c in seen[lvl]
                ax.add_patch(Rectangle((left, y), J - 0.1, 0.6, fc=IMAGE_SOFT if inside else "white",
                                       ec=IMAGE_C if inside else FADED, lw=1.0))
            label = "입력" if lvl == 0 else f"{lvl}층\n{layers[lvl - 1][0]}"
            ax.text(-0.3, y + 0.3, label, ha="right", va="center", fontsize=9.5, color=INK_2, linespacing=1.2)
            if lvl > 0:
                ax.text(n_in + 0.2, y + 0.3, f"한 칸이\n입력 {rf}칸을 봄", ha="left", va="center", fontsize=9.5,
                        color=IMAGE_C, linespacing=1.2)
        lo, hi = min(seen[0]), max(seen[0]) + 1
        top = len(layers) * 1.3
        xc = sorted(seen[-1])[0] * jumps[-1] + (rfs[-1] - 1) / 2 + 0.5
        ax.add_patch(Polygon([(lo, 0.6), (hi - 0.1, 0.6), (xc + 0.4, top), (xc - 0.5, top)], closed=True,
                             fc=IMAGE_C, alpha=0.07, ec="none"))
        ax.text(n_in / 2, -0.7, f"맨 위 칸 하나가 보는 입력: {hi - lo}칸", ha="center", fontsize=11, color=IMAGE_C,
                weight="bold")
    fig.text(0.5, -0.03, "칠한 칸은 맨 위 칸 하나의 값에 영향을 주는 칸입니다. 풀링이 칸 간격을 두 배로 벌려, 그 위의 층은 두 배 빠르게 넓게 봅니다.",
             ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig06_receptive_field.png")


def fig09_lineage():
    """ImageNet 대회(ILSVRC) 분류 부문 상위 5개 오답률과 우승 모델의 층 수."""
    entries = [
        (2010, 28.2, "NEC-UIUC", "손으로 설계한 특징", False),
        (2011, 25.8, "XRCE", "손으로 설계한 특징", False),
        (2012, 15.3, "AlexNet", "8층", True),
        (2013, 11.7, "ZFNet", "8층", True),
        (2014, 7.3, "VGG", "19층", True),
        (2014.42, 6.7, "GoogLeNet", "22층", True),
        (2015, 3.6, "ResNet", "152층", True),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    xs = [2010, 2011, 2012, 2013, 2013.8, 2014.2, 2015]
    for x, (year, err, name, depth, cnn) in zip(xs, entries):
        col = IMAGE_C if cnn else FADED
        ax.bar(x, err, width=0.36, color=col, alpha=1.0 if cnn else 0.9)
        ax.text(x, err + 0.6, f"{err:.1f}%", ha="center", fontsize=10.5, color=INK, weight="bold")
        ax.text(x, -2.4, name, ha="center", fontsize=10.5, color=INK)
        ax.text(x, -4.0, depth, ha="center", fontsize=9.5, color=IMAGE_C if cnn else INK_2)
    ax.axhline(5.1, color=DATA, lw=1.3, ls="--")
    ax.text(2015.32, 5.1, "사람 한 명이\n직접 해 본 오답률 5.1%", va="center", fontsize=9.5, color=DATA, linespacing=1.3)
    ax.annotate("CNN이 처음 우승\n(오답률이 10%p 넘게 줄었다)", xy=(2012.28, 17.2), xytext=(2012.45, 20.5),
                fontsize=10, color=INK, arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.1))
    ax.set_xlim(2009.5, 2016.1)
    ax.set_ylim(-5, 32)
    ax.set_xticks([2010, 2011, 2012, 2013, 2014, 2015])
    ax.set_xticklabels(["2010", "2011", "2012", "2013", "2014", "2015"])
    ax.tick_params(axis="x", pad=46, length=0)
    ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_ylabel("상위 5개 오답률 (%, 낮을수록 좋음)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))
    ax.text(2016.05, 31, "1998년 LeNet-5(손글씨 숫자, 7층)에서 시작한 CNN이\n2012년 GPU와 ImageNet을 만나 대회를 휩쓸었습니다",
            fontsize=10.5, color=INK_2, va="top", ha="right", linespacing=1.5)
    save(fig, "fig09_lineage.png")


def fig10_residual_block():
    """평범하게 쌓은 층과 잔차 블록(곁길)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for ax in axes:
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 8.2)
        ax.axis("off")

    def column(ax, residual):
        cx = 2.4
        ax.text(cx, 0.35, "x (입력)", ha="center", fontsize=11.5, color=INK)
        arrow(ax, (cx, 0.8), (cx, 1.5))
        box(ax, cx - 1.1, 1.5, 2.2, 0.9, "합성곱 + 배치 정규화", fc=IMAGE_SOFT, ec=IMAGE_C, fs=10.5)
        arrow(ax, (cx, 2.4), (cx, 2.9))
        box(ax, cx - 1.1, 2.9, 2.2, 0.7, "ReLU", fc="white", ec=INK_2, fs=10.5)
        arrow(ax, (cx, 3.6), (cx, 4.1))
        box(ax, cx - 1.1, 4.1, 2.2, 0.9, "합성곱 + 배치 정규화", fc=IMAGE_SOFT, ec=IMAGE_C, fs=10.5)
        ax.text(cx - 1.35, 3.25, "F(x)", ha="right", va="center", fontsize=12, color=IMAGE_C, weight="bold")
        ax.plot([cx - 1.25, cx - 1.25], [1.5, 5.0], color=IMAGE_C, lw=1.2)
        if residual:
            arrow(ax, (cx, 5.0), (cx, 5.55))
            ax.add_patch(plt.Circle((cx, 5.85), 0.3, fc="white", ec=INK, lw=1.4))
            ax.text(cx, 5.85, "+", ha="center", va="center", fontsize=16, color=INK)
            # 곁길
            ax.plot([cx, cx + 1.7, cx + 1.7], [1.05, 1.05, 5.85], color=DATA, lw=2.2)
            arrow(ax, (cx + 1.7, 5.85), (cx + 0.3, 5.85), color=DATA, lw=2.2)
            ax.text(cx + 1.85, 3.4, "곁길\nx를 그대로\n건네줌", ha="left", va="center", fontsize=10.5,
                    color=DATA, linespacing=1.4)
            arrow(ax, (cx, 6.15), (cx, 6.7))
            box(ax, cx - 0.6, 6.7, 1.2, 0.6, "ReLU", fc="white", ec=INK_2, fs=10.5)
            ax.text(cx, 7.75, "y = F(x) + x", ha="center", fontsize=13, color=INK, weight="bold")
        else:
            arrow(ax, (cx, 5.0), (cx, 6.7))
            box(ax, cx - 0.6, 6.7, 1.2, 0.6, "ReLU", fc="white", ec=INK_2, fs=10.5)
            ax.text(cx, 7.75, "y = F(x)", ha="center", fontsize=13, color=INK, weight="bold")

    column(axes[0], False)
    column(axes[1], True)
    axes[0].set_title("평범하게 쌓은 층", color=INK)
    axes[1].set_title("잔차 블록 (ResNet, 2015)", color=INK)
    axes[0].text(2.4, -0.55, "층이 x에서 y '전체'를 새로 만들어야 합니다.\n아무것도 안 하는 것(y = x)조차 배우기 어렵습니다.",
                 ha="center", fontsize=10.5, color=INK_2, linespacing=1.5)
    axes[1].text(2.4, -0.55, "층은 x에서 '고칠 부분' F(x)만 배웁니다.\nF(x) = 0이면 y = x. 기울기도 곁길로 곧장 흐릅니다.",
                 ha="center", fontsize=10.5, color=INK_2, linespacing=1.5)
    save(fig, "fig10_residual_block.png")


if __name__ == "__main__":
    fig01_flashlight()
    fig03_conv_by_hand()
    fig05_padding_stride_pooling()
    fig06_receptive_field()
    fig09_lineage()
    fig10_residual_block()
