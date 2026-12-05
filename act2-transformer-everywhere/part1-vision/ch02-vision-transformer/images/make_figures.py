"""2.2 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part1-vision/ch02-vision-transformer/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig03, fig04, fig10)을 그립니다. fig01과 fig03은 MNIST 시험 데이터의
첫 번째 7을 쓰므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
데이터와 실험 결과 그림은 노트북 01과 02가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 1부(그림)의 주인공 색은 주황, 트랜스포머 몸통은 보라입니다.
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
DATA, ACCENT = "#6a4ce2", "#f47230"
DATA_SOFT = "#e4ddfb"
IMAGE_C, IMAGE_SOFT = ACCENT, "#fde3d6"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

P = 7            # 조각 한 변의 픽셀 수 (28×28 → 4×4 = 16조각)
HIGHLIGHT = 6    # 강조할 조각 번호(0부터): 둘째 줄 셋째 칸, 7의 가로획 오른쪽 끝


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


def first_seven():
    from llmstudy.data import load_mnist
    images, labels = load_mnist("test")
    return images[np.flatnonzero(labels == 7)[0]].astype(np.float64) / 255


def patches_of(img):
    """28×28 → 조각 16개 (16, 7, 7), 왼쪽 위에서 오른쪽으로, 위에서 아래로."""
    return [img[r * P:(r + 1) * P, c * P:(c + 1) * P] for r in range(4) for c in range(4)]


def show(ax, img, x, y, size, ec=FADED, lw=0.8):
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x, x + size, y, y + size), interpolation="nearest",
              zorder=2)
    ax.add_patch(Rectangle((x, y), size, size, fill=False, ec=ec, lw=lw, zorder=3))


# ---------------------------------------------------------------------------
def fig01_puzzle_meeting():
    """비유: 그림을 퍼즐 조각으로 잘라 한 줄로 늘어놓고, 모든 조각이 모든 조각과 회의한다."""
    img = first_seven()
    pats = patches_of(img)
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.set_xlim(-0.3, 17.6)
    ax.set_ylim(-1.6, 5.6)
    ax.set_aspect("equal")
    ax.axis("off")

    # 왼쪽: 4×4 조각으로 자른 7 (조각 사이를 조금 띄움)
    g, s = 0.14, 1.0
    for i, p in enumerate(pats):
        r, c = divmod(i, 4)
        hl = i == HIGHLIGHT
        show(ax, p, c * (s + g), (3 - r) * (s + g) + 0.3, s, ec=IMAGE_C if hl else FADED, lw=2.4 if hl else 0.8)
    ax.text(2 * (s + g) - g / 2, 4.95, "28×28 그림을 7×7 조각 16개로", ha="center", fontsize=11.5, color=INK)
    ax.text(2 * (s + g) - g / 2, -0.25, "퍼즐 조각 = 낱말(토큰)", ha="center", fontsize=11, color=IMAGE_C)

    arrow(ax, (4.85, 2.3), (5.75, 2.3), lw=1.8)
    ax.text(5.3, 2.6, "한 줄로", ha="center", fontsize=10.5, color=INK_2)

    # 오른쪽: [CLS] + 조각 16개를 한 줄로
    x0, step, w, y = 6.0, 0.68, 0.56, 1.0
    xs = [x0 + k * step for k in range(17)]
    box(ax, xs[0], y, w, w, fc=DATA_SOFT, ec=DATA, lw=1.4, r=0.04)
    ax.text(xs[0] + w / 2, y - 0.28, "[CLS]", ha="center", fontsize=9, color=DATA)
    for k, p in enumerate(pats, start=1):
        hl = k - 1 == HIGHLIGHT
        show(ax, p, xs[k], y, w, ec=IMAGE_C if hl else FADED, lw=2.2 if hl else 0.8)
        ax.text(xs[k] + w / 2, y - 0.28, str(k), ha="center", fontsize=8.5, color=IMAGE_C if hl else INK_2)

    # 강조한 조각에서 다른 모든 토큰으로 이어지는 호
    src = xs[HIGHLIGHT + 1] + w / 2
    for k in range(17):
        if k == HIGHLIGHT + 1:
            continue
        dst = xs[k] + w / 2
        t = np.linspace(0, 1, 60)
        h = 0.35 + 0.17 * abs(dst - src)
        ax.plot(src + (dst - src) * t, y + w + 0.05 + h * np.sin(np.pi * t), color=DATA, lw=1.1, alpha=0.75,
                zorder=1)
    ax.text(xs[8] + w / 2, 4.95, "셀프 어텐션: 7번 조각이 나머지 모두와 한꺼번에 회의합니다",
            ha="center", fontsize=11.5, color=INK)
    ax.text(xs[8] + w / 2, -0.85, "모든 조각이 이렇게 서로를 봅니다. 바로 옆 조각이든 맞은편 끝 조각이든 한 걸음입니다.\n"
            "(2.1의 3×3 손전등은 한 층에서 이웃한 칸만 봤습니다)", ha="center", fontsize=10.5, color=INK_2,
            linespacing=1.5)
    save(fig, "fig01_puzzle_meeting.png")


# ---------------------------------------------------------------------------
def fig03_patch_embed_is_conv():
    """패치 임베딩 = 조각을 펴서 E를 곱하기 = 7×7 필터를 7칸씩 옮기는 합성곱."""
    img = first_seven()
    pats = patches_of(img)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.05, 1]})
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    # 왼쪽: 조각 하나 → 펴기 → × E → 토큰 벡터
    ax = axes[0]
    ax.set_xlim(-0.2, 10.6)
    ax.set_ylim(-1.7, 6.6)
    show(ax, pats[HIGHLIGHT], 0.0, 2.2, 2.1, ec=IMAGE_C, lw=2.2)
    ax.text(1.05, 4.6, "7번 조각\n(7×7픽셀)", ha="center", fontsize=10.5, color=INK, linespacing=1.4)
    arrow(ax, (2.3, 3.25), (3.1, 3.25))
    ax.text(2.7, 3.55, "펴기", ha="center", fontsize=10, color=INK_2)
    # 49칸 세로 막대
    vals = pats[HIGHLIGHT].flatten()
    ch = 5.0 / 49
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((3.3, 0.75 + (48 - i) * ch), 0.38, ch, fc=plt.cm.gray_r(v), ec="none"))
    ax.add_patch(Rectangle((3.3, 0.75), 0.38, 5.0, fill=False, ec=IMAGE_C, lw=1.4))
    ax.text(3.49, 0.3, "숫자 49개", ha="center", fontsize=10, color=INK)
    ax.text(4.25, 3.25, "×", ha="center", va="center", fontsize=20, color=INK)
    # 행렬 E
    box(ax, 4.75, 1.2, 2.3, 4.1, fc=NEUTRAL_FILL, ec=INK_2, r=0.03)
    ax.text(5.9, 3.55, "E", ha="center", va="center", fontsize=22, color=INK, weight="bold")
    ax.text(5.9, 2.75, "49 × 64", ha="center", va="center", fontsize=11, color=INK)
    ax.text(5.9, 2.15, "(학습으로 정함)", ha="center", va="center", fontsize=9.5, color=INK_2)
    arrow(ax, (7.25, 3.25), (8.05, 3.25))
    # 토큰 벡터 64칸
    rng = np.random.default_rng(3)
    cw = 4.2 / 64
    for i in range(64):
        ax.add_patch(Rectangle((8.3, 1.15 + i * cw), 0.38, cw, fc=DATA, alpha=0.25 + 0.7 * rng.random(), ec="none"))
    ax.add_patch(Rectangle((8.3, 1.15), 0.38, 4.2, fill=False, ec=DATA, lw=1.4))
    ax.text(8.49, 0.75, "토큰 벡터\n(64차원)", ha="center", va="top", fontsize=10, color=DATA, linespacing=1.35)
    ax.text(5.2, 6.2, "① 조각을 한 줄로 펴서 행렬 E를 곱한다", ha="center", fontsize=12, color=INK)
    ax.text(5.2, -1.45, "16조각 모두 같은 E를 씁니다", ha="center", fontsize=10.5, color=INK_2)

    # 오른쪽: 같은 계산을 합성곱으로
    ax = axes[1]
    ax.set_xlim(-0.4, 10.2)
    ax.set_ylim(-1.7, 6.6)
    S = 4.4
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(0, S, 0.5, 0.5 + S), interpolation="nearest")
    for k in range(5):
        ax.plot([0, S], [0.5 + k * S / 4] * 2, color=FADED, lw=0.8)
        ax.plot([k * S / 4] * 2, [0.5, 0.5 + S], color=FADED, lw=0.8)
    r, c = divmod(HIGHLIGHT, 4)
    ax.add_patch(Rectangle((c * S / 4, 0.5 + (3 - r) * S / 4), S / 4, S / 4, fill=False, ec=IMAGE_C, lw=2.4))
    ax.add_patch(Rectangle(((c + 1) * S / 4, 0.5 + (3 - r) * S / 4), S / 4, S / 4, fill=False, ec=IMAGE_C, lw=1.4,
                           ls="--"))
    arrow(ax, (c * S / 4 + S / 8, 0.5 + (4 - r) * S / 4 + 0.15), ((c + 1) * S / 4 + S / 8, 0.5 + (4 - r) * S / 4 + 0.15),
          color=IMAGE_C, lw=1.3, connectionstyle="arc3,rad=-0.5")
    ax.text(S / 2, 0.05, "7×7 필터를 7칸씩 옮긴다\n(겹치지도, 건너뛰지도 않음)", ha="center", va="top", fontsize=10,
            color=INK_2, linespacing=1.4)
    arrow(ax, (S + 0.3, 2.7), (S + 1.1, 2.7))
    # 출력: 4×4칸 × 64장
    ox, oy, cs = S + 1.5, 1.2, 0.55
    for d in range(4, -1, -1):
        for i in range(4):
            for j in range(4):
                ax.add_patch(Rectangle((ox + j * cs + d * 0.16, oy + (3 - i) * cs + d * 0.16), cs, cs,
                                       fc="white" if d else DATA_SOFT, ec=DATA, lw=0.7))
    ax.text(ox + 2 * cs + 0.32, oy + 4 * cs + 0.95, "특징 맵 64장\n(4×4칸)", ha="center", fontsize=10, color=DATA,
            linespacing=1.35)
    ax.text(ox + 2 * cs + 0.32, oy - 0.3, "펴면 4×4 = 16칸이\n64차원 토큰 16개", ha="center", va="top", fontsize=10,
            color=INK, linespacing=1.4)
    ax.text(5.0, 6.2, "② 같은 계산: 필터 크기와 스트라이드가 7인 합성곱", ha="center", fontsize=12, color=INK)
    ax.text(5.0, -1.45, "필터 64개 = E의 열 64개", ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig03_patch_embed_is_conv.png")


# ---------------------------------------------------------------------------
def fig04_vit_vs_bert():
    """BERT와 ViT를 나란히: 다른 곳은 입구뿐."""
    img = first_seven()
    pats = patches_of(img)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.6))
    for ax in axes:
        ax.set_xlim(0, 7)
        ax.set_ylim(-0.8, 8.4)
        ax.axis("off")

    def body(ax, title, head_text, entry_text, entry_new):
        ax.text(3.5, 8.05, title, ha="center", fontsize=13, color=INK, weight="bold")
        # 출구
        box(ax, 2.3, 6.75, 2.4, 0.65, head_text, fc="white", ec=INK_2, fs=10.5)
        arrow(ax, (1.0, 5.95), (2.3, 7.05), color=DATA, lw=1.6)
        ax.text(0.35, 6.55, "[CLS] 자리의\n벡터", ha="left", fontsize=9.5, color=DATA, linespacing=1.3)
        # 몸통
        box(ax, 0.5, 3.75, 6.0, 1.95, "", fc=NEUTRAL_FILL, ec=INK_2, r=0.08)
        ax.text(3.5, 5.05, "인코더 블록 × L", ha="center", fontsize=13, color=INK, weight="bold")
        ax.text(3.5, 4.4, "셀프 어텐션 + 피드포워드, 잔차 연결과 층 정규화 (1.10)", ha="center", fontsize=10,
                color=INK_2)
        for k in range(8):
            arrow(ax, (0.95 + k * 0.73, 3.2), (0.95 + k * 0.73, 3.72), color=FADED, lw=1.0, ms=8)
        # 입구
        box(ax, 0.5, 2.35, 6.0, 0.8, "+ 위치 임베딩 (자리마다 학습하는 벡터)", fc="white", ec=INK_2, fs=10.5)
        box(ax, 0.5, 1.4, 6.0, 0.8, entry_text, fc=IMAGE_SOFT if entry_new else DATA_SOFT,
            ec=IMAGE_C if entry_new else DATA, fs=10.5, lw=1.8 if entry_new else 1.2)

    body(axes[0], "BERT (1.11) — 글", "분류 헤드 → 긍정 / 부정", "토큰 임베딩: 어휘집 표에서 번호의 줄을 꺼내기", False)
    body(axes[1], "ViT (2.2) — 그림", "분류 헤드 → 0 ~ 9", "패치 임베딩: 조각을 펴서 E를 곱하기", True)

    # 입력 토큰
    words = ["[CLS]", "이", "영화", "정말", "재밌", "었다", "최고", "…"]
    for k, wd in enumerate(words):
        x = 0.6 + k * 0.73
        box(axes[0], x, 0.15, 0.62, 0.62, wd, fc=DATA_SOFT if k == 0 else "white", ec=DATA if k == 0 else INK_2,
            fs=9.5 if k else 8.5, r=0.04)
        arrow(axes[0], (x + 0.31, 0.8), (x + 0.31, 1.37), color=FADED, lw=1.0, ms=8)
    for k in range(8):
        x = 0.6 + k * 0.73
        if k == 0:
            box(axes[1], x, 0.15, 0.62, 0.62, "[CLS]", fc=DATA_SOFT, ec=DATA, fs=8.5, r=0.04)
        elif k < 7:
            show(axes[1], pats[k - 1], x, 0.15, 0.62)
            axes[1].text(x + 0.31, -0.08, str(k), ha="center", va="top", fontsize=8.5, color=INK_2)
        else:
            axes[1].text(x + 0.31, 0.46, "…", ha="center", va="center", fontsize=12, color=INK_2)
        arrow(axes[1], (x + 0.31, 0.8), (x + 0.31, 1.37), color=FADED, lw=1.0, ms=8)
    axes[1].set_aspect("auto")
    axes[0].text(3.5, -0.65, "낱말 조각(토큰)의 줄", ha="center", fontsize=10.5, color=INK_2)
    axes[1].text(3.5, -0.65, "[CLS] + 그림 조각 16개의 줄 (1~4번은 7의 위쪽이라 비어 있음)", ha="center", fontsize=10.5,
                 color=INK_2)
    fig.text(0.5, 0.005, "주황 상자(입구)만 다르고, 나머지는 같은 설계도입니다. ViT의 몸통은 1.10의 인코더 블록을 그대로 씁니다.",
             ha="center", fontsize=11, color=IMAGE_C)
    save(fig, "fig04_vit_vs_bert.png")


# ---------------------------------------------------------------------------
def fig10_swin_windows():
    """ViT의 전역 어텐션과 Swin Transformer의 창 어텐션, 밀린 창, 계층 구조."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.9))
    n, q = 8, (2, 5)                     # 8×8 조각, 질문하는 조각의 (줄, 칸)
    for ax in axes:
        ax.set_aspect("equal")
        ax.axis("off")

    def grid(ax, shade, windows, offset=0, title="", note=""):
        ax.set_xlim(-0.5, n + 0.5)
        ax.set_ylim(-2.3, n + 1.3)
        for r in range(n):
            for c in range(n):
                fc = IMAGE_C if (r, c) == q else (DATA_SOFT if shade(r, c) else "white")
                ax.add_patch(Rectangle((c, n - 1 - r), 1, 1, fc=fc, ec=FADED, lw=0.7))
        for (r0, c0, h, w) in windows:
            ax.add_patch(Rectangle((c0, n - r0 - h), w, h, fill=False, ec=INK, lw=2.2))
        ax.text(n / 2, n + 0.6, title, ha="center", fontsize=11.5, color=INK, weight="bold")
        ax.text(n / 2, -0.45, note, ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.45)

    grid(axes[0], lambda r, c: True, [(0, 0, n, n)], title="ViT: 전역 어텐션",
         note="주황 조각이 64조각을 모두 봄\n계산량은 조각 수의 제곱에 비례")
    reg = [(r0, c0, 4, 4) for r0 in (0, 4) for c0 in (0, 4)]
    grid(axes[1], lambda r, c: r < 4 and c >= 4, reg, title="Swin: 창 어텐션",
         note="4×4 창 안의 16조각만 봄\n계산량은 조각 수에 비례")
    # 2칸 밀린 창: 경계가 2, 6에 생김 (가장자리 창은 잘린 모양)
    cuts = [0, 2, 6, 8]
    shifted = [(cuts[i], cuts[j], cuts[i + 1] - cuts[i], cuts[j + 1] - cuts[j]) for i in range(3) for j in range(3)]
    grid(axes[2], lambda r, c: 2 <= r < 6 and 2 <= c < 6, shifted, title="다음 층: 창을 2칸 밀기",
         note="창 경계가 바뀌어\n옆 창의 조각과도 섞임")

    ax = axes[3]
    ax.set_xlim(-0.5, 9.5)
    ax.set_ylim(-2.3, n + 1.3)
    ax.text(4.5, n + 0.6, "계층 구조: 조각 합치기", ha="center", fontsize=11.5, color=INK, weight="bold")
    for m, cs, x0, y in [(8, 0.36, 3.06, 4.3), (4, 0.6, 0.5, 0.5), (2, 1.2, 5.8, 0.5)]:
        for r in range(m):
            for c in range(m):
                ax.add_patch(Rectangle((x0 + c * cs, y + (m - 1 - r) * cs), cs, cs, fc=DATA_SOFT, ec=DATA, lw=0.7))
        ax.text(x0 + m * cs / 2, y + m * cs + 0.15, f"{m}×{m}조각", ha="center", fontsize=9.5, color=DATA)
    arrow(ax, (3.0, 4.5), (2.1, 3.5), lw=1.3)
    arrow(ax, (3.15, 1.7), (5.65, 1.7), lw=1.3)
    ax.text(4.5, -0.45, "이웃한 2×2조각을 하나로 합쳐\nCNN의 풀링처럼 칸을 줄여 감", ha="center", va="top", fontsize=10,
            color=INK_2, linespacing=1.45)
    save(fig, "fig10_swin_windows.png")


if __name__ == "__main__":
    fig01_puzzle_meeting()
    fig03_patch_embed_is_conv()
    fig04_vit_vs_bert()
    fig10_swin_windows()
