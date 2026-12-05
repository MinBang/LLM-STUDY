"""2.3 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig02, fig03, fig09)을 그립니다. MNIST 시험 데이터의 첫 번째 7을 쓰므로
llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
학습 결과 그림은 노트북 01과 02가 그립니다.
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
MASK_C = "#d9d9d9"          # 가린 자리(STYLE_GUIDE 6절)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

P = 7                          # 조각 한 변의 픽셀 수 (28×28 → 4×4 = 16조각)
VISIBLE = (1, 6, 9, 14)        # 그림에서 '보이는' 조각 4개(0부터). 나머지 12개(75%)를 가린다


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


def first_seven():
    from llmstudy.data import load_mnist
    images, labels = load_mnist("test")
    return images[np.flatnonzero(labels == 7)[0]].astype(np.float64) / 255


def blurred(img, k=2):
    """복원 그림처럼 보이도록 살짝 흐리게(가로세로 평균 필터)."""
    pad = np.pad(img, k, mode="constant")
    out = np.zeros_like(img)
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out += pad[k + dy:k + dy + 28, k + dx:k + dx + 28]
    out /= (2 * k + 1) ** 2
    return np.clip(out * 1.8, 0, 1)


def show(ax, img, x, y, size, ec=FADED, lw=0.8, z=2):
    ax.imshow(img, cmap="gray_r", vmin=0, vmax=1, extent=(x, x + size, y, y + size), interpolation="nearest",
              zorder=z)
    ax.add_patch(Rectangle((x, y), size, size, fill=False, ec=ec, lw=lw, zorder=z + 1))


def patch_xy(i, x0, y0, s):
    """조각 i(0부터)의 왼쪽 아래 좌표. 그림 한 변 = 4s, 위에서 아래로."""
    r, c = divmod(i, 4)
    return x0 + c * s, y0 + (3 - r) * s


def postits(ax, x0, y0, s, hidden, rng, fc=IMAGE_SOFT, ec=IMAGE_C):
    for i in hidden:
        x, y = patch_xy(i, x0, y0, s)
        dx, dy = rng.uniform(-0.03, 0.03, 2) * s
        ax.add_patch(Rectangle((x + 0.04 * s + dx, y + 0.04 * s + dy), 0.92 * s, 0.92 * s, fc=fc, ec=ec, lw=1.0,
                               zorder=4))


def grid_lines(ax, x0, y0, s, color=FADED, lw=0.6, z=3):
    for k in range(5):
        ax.plot([x0, x0 + 4 * s], [y0 + k * s, y0 + k * s], color=color, lw=lw, zorder=z)
        ax.plot([x0 + k * s, x0 + k * s], [y0, y0 + 4 * s], color=color, lw=lw, zorder=z)


# ---------------------------------------------------------------------------
def fig01_postit():
    """비유: 그림의 75%를 포스트잇으로 가리고, 남은 25%만 보고 전체를 그려 낸다. 정답지는 그림 자신."""
    img = first_seven()
    hidden = [i for i in range(16) if i not in VISIBLE]
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(13.5, 5.0))
    ax.set_xlim(-0.4, 16.2)
    ax.set_ylim(-1.5, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    s = 0.95

    # ① 포스트잇으로 가린 그림
    x1, y0 = 0.0, 0.4
    show(ax, img, x1, y0, 4 * s)
    grid_lines(ax, x1, y0, s)
    postits(ax, x1, y0, s, hidden, rng)
    ax.text(x1 + 2 * s, 4.55, "① 16조각 가운데 12조각(75%)을\n포스트잇으로 가린다", ha="center", fontsize=11, color=INK,
            linespacing=1.4)

    arrow(ax, (4.2, 2.3), (5.4, 2.3), lw=1.8)

    # ② 남은 4조각만 보고 그려 낸 그림
    x2 = 5.6
    ax.add_patch(Rectangle((x2, y0), 4 * s, 4 * s, fc="white", ec=FADED, lw=0.8, zorder=1))
    rec = blurred(img)
    for i in range(16):
        x, y = patch_xy(i, x2, y0, s)
        r, c = divmod(i, 4)
        piece = img if i in VISIBLE else rec
        ax.imshow(piece[r * P:(r + 1) * P, c * P:(c + 1) * P], cmap="gray_r", vmin=0, vmax=1,
                  extent=(x, x + s, y, y + s), interpolation="nearest", zorder=2,
                  alpha=1.0 if i in VISIBLE else 0.55)
        if i in VISIBLE:
            ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=INK_2, lw=1.4, zorder=4))
    grid_lines(ax, x2, y0, s)
    ax.text(x2 + 2 * s, 4.55, "② 보이는 4조각(테두리)만 보고\n가린 12조각을 그려 낸다", ha="center", fontsize=11,
            color=INK, linespacing=1.4)

    arrow(ax, (9.8, 2.3), (11.0, 2.3), lw=1.8)
    ax.text(10.4, 2.6, "맞혀 보기", ha="center", fontsize=10, color=INK_2)

    # ③ 정답지 = 원래 그림
    x3 = 11.2
    show(ax, img, x3, y0, 4 * s, ec=IMAGE_C, lw=1.6)
    grid_lines(ax, x3, y0, s)
    ax.text(x3 + 2 * s, 4.55, "③ 정답지는 포스트잇 밑의\n원래 그림", ha="center", fontsize=11, color=INK, linespacing=1.4)

    ax.text(7.9, -0.85, "정답지가 그림 자기 자신이므로, 사람이 '이건 7'이라고 정답을 달아 줄 필요가 없습니다.\n"
            "이 연습을 그림 수만 장으로 되풀이하면, 획이 어떻게 이어지고 숫자가 대체로 어떻게 생겼는지를 배웁니다.",
            ha="center", fontsize=10.5, color=INK_2, linespacing=1.5)
    save(fig, "fig01_postit.png")


# ---------------------------------------------------------------------------
def fig02_bert_vs_mae():
    """BERT의 빈칸 채우기(낱말 15%)와 MAE의 가린 조각 맞히기(조각 75%)를 나란히."""
    img = first_seven()
    hidden = [i for i in range(16) if i not in VISIBLE]
    fig, ax = plt.subplots(figsize=(13.5, 6.6))
    ax.set_xlim(-0.2, 16.6)
    ax.set_ylim(-0.6, 7.6)
    ax.axis("off")

    # 위: BERT
    ax.text(0.0, 7.2, "BERT (1.11) — 글: 낱말 조각의 15%를 가리고 맞힌다", fontsize=12.5, color=DATA, weight="bold")
    words = ["[CLS]", "이", "영화", "[MASK]", "재밌", "었다", "배우", "들", "의", "연기", "[MASK]", "좋", "았다"]
    x = 0.0
    for w in words:
        wd = 0.42 + 0.17 * len(w) if not w.startswith("[") else 1.05
        masked = w == "[MASK]"
        box(ax, x, 5.9, wd, 0.75, w, fc=MASK_C if masked else DATA_SOFT, ec=INK_2 if masked else DATA, fs=10.5,
            r=0.05)
        if masked:
            arrow(ax, (x + wd / 2, 5.85), (x + wd / 2, 5.25), color=DATA, lw=1.2, ms=10)
            ax.text(x + wd / 2, 4.85, "정말" if words.index(w) == 3 and x < 4 else "도", ha="center", fontsize=11.5,
                    color=DATA, weight="bold")
        x += wd + 0.12
    ax.text(x + 0.2, 6.27, "맞힐 것: 가린 낱말\n(어휘집 3만여 개 가운데 하나)", fontsize=10.5, color=INK_2, va="center",
            linespacing=1.4)
    ax.text(0.0, 4.25, "낱말 하나하나에 뜻이 빽빽합니다. 15%만 가려도 앞뒤 문맥을 꼼꼼히 읽어야 맞힐 수 있습니다.",
            fontsize=10.5, color=INK_2)

    ax.plot([0, 16.4], [3.75, 3.75], color=NEUTRAL_FILL, lw=1.5)

    # 아래: MAE
    ax.text(0.0, 2.85, "MAE (2.3) — 그림: 조각의 75%를 가리고 맞힌다", fontsize=12.5, color=IMAGE_C, weight="bold")
    x0, s, gap, y = 0.0, 0.62, 0.08, 1.55
    rec = blurred(img)
    for i in range(16):
        r, c = divmod(i, 4)
        xx = x0 + i * (s + gap)
        if i in VISIBLE:
            show(ax, img[r * P:(r + 1) * P, c * P:(c + 1) * P], xx, y, s, ec=INK_2, lw=1.2)
        else:
            box(ax, xx, y, s, s, fc=MASK_C, ec=FADED, r=0.03)
            arrow(ax, (xx + s / 2, y - 0.05), (xx + s / 2, y - 0.45), color=IMAGE_C, lw=1.0, ms=8)
            ax.imshow(rec[r * P:(r + 1) * P, c * P:(c + 1) * P], cmap="gray_r", vmin=0, vmax=1, alpha=0.7,
                      extent=(xx, xx + s, y - 0.55 - s, y - 0.55), interpolation="nearest")
            ax.add_patch(Rectangle((xx, y - 0.55 - s), s, s, fill=False, ec=IMAGE_C, lw=0.9))
    ax.text(16 * (s + gap) + 0.3, y + s / 2, "맞힐 것: 가린 조각의 픽셀\n(조각마다 숫자 49개)", fontsize=10.5,
            color=INK_2, va="center", linespacing=1.4)
    ax.text(0.0, -0.45, "픽셀은 이웃과 거의 같습니다. 조금만 가리면 옆 조각을 이어 붙여 쉽게 메꾸므로, 많이 가려야 '그림 전체'를 "
            "이해해야 풀리는 문제가 됩니다.", fontsize=10.5, color=INK_2)
    save(fig, "fig02_bert_vs_mae.png")


# ---------------------------------------------------------------------------
def fig03_mae_architecture():
    """비대칭 인코더-디코더: 보이는 조각만 큰 인코더에, 가림 토큰을 채워 작은 디코더에."""
    img = first_seven()
    hidden = [i for i in range(16) if i not in VISIBLE]
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(15, 6.4))
    ax.set_xlim(-0.3, 23.0)
    ax.set_ylim(-0.9, 6.9)
    ax.set_aspect("equal")
    ax.axis("off")

    # ① 입력: 가린 그림
    s, y0 = 0.72, 2.2
    show(ax, img, 0.0, y0, 4 * s)
    grid_lines(ax, 0.0, y0, s)
    postits(ax, 0.0, y0, s, hidden, rng, fc=MASK_C, ec=FADED)
    for i in VISIBLE:
        x, y = patch_xy(i, 0.0, y0, s)
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=IMAGE_C, lw=1.8, zorder=5))
    ax.text(2 * s, y0 + 4 * s + 0.35, "입력: 조각 16개 중\n4개만 보임", ha="center", fontsize=10.5, color=INK,
            linespacing=1.35)

    # ② 보이는 조각 + [CLS] = 토큰 5개
    tx, tw = 3.6, 0.62
    ys = [y0 + 0.15 + k * 0.6 for k in range(5)][::-1]
    labels = ["[CLS]"] + [f"{i + 1}" for i in VISIBLE]
    for k, (yy, lab) in enumerate(zip(ys, labels)):
        box(ax, tx, yy - 0.25, tw, 0.5, lab, fc=DATA_SOFT if k == 0 else IMAGE_SOFT, ec=DATA if k == 0 else IMAGE_C,
            fs=9, r=0.04)
    arrow(ax, (4 * s + 0.1, y0 + 2 * s), (tx - 0.1, y0 + 2 * s), lw=1.4)
    ax.text(tx + tw / 2, ys[-1] - 0.75, "토큰 5개", ha="center", fontsize=10, color=INK_2)

    # ③ 인코더 (크다)
    ex, ew, eh = 4.8, 3.4, 4.2
    box(ax, ex, y0 - 0.95, ew, eh, "인코더\n= 2.2의 ViT\n(4층, 64차원)\n\n보이는 조각만\n처리합니다", fc=DATA_SOFT, ec=DATA,
        lw=1.6, fs=11, r=0.12)
    arrow(ax, (tx + tw + 0.08, y0 + 1.35), (ex - 0.08, y0 + 1.35), lw=1.4)

    # ④ 인코더 출력 5개 + 가림 토큰 12개를 제자리에: [CLS] 한 칸 + 4×4 자리
    mx, c = 9.0, 0.5
    arrow(ax, (ex + ew + 0.08, y0 + 1.35), (mx - 0.1, y0 + 1.35), lw=1.4)
    gy = y0 - 0.2
    box(ax, mx + 1.5 * c, gy + 4 * c + 0.15, c, c * 0.8, "[CLS]", fc=DATA_SOFT, ec=DATA, fs=7, r=0.03)
    for i in range(16):
        x, y = patch_xy(i, mx, gy, c)
        if i in VISIBLE:
            box(ax, x + 0.03, y + 0.03, c - 0.06, c - 0.06, str(i + 1), fc=DATA_SOFT, ec=DATA, fs=8.5, r=0.03)
        else:
            box(ax, x + 0.03, y + 0.03, c - 0.06, c - 0.06, fc=MASK_C, ec=FADED, r=0.03)
    ax.text(mx + 2 * c, gy + 4 * c + 1.2, "17자리로 펼치기", ha="center", fontsize=10.5, color=INK)
    ax.text(mx + 2 * c, gy - 0.45, "회색 = 가림 토큰\n(학습하는 벡터 하나)\n+ 위치 임베딩", ha="center", va="top",
            fontsize=9.5, color=INK_2, linespacing=1.35)

    # ⑤ 디코더 (작다)
    dx, dw, dh = 11.7, 2.3, 2.6
    box(ax, dx, y0 - 0.15, dw, dh, "디코더\n(2층, 작음)", fc=NEUTRAL_FILL, ec=INK_2, lw=1.4, fs=11, r=0.1)
    arrow(ax, (mx + 4 * c + 0.1, y0 + 1.15), (dx - 0.08, y0 + 1.15), lw=1.4)

    # ⑥ 복원한 그림
    rx = 14.8
    arrow(ax, (dx + dw + 0.08, y0 + 1.15), (rx - 0.1, y0 + 1.15), lw=1.4)
    rec = blurred(img)
    for i in range(16):
        x, y = patch_xy(i, rx, y0 - 0.3, s)
        r, c = divmod(i, 4)
        ax.imshow(rec[r * P:(r + 1) * P, c * P:(c + 1) * P], cmap="gray_r", vmin=0, vmax=1,
                  extent=(x, x + s, y, y + s), interpolation="nearest", zorder=2)
    grid_lines(ax, rx, y0 - 0.3, s)
    for i in hidden:
        x, y = patch_xy(i, rx, y0 - 0.3, s)
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=IMAGE_C, lw=1.3, zorder=5))
    ax.text(rx + 2 * s, y0 - 0.3 + 4 * s + 0.35, "예측: 모든 조각의 픽셀", ha="center", fontsize=10.5, color=INK)

    # ⑦ 손실
    lx = 18.3
    show(ax, img, lx + 0.9, y0 - 0.3, 4 * s, ec=INK_2)
    grid_lines(ax, lx + 0.9, y0 - 0.3, s)
    ax.text(lx + 0.4, y0 + 1.15, "↔", ha="center", va="center", fontsize=20, color=IMAGE_C)
    ax.text(lx + 0.9 + 2 * s, y0 - 0.3 + 4 * s + 0.35, "원래 그림", ha="center", fontsize=10.5, color=INK)
    ax.text(lx + 0.3 + 2 * s, y0 - 1.0, "손실: 가린 12조각(주황 테두리)에서만\n픽셀 차이의 제곱 평균", ha="center",
            fontsize=10, color=IMAGE_C, linespacing=1.35)

    ax.text(11.3, 6.45, "MAE의 짜임새: 큰 인코더는 보이는 25%만, 작은 디코더가 나머지를 채워 복원합니다",
            ha="center", fontsize=12.5, color=INK)
    ax.text(11.3, -0.65, "사전학습이 끝나면 디코더는 버리고 인코더만 꺼내 씁니다. 인코더는 모든 조각을 보는 2.2의 ViT로 돌아갑니다.",
            ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig03_mae_architecture.png")


# ---------------------------------------------------------------------------
def fig09_dino():
    """DINO: 같은 그림의 두 장면, 학생과 선생님, 선생님은 학생을 천천히 따라 움직인다(EMA)."""
    img = first_seven()
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.set_xlim(-0.3, 20.6)
    ax.set_ylim(-0.9, 9.0)
    ax.set_aspect("equal")
    ax.axis("off")

    # 원래 그림
    show(ax, img, 0.0, 3.2, 2.4)
    ax.text(1.2, 5.95, "그림 한 장", ha="center", fontsize=11, color=INK)

    # 두 장면: 넓게 자른 것(선생님용), 좁게 자른 것(학생용)
    big = img[1:27, 1:27]
    small = img[3:17, 8:22]
    show(ax, big, 3.8, 5.6, 2.0, ec=DATA, lw=1.5)
    ax.text(4.8, 7.95, "장면 1: 넓게 자름", ha="center", fontsize=10.5, color=INK)
    show(ax, small, 3.8, 1.0, 2.0, ec=IMAGE_C, lw=1.5)
    ax.text(4.8, 0.45, "장면 2: 좁게 자름", ha="center", fontsize=10.5, color=INK)
    arrow(ax, (2.5, 4.9), (3.7, 6.3), lw=1.3)
    arrow(ax, (2.5, 3.6), (3.7, 2.2), lw=1.3)

    # 선생님과 학생 네트워크
    box(ax, 6.7, 5.65, 3.0, 1.9, "선생님\n(ViT)", fc=NEUTRAL_FILL, ec=INK_2, lw=1.4, fs=11.5, r=0.1)
    box(ax, 6.7, 1.05, 3.0, 1.9, "학생\n(ViT)", fc=DATA_SOFT, ec=DATA, lw=1.6, fs=11.5, r=0.1)
    arrow(ax, (5.9, 6.6), (6.6, 6.6), lw=1.3)
    arrow(ax, (5.9, 2.0), (6.6, 2.0), lw=1.3)

    # EMA 화살표: 학생 → 선생님
    ax.add_patch(FancyArrowPatch((8.2, 3.05), (8.2, 5.55), arrowstyle="-|>", mutation_scale=14, color=DATA, lw=1.6,
                                 ls="--", connectionstyle="arc3,rad=0"))
    ax.text(8.45, 4.3, "가중치를 천천히 따라감\n(지수 이동 평균)", fontsize=10, color=DATA, va="center", linespacing=1.35)

    # 출력 분포
    def bars(x0, y0, vals, color, label):
        w = 0.28
        for k, v in enumerate(vals):
            ax.add_patch(Rectangle((x0 + k * (w + 0.05), y0), w, v * 1.6, fc=color, ec="none"))
        ax.plot([x0 - 0.05, x0 + len(vals) * (w + 0.05)], [y0, y0], color=INK_2, lw=0.8)
        ax.text(x0 + len(vals) * (w + 0.05) / 2, y0 - 0.45, label, ha="center", fontsize=10, color=INK_2)

    t_vals = [0.03, 0.05, 0.02, 0.72, 0.04, 0.06, 0.03, 0.05]
    s_vals = [0.08, 0.12, 0.06, 0.38, 0.1, 0.11, 0.07, 0.08]
    box(ax, 10.3, 5.95, 2.4, 1.3, "가운데 맞추기\n+ 날카롭게", fc="white", ec=INK_2, fs=10, r=0.08)
    arrow(ax, (9.8, 6.6), (10.2, 6.6), lw=1.3)
    arrow(ax, (12.8, 6.6), (13.3, 6.6), lw=1.3)
    bars(13.5, 6.0, t_vals, FADED, "선생님의 답 (확률 분포)")
    arrow(ax, (9.8, 2.0), (13.3, 2.0), lw=1.3)
    bars(13.5, 1.4, s_vals, DATA, "학생의 답 (확률 분포)")

    # 손실
    ax.add_patch(FancyArrowPatch((15.0, 5.2), (15.0, 3.35), arrowstyle="-|>", mutation_scale=13, color=IMAGE_C,
                                 lw=1.6))
    ax.text(15.3, 4.45, "학생이 선생님의 답을 따라 하도록\n교차 엔트로피 손실", fontsize=10.5, color=IMAGE_C, va="center",
            linespacing=1.35)
    ax.text(15.3, 3.55, "(기울기는 학생에게만 흘립니다)", fontsize=10, color=INK_2, va="center")

    ax.text(10.1, 8.55, "DINO: 정답 없이, 같은 그림의 다른 장면을 보고 같은 답을 내도록 스스로를 가르칩니다",
            ha="center", fontsize=12.5, color=INK)
    ax.text(10.1, -0.6, "선생님은 학생의 지난 모습들을 평균한 것이라 학생보다 조금 더 안정적이고, 학생은 그 선생님을 따라 하며 자랍니다.",
            ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig09_dino.png")


if __name__ == "__main__":
    fig01_postit()
    fig02_bert_vs_mae()
    fig03_mae_architecture()
    fig09_dino()
