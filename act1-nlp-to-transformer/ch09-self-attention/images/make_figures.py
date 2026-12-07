"""1.9 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install -e . koreanize-matplotlib
    python act1-nlp-to-transformer/ch09-self-attention/images/make_figures.py

카드 학습 결과 그림(fig08, fig09)은 노트북 01_build_self_attention.ipynb가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

# 강의 색표 (STYLE_GUIDE.md 6절)
Q_COLOR, K_COLOR, V_COLOR = "#257de0", "#f47230", "#00b894"
INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL, MASK_FILL = "#efefef", "#d9d9d9"
DATA_COLOR = "#6a4ce2"  # Q·K·V와 상관없는 일반 데이터
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

# README 3절의 손 계산 예시
WORDS = ["고양이가", "생선을", "먹었다"]
X = np.array([[1, 0, 1], [1, 0, 0], [0, 1, 0]], float)  # 특징: 명사, 동사, 행위자
W_Q = np.array([[1, 0], [0, 1], [0, 0]], float)
W_K = np.array([[0, 1], [1, 0], [0, -1]], float)
W_V = np.array([[1, 0], [0, 1], [1, 1]], float)
Q, K, V = X @ W_Q, X @ W_K, X @ W_V
SCORES = Q @ K.T / np.sqrt(2)
WEIGHTS = np.exp(SCORES) / np.exp(SCORES).sum(1, keepdims=True)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fmt(v):
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}"


# ---------------------------------------------------------------- fig01 회의실 비유
def fig01_meeting_room():
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    ax.set_xlim(0, 9.6)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    xs = [1.2, 4.2, 7.2]
    tags = ["행위자", "먹을 것", "동작"]
    says = ["나는 고양이", "나는 생선", "나는 '먹다'"]
    head_top = 2.32
    for x, word, tag, say in zip(xs, WORDS, tags, says):
        ax.add_patch(FancyBboxPatch((x - 0.55, 0.55), 1.1, 1.0, boxstyle="round,pad=0.02,rounding_size=0.3",
                                    fc=NEUTRAL_FILL, ec=INK_2, lw=1))
        ax.add_patch(Circle((x, 1.95), 0.34, fc=NEUTRAL_FILL, ec=INK_2, lw=1))
        ax.add_patch(FancyBboxPatch((x - 0.48, 0.85), 0.96, 0.36, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc="white", ec=K_COLOR, lw=2))
        ax.text(x, 1.03, tag, ha="center", va="center", fontsize=10, color=INK)
        ax.text(x, 0.3, word, ha="center", va="center", fontsize=13, color=INK, weight="bold")
        ax.add_patch(FancyBboxPatch((x + 0.68, 1.12), 1.25, 0.42, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=V_COLOR, lw=2))
        ax.text(x + 1.305, 1.33, say, ha="center", va="center", fontsize=9.5, color=INK)
    # 먹었다의 질문: 자기 자신을 포함한 모든 사람의 명찰을 본다
    qx, qy = 6.3, 3.75
    ax.add_patch(FancyBboxPatch((qx - 0.95, qy), 1.9, 0.5, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=Q_COLOR, lw=2))
    ax.text(qx, qy + 0.25, "먹었다: 무엇을 먹었지?", ha="center", va="center", fontsize=10.5, color=INK)
    for x, w in zip(xs, WEIGHTS[2]):
        start = np.array([qx, qy])
        end = np.array([x, head_top])
        ax.add_patch(FancyArrowPatch(tuple(start), tuple(end), arrowstyle="-|>", mutation_scale=14,
                                     lw=1 + 7 * w, color=Q_COLOR, alpha=0.85, shrinkA=2, shrinkB=3))
        mid = start + 0.55 * (end - start)
        ax.text(mid[0], mid[1], f"{w:.2f}", ha="center", va="center", fontsize=10.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    for i, (c, label) in enumerate([(Q_COLOR, "쿼리: 내가 궁금한 것"), (K_COLOR, "키: 목에 건 명찰"),
                                    (V_COLOR, "값: 건넬 발언")]):
        ax.add_patch(Rectangle((0.15, 4.4 - i * 0.32), 0.22, 0.18, fc="white", ec=c, lw=2))
        ax.text(0.47, 4.49 - i * 0.32, label, va="center", fontsize=10, color=INK_2)
    save(fig, "fig01_meeting_room.png")


# ---------------------------------------------------------------- fig02 Q, K, V 만들기
def draw_matrix(ax, x0, y0, data, rows, cols, color, title, cell=0.55, label_rows=True):
    n, m = data.shape
    for i in range(n):
        for j in range(m):
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell,
                                   fc="white", ec=color, lw=1.5))
            ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, fmt(data[i, j]),
                    ha="center", va="center", fontsize=11, color=INK)
    for j, c in enumerate(cols):
        ax.text(x0 + (j + 0.5) * cell, y0 + 0.08, c, ha="center", va="bottom", fontsize=8.5, color=INK_2)
    if label_rows:
        for i, r in enumerate(rows):
            ax.text(x0 - 0.1, y0 - (i + 0.5) * cell, r, ha="right", va="center", fontsize=10, color=INK)
    ax.text(x0 + m * cell / 2, y0 + 0.42, title, ha="center", va="bottom", fontsize=11.5, color=color,
            weight="bold")


def fig02_qkv_split():
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0.2, 8.5)
    ax.axis("off")
    draw_matrix(ax, 1.2, 5.6, X, WORDS, ["명사", "동사", "행위자"], INK_2, "입력 X (단어 벡터)")
    targets = [
        (Q, Q_COLOR, "쿼리 Q = X$W^{Q}$", ["동작?", "먹을 것?"], "무엇을 찾나"),
        (K, K_COLOR, "키 K = X$W^{K}$", ["동작", "먹을 것"], "무엇을 내세우나"),
        (V, V_COLOR, "값 V = X$W^{V}$", ["내용 1", "내용 2"], "무엇을 건네나"),
    ]
    cell = 0.6
    for (mat, color, title, cols, sub), y in zip(targets, [7.7, 5.0, 2.3]):
        x0 = 6.1
        draw_matrix(ax, x0, y, mat, WORDS, cols, color, title, cell=cell)
        ax.text(x0 + 2 * cell + 0.15, y - 1.5 * cell, sub, ha="left", va="center", fontsize=9.5, color=INK_2)
        ax.add_patch(FancyArrowPatch((2.95, 4.75), (x0 - 1.0, y - 1.5 * cell), arrowstyle="-|>",
                                     mutation_scale=14, lw=1.8, color=color))
    ax.text(2.02, 3.4, "같은 X에서\n서로 다른 행렬 세 개로\n세 가지 역할을 뽑아냅니다",
            ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.5)
    save(fig, "fig02_qkv_split.png")


# ---------------------------------------------------------------- fig03 점수표와 가중치
def heat(ax, data, title, rows, cols, vmax=None, fmt_str="{:.2f}"):
    vmax = vmax if vmax is not None else data.max()
    ax.imshow(data, cmap=SEQ, vmin=0, vmax=vmax)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            ax.text(j, i, fmt_str.format(v), ha="center", va="center", fontsize=12,
                    color="white" if v > 0.6 * vmax else INK)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, pad=10)


def fig03_score_table():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    heat(axes[0], SCORES, "① 점수표 $QK^{\\top}/\\sqrt{d_k}$", WORDS, WORDS, vmax=1.0)
    heat(axes[1], WEIGHTS, "② 소프트맥스를 거친 어텐션 가중치", WORDS, WORDS, vmax=1.0)
    for ax in axes:
        ax.set_xlabel("키 (바라보는 대상)")
        ax.set_ylabel("쿼리 (묻는 쪽)", labelpad=10)
    axes[1].text(2.65, 1, "행마다\n합 = 1", ha="left", va="center", fontsize=10, color=INK_2)
    fig.tight_layout(w_pad=4)
    save(fig, "fig03_score_table.png")


# ---------------------------------------------------------------- fig04 내적의 분포
def fig04_dot_product_spread():
    rng = np.random.default_rng(42)
    dims = [4, 64, 512]
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey="row")
    bins = np.linspace(-70, 70, 141)
    for j, d in enumerate(dims):
        q = rng.standard_normal((20000, d))
        k = rng.standard_normal((20000, d))
        dot = (q * k).sum(1)
        for i, (vals, name) in enumerate([(dot, "나누기 전"), (dot / np.sqrt(d), "$\\sqrt{d_k}$로 나눈 뒤")]):
            ax = axes[i, j]
            ax.hist(vals, bins=bins, color=DATA_COLOR, alpha=0.9, rwidth=0.85)
            ax.text(0.97, 0.9, f"표준편차 {vals.std():.1f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=10, color=INK)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.set_axisbelow(True)
            for s in ["top", "right"]:
                ax.spines[s].set_visible(False)
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"$d_k$ = {d}")
            if j == 0:
                ax.set_ylabel(name, color=INK, fontsize=11)
    axes[1, 1].set_xlabel("쿼리와 키의 내적 값")
    fig.tight_layout()
    save(fig, "fig04_dot_product_spread.png")


# ---------------------------------------------------------------- fig05 소프트맥스 포화
def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def fig05_softmax_saturation():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    cases = [(np.array([8.0, 0.0, -8.0]), "나누기 전: 점수 [8, 0, -8]"),
             (np.array([1.0, 0.0, -1.0]), "$\\sqrt{64}$ = 8로 나눈 뒤: 점수 [1, 0, -1]")]
    for ax, (s, title) in zip(axes, cases):
        p = softmax(s)
        bars = ax.bar(["키 1", "키 2", "키 3"], p, color=DATA_COLOR, width=0.55)
        for b, v in zip(bars, p):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=11, color=INK)
        ax.set_ylim(0, 1.15)
        ax.set_title(title)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("어텐션 가중치")
    fig.tight_layout(w_pad=3)
    save(fig, "fig05_softmax_saturation.png")


# ---------------------------------------------------------------- fig06 멀티헤드
def fig06_multihead():
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    h = 8

    def block(x, y, w, hgt, color, label, slices=0, fill="white"):
        ax.add_patch(Rectangle((x, y), w, hgt, fc=fill, ec=color, lw=1.8))
        for s in range(1, slices):
            ax.plot([x + w * s / slices] * 2, [y, y + hgt], color=color, lw=0.8)
        if label:
            ax.text(x + w / 2, y - 0.12, label, ha="center", va="top", fontsize=9.5, color=INK_2)

    def arrow(p, q, text=None, dy=0.15):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.5, color=INK_2))
        if text:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha="center", va="bottom",
                    fontsize=9.5, color=INK)

    block(0.2, 1.9, 1.3, 0.8, INK_2, "X  (n, 512)", fill=NEUTRAL_FILL)
    ys = [3.3, 1.9, 0.5]
    for (c, name), y in zip([(Q_COLOR, "Q"), (K_COLOR, "K"), (V_COLOR, "V")], ys):
        block(2.6, y, 1.6, 0.8, c, None, slices=h)
        ax.text(2.6, y + 0.95, name, ha="left", va="center", fontsize=12, color=c, weight="bold")
        arrow((1.5, 2.3), (2.55, y + 0.4))
    ax.text(3.4, 4.4, "① 투영한 뒤 8조각으로 나누기\n(n, 512) → (8, n, 64)", ha="center", va="bottom",
            fontsize=9.5, color=INK)
    # 헤드별 어텐션
    for i in range(h):
        y = 0.45 + (h - 1 - i) * 0.47
        ax.add_patch(FancyBboxPatch((5.2, y), 1.3, 0.34, boxstyle="round,pad=0.01,rounding_size=0.06",
                                    fc=NEUTRAL_FILL, ec=INK_2, lw=1))
        ax.text(5.85, y + 0.17, f"헤드 {i + 1}", ha="center", va="center", fontsize=9, color=INK)
    ax.text(5.85, 4.4, "② 헤드마다 따로 어텐션\n(n, 64)짜리 8개", ha="center", va="bottom",
            fontsize=9.5, color=INK)
    arrow((4.25, 2.3), (5.1, 2.3))
    # 이어 붙이기
    block(7.3, 1.9, 1.3, 0.8, INK_2, "(n, 512)", slices=h)
    arrow((6.6, 2.3), (7.2, 2.3))
    ax.text(7.95, 4.4, "③ 이어 붙이기\n(Concat)", ha="center", va="bottom", fontsize=9.5, color=INK)
    # 섞기
    block(9.5, 1.9, 1.3, 0.8, INK_2, "출력  (n, 512)", fill=NEUTRAL_FILL)
    arrow((8.65, 2.3), (9.4, 2.3), "$\\times W^{O}$")
    ax.text(10.15, 4.4, "④ 섞기\n(헤드 사이 정보 교환)", ha="center", va="bottom", fontsize=9.5, color=INK)
    save(fig, "fig06_multihead.png")


# ---------------------------------------------------------------- fig07 마스크
def mask_grid(ax, allowed, rows, cols, title):
    n, m = allowed.shape
    for i in range(n):
        for j in range(m):
            ok = allowed[i, j]
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc="#cce3fd" if ok else MASK_FILL, ec="white", lw=2))
            ax.text(j + 0.5, n - 0.5 - i, "0" if ok else "$-\\infty$", ha="center", va="center",
                    fontsize=11, color=INK if ok else INK_2)
    ax.set_xlim(0, m)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(m) + 0.5, cols, fontsize=9.5)
    ax.set_yticks(np.arange(n) + 0.5, rows[::-1], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_aspect("equal")
    ax.set_title(title, pad=34)


def fig07_masks():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    toks = ["고양이가", "생선을", "먹었다", "[PAD]", "[PAD]"]
    pad_allowed = np.array([[j < 3 for j in range(5)] for _ in range(5)])
    mask_grid(axes[0], pad_allowed, toks, toks, "패딩 마스크: 빈칸([PAD])은 보지 않기")
    toks2 = ["나는", "오늘", "사과를", "먹었다", "."]
    causal = np.tril(np.ones((5, 5), bool))
    mask_grid(axes[1], causal, toks2, toks2, "인과 마스크: 뒤(미래)의 단어는 보지 않기")
    for ax in axes:
        ax.set_ylabel("쿼리 (묻는 쪽)", color=INK_2, labelpad=12)
    fig.text(0.5, 0.02, "칸에 적힌 값을 점수에 더합니다. $-\\infty$를 더한 칸은 소프트맥스를 거치면 가중치가 정확히 0이 됩니다.",
             ha="center", fontsize=10, color=INK_2)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
    save(fig, "fig07_masks.png")


if __name__ == "__main__":
    fig01_meeting_room()
    fig02_qkv_split()
    fig03_score_table()
    fig04_dot_product_spread()
    fig05_softmax_saturation()
    fig06_multihead()
    fig07_masks()
