"""0.3 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch03-matrices/images/make_figures.py

그림 1~9는 이 스크립트가, 그림 10~11(거듭 곱하기, 손글씨 7의 저랭크 근사)은 노트북 01이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 첫 번째 기본 화살표(가로)는 주황, 두 번째(세로)는 초록, 모양은 보라입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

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

HOUSE = np.array([[0, 0], [1.6, 0], [1.6, 1.2], [0.8, 2.0], [0, 1.2]], dtype=float)   # 집 모양(오각형)
DOOR = np.array([[0.6, 0], [1.0, 0], [1.0, 0.6], [0.6, 0.6]], dtype=float)


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def vec(ax, start, end, color=DATA, lw=2.4, ms=16, alpha=1.0, z=4):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, alpha=alpha, zorder=z))


def frame(ax, lim=3.2):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#dddddd")


def warped_grid(ax, M, n=4, color="#c9c2ee", lw=0.9):
    """모눈종이의 선들을 행렬 M으로 옮겨 그린다."""
    t = np.linspace(-n, n, 50)
    for k in range(-n, n + 1):
        for line in (np.stack([t, np.full_like(t, k)]), np.stack([np.full_like(t, k), t])):
            p = M @ line
            ax.plot(p[0], p[1], color=color if k else "#9a8fe0", lw=lw if k else 1.3, zorder=1)


def shape(ax, M, alpha=0.85):
    h = (M @ HOUSE.T).T
    d = (M @ DOOR.T).T
    ax.add_patch(Polygon(h, closed=True, fc=DATA_SOFT, ec=DATA, lw=2, alpha=alpha, zorder=2))
    ax.add_patch(Polygon(d, closed=True, fc=DATA, ec=DATA, lw=1, alpha=alpha, zorder=3))


def basis(ax, M, labels=True):
    e1, e2 = M[:, 0], M[:, 1]
    vec(ax, (0, 0), e1, ACCENT, lw=2.6)
    vec(ax, (0, 0), e2, GOOD, lw=2.6)
    if labels:
        ax.text(e1[0] + 0.12, e1[1] - 0.35, f"({e1[0]:g}, {e1[1]:g})", color=ACCENT, fontsize=10)
        ax.text(e2[0] + 0.12, e2[1] + 0.1, f"({e2[0]:g}, {e2[1]:g})", color=GOOD, fontsize=10)


def fig01_two_stores():
    """행렬 × 벡터 = 행마다 내적: 두 가게의 영수증을 한꺼번에."""
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    ax.axis("off")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.2)
    rows = [("가게 A", [500, 1000, 200]), ("가게 B", [600, 800, 300])]
    cnt = [3, 2, 5]
    ax.text(0.2, 3.75, "가게마다 한 개 값 (행렬, 2행 3열)", fontsize=11, color=ACCENT, weight="bold")
    ax.text(0.95, 3.25, "사과     배      귤", fontsize=10, color=INK_2)
    for i, (name, prices) in enumerate(rows):
        y = 2.45 - i * 0.85
        ax.text(0.2, y, name, fontsize=10.5, va="center")
        for j, p in enumerate(prices):
            ax.add_patch(Rectangle((0.95 + j * 0.85, y - 0.3), 0.8, 0.6, fc=ACCENT_SOFT, ec=ACCENT))
            ax.text(1.35 + j * 0.85, y, f"{p}", ha="center", va="center", fontsize=10)
    ax.add_patch(Rectangle((0.85, 0.85), 2.65, 2.05, fill=False, ec=ACCENT, lw=1.6))
    ax.text(3.85, 2.0, "×", fontsize=18, ha="center", va="center", color=INK_2)
    ax.text(4.25, 3.75, "개수 (벡터)", fontsize=11, color=DATA, weight="bold")
    for j, c in enumerate(cnt):
        ax.add_patch(Rectangle((4.4, 2.75 - j * 0.75), 0.8, 0.6, fc=DATA_SOFT, ec=DATA))
        ax.text(4.8, 3.05 - j * 0.75, str(c), ha="center", va="center", fontsize=11)
    ax.text(5.65, 2.0, "=", fontsize=18, ha="center", va="center", color=INK_2)
    totals = [sum(p * c for p, c in zip(prices, cnt)) for _, prices in rows]
    ax.text(6.05, 3.75, "가게마다 합계 (벡터)", fontsize=11, color=INK, weight="bold")
    for i, t in enumerate(totals):
        y = 2.45 - i * 0.85
        ax.add_patch(Rectangle((6.15, y - 0.3), 1.2, 0.6, fc=NEUTRAL_FILL, ec=INK_2))
        ax.text(6.75, y, f"{t:,}", ha="center", va="center", fontsize=11)
        expr = " + ".join(f"{p}×{c}" for p, c in zip(rows[i][1], cnt))
        ax.text(7.6, y, f"← {rows[i][0]}의 행 · 개수 = {expr}", va="center", fontsize=10, color=INK_2)
    ax.text(0.2, 0.25, "행렬 × 벡터 = 행마다 하나씩 내적(0.2)을 한꺼번에. 결과는 행의 수만큼의 숫자(벡터)", fontsize=11)
    save(fig, "fig01_two_stores.png")


def fig02_grid():
    """행렬은 모눈종이를 비트는 기계: 기본 화살표 두 개가 어디로 가는지만 정하면 된다."""
    M = np.array([[1.5, 0.6], [0.3, 1.1]])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    ax = axes[0]
    frame(ax)
    warped_grid(ax, np.eye(2), color="#e3e3e3")
    shape(ax, np.eye(2))
    basis(ax, np.eye(2))
    ax.set_title("바꾸기 전: 가로 (1, 0), 세로 (0, 1)", fontsize=11.5)
    ax = axes[1]
    frame(ax)
    warped_grid(ax, M)
    shape(ax, M)
    basis(ax, M)
    ax.set_title("행렬 [[1.5, 0.6], [0.3, 1.1]]을 곱한 뒤", fontsize=11.5)
    fig.text(0.5, 0.02, "행렬의 첫째 열 (1.5, 0.3) = 가로 화살표가 가는 곳, 둘째 열 (0.6, 1.1) = 세로 화살표가 가는 곳.\n"
                        "모눈의 칸은 모두 같은 모양으로 바뀌고, 곧은 선은 곧은 선으로, 원점은 그대로 남는다(선형 변환).",
             ha="center", fontsize=10.5, color=INK_2)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig02_grid.png")


def fig03_gallery():
    """행렬 기계 다섯 가지."""
    t = np.radians(40)
    machines = [("늘이기", np.array([[2.0, 0], [0, 0.6]]), "가로 2배, 세로 0.6배"),
                ("돌리기(40°)", np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]), "모양과 크기는 그대로"),
                ("기울이기", np.array([[1, 0.8], [0, 1]]), "위로 갈수록 오른쪽으로 밀림"),
                ("뒤집기", np.array([[-1, 0], [0, 1]]), "세로축을 거울로"),
                ("납작하게", np.array([[1, 0.5], [0.5, 0.25]]), "평면 전체가 직선 하나로")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 4.4))
    for ax, (name, M, desc) in zip(axes, machines):
        frame(ax, 3.4)
        warped_grid(ax, M, n=4)
        shape(ax, M)
        basis(ax, M, labels=False)
        ax.set_title(name, fontsize=12.5, weight="bold")
        a, b, c, d = M.ravel()
        ax.set_xlabel(f"[[{a:.2g}, {b:.2g}], [{c:.2g}, {d:.2g}]]\n{desc}".replace("-", "−"), fontsize=10, color=INK_2)
    fig.suptitle("행렬 하나 = 공간을 바꾸는 기계 하나 (주황 = 가로 화살표가 간 곳, 초록 = 세로 화살표가 간 곳)", fontsize=12.5)
    plt.tight_layout()
    save(fig, "fig03_gallery.png")


def fig04_columns():
    """행렬 × 벡터 = 열들을 섞기: A(2, 1) = 2 × 첫째 열 + 1 × 둘째 열."""
    M = np.array([[1.5, 0.6], [0.3, 1.1]])
    x = np.array([2, 1])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2))
    ax = axes[0]
    frame(ax, 4.3)
    warped_grid(ax, np.eye(2), n=5, color="#e3e3e3")
    vec(ax, (0, 0), (2, 0), ACCENT, lw=2)
    vec(ax, (2, 0), (2, 1), GOOD, lw=2)
    vec(ax, (0, 0), x, DATA, lw=3)
    ax.text(0.7, -0.45, "2 × (1, 0)", color=ACCENT, fontsize=10.5)
    ax.text(2.15, 0.4, "1 × (0, 1)", color=GOOD, fontsize=10.5)
    ax.text(0.6, 0.75, "x = (2, 1)", color=DATA, fontsize=11.5, weight="bold")
    ax.set_title("바꾸기 전: 가로로 2, 세로로 1", fontsize=11.5)
    ax = axes[1]
    frame(ax, 4.3)
    warped_grid(ax, M, n=5)
    c1, c2 = M[:, 0], M[:, 1]
    vec(ax, (0, 0), 2 * c1, ACCENT, lw=2)
    vec(ax, 2 * c1, 2 * c1 + c2, GOOD, lw=2)
    vec(ax, (0, 0), M @ x, DATA, lw=3)
    ax.text(1.1, -0.15, "2 × (1.5, 0.3)", color=ACCENT, fontsize=10.5)
    ax.text(3.75, 1.05, "1 × (0.6, 1.1)", color=GOOD, fontsize=10.5, ha="left")
    ax.text(0.2, 1.55, f"Ax = ({(M @ x)[0]:g}, {(M @ x)[1]:g})", color=DATA, fontsize=11.5, weight="bold")
    ax.set_title("바꾼 뒤: 같은 지시문을 바뀐 화살표로 따른다", fontsize=11.5)
    fig.suptitle("행렬 × 벡터 = 열들을 벡터의 숫자만큼 섞기: A(2, 1) = 2 × (1.5, 0.3) + 1 × (0.6, 1.1) = (3.6, 1.7)", fontsize=12)
    plt.tight_layout()
    save(fig, "fig04_columns.png")


def fig05_order():
    """행렬 곱 = 기계 이어 붙이기. 순서를 바꾸면 결과가 달라진다."""
    t = np.radians(90)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]).round(10)
    S = np.array([[2.0, 0], [0, 0.7]])
    fig, axes = plt.subplots(2, 3, figsize=(12, 8.8))
    rows = [("먼저 늘이기(S), 다음 돌리기(R)  →  RS", S, R @ S), ("먼저 돌리기(R), 다음 늘이기(S)  →  SR", R, S @ R)]
    for r, (title, first, both) in enumerate(rows):
        for c, (M, sub) in enumerate([(np.eye(2), "처음"), (first, "기계 하나를 지난 뒤"), (both, "두 기계를 지난 뒤")]):
            ax = axes[r, c]
            frame(ax, 3.5)
            warped_grid(ax, M, n=4)
            shape(ax, M)
            basis(ax, M, labels=False)
            ax.set_title(sub, fontsize=11)
    fig.suptitle("행렬 곱 = 기계를 이어 붙이기. 오른쪽 행렬이 먼저 일한다. 순서를 바꾸면 집이 다르게 놓인다(RS ≠ SR)", fontsize=12.5)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.subplots_adjust(hspace=0.32)
    for r, (title, _, _) in enumerate(rows):
        pos = axes[r, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.035, title, fontsize=12, weight="bold", color=DATA)
    save(fig, "fig05_order.png")


def fig06_shapes():
    """shape 맞추기: (m × n) @ (n × p) = (m × p)."""
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.axis("off")
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.4)

    def block(x, y, rows, cols, fc, ec, label, cell=0.32):
        ax.add_patch(Rectangle((x, y - rows * cell), cols * cell, rows * cell, fc=fc, ec=ec, lw=1.6))
        for i in range(1, rows):
            ax.plot([x, x + cols * cell], [y - i * cell] * 2, color=ec, lw=0.4, alpha=0.6)
        for j in range(1, cols):
            ax.plot([x + j * cell] * 2, [y, y - rows * cell], color=ec, lw=0.4, alpha=0.6)
        ax.text(x + cols * cell / 2, 1.85, label, ha="center", va="top", fontsize=11.5)

    block(0.4, 3.6, 4, 3, ACCENT_SOFT, ACCENT, "A: 4 × 3")
    ax.text(1.85, 2.9, "@", fontsize=18, ha="center", va="center")
    block(2.3, 3.6, 3, 5, DATA_SOFT, DATA, "B: 3 × 5")
    ax.text(4.35, 2.9, "=", fontsize=18, ha="center", va="center")
    block(4.8, 3.6, 4, 5, NEUTRAL_FILL, INK_2, "AB: 4 × 5")
    ax.annotate("", xy=(3.0, 1.2), xytext=(1.2, 1.2), arrowprops=dict(arrowstyle="<->", color=GOOD, lw=1.8))
    ax.text(2.1, 0.85, "A의 열 수(3) = B의 행 수(3)", ha="center", fontsize=10.5, color=GOOD)
    ax.text(7.2, 3.2, "규칙", fontsize=12, weight="bold")
    ax.text(7.2, 2.6, "(m × n) @ (n × p) = (m × p)", fontsize=12)
    ax.text(7.2, 2.0, "· 안쪽 두 수(n)가 같아야 곱할 수 있다", fontsize=10.5, color=INK_2)
    ax.text(7.2, 1.55, "· 결과는 바깥 두 수(m, p)", fontsize=10.5, color=INK_2)
    ax.text(7.2, 1.1, "· 결과의 (i, j) 칸 = A의 i행 · B의 j열(내적)", fontsize=10.5, color=INK_2)
    save(fig, "fig06_shapes.png")


def fig07_tensor():
    """스칼라, 벡터, 행렬, 텐서: 숫자 상자의 차원."""
    fig = plt.figure(figsize=(14, 4.4))
    titles = ["스칼라 (0차원)\nshape ()", "벡터 (1차원)\nshape (5,)", "행렬 (2차원)\nshape (3, 5)", "텐서 (3차원)\nshape (2, 3, 5)"]
    examples = ["온도 하나: 23", "토큰 하나의 임베딩", "문장 하나 = 토큰 3개 × 5차원", "문장 2개 묶음(배치) × 토큰 3개 × 5차원"]
    for k in range(4):
        ax = fig.add_subplot(1, 4, k + 1, projection="3d")
        ax.set_axis_off()
        shapes = {0: (1, 1, 1), 1: (1, 5, 1), 2: (1, 5, 3), 3: (2, 5, 3)}[k]
        colors = [DATA, ACCENT]
        filled = np.zeros(shapes, dtype=bool)
        filled[:] = True
        facecolors = np.empty(shapes, dtype=object)
        for i in range(shapes[0]):
            facecolors[i] = [DATA_SOFT, ACCENT_SOFT][i]
        ax.voxels(filled, facecolors=facecolors, edgecolor=DATA, linewidth=0.7, shade=False)
        ax.set_box_aspect((max(shapes[0], 1), 5, 3))
        ax.view_init(elev=22, azim=-60)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 5)
        ax.set_zlim(0, 3)
        ax.set_title(titles[k], fontsize=11.5)
        ax.text2D(0.5, -0.02, examples[k], transform=ax.transAxes, ha="center", fontsize=10, color=INK_2)
    fig.suptitle("숫자를 담는 상자의 차원: shape는 축마다 몇 칸인지 적은 것", fontsize=12.5, y=1.02)
    plt.tight_layout()
    save(fig, "fig07_tensor.png")


def fig08_qkt():
    """전치와 QKᵀ: 모든 쌍의 내적을 한 번에."""
    Q = np.array([[1, 2], [0, 1], [2, -1]])
    K = np.array([[1, 0], [1, 1], [0, 2], [-1, 1]])
    S = Q @ K.T
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.axis("off")
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.8)

    def table(x, y, M, fc, ec, title, rowlab=None, collab=None, cell=0.55):
        r, c = M.shape
        for i in range(r):
            for j in range(c):
                ax.add_patch(Rectangle((x + j * cell, y - (i + 1) * cell), cell, cell, fc=fc, ec=ec, lw=1))
                ax.text(x + (j + 0.5) * cell, y - (i + 0.5) * cell, f"{M[i, j]:g}".replace("-", "−"), ha="center", va="center", fontsize=10.5)
        ax.text(x + c * cell / 2, y + 0.18, title, ha="center", fontsize=11, weight="bold")
        if rowlab:
            for i, l in enumerate(rowlab):
                ax.text(x - 0.12, y - (i + 0.5) * cell, l, ha="right", va="center", fontsize=10, color=INK_2)
        if collab:
            for j, l in enumerate(collab):
                ax.text(x + (j + 0.5) * cell, y - r * cell - 0.22, l, ha="center", va="top", fontsize=10, color=INK_2)

    table(0.9, 3.9, Q, DATA_SOFT, DATA, "Q (3 × 2)", rowlab=["q1", "q2", "q3"])
    ax.text(2.4, 3.05, "@", fontsize=16, ha="center", va="center")
    table(2.9, 3.9, K.T, ACCENT_SOFT, ACCENT, "Kᵀ (2 × 4)", collab=["k1", "k2", "k3", "k4"])
    ax.text(5.35, 3.05, "=", fontsize=16, ha="center", va="center")
    table(5.95, 3.9, S, NEUTRAL_FILL, INK_2, "QKᵀ (3 × 4) 점수표", rowlab=["q1", "q2", "q3"], collab=["k1", "k2", "k3", "k4"])
    ax.add_patch(Rectangle((5.95 + 2 * 0.55, 3.9 - 1 * 0.55), 0.55, 0.55, fill=False, ec=GOOD, lw=2.4))
    ax.text(8.4, 3.45, "q1 · k3 = 1×0 + 2×2 = 4", fontsize=10.5, color=GOOD)
    ax.text(0.3, 0.75, "K는 키를 행으로 쌓은 4 × 2 행렬. 행과 열을 뒤집은 Kᵀ(전치)를 곱하면\n"
                       "모든 쿼리와 모든 키의 내적이 한 번에 나온다 — 1.9 셀프 어텐션의 점수표", fontsize=10.5, color=INK_2)
    save(fig, "fig08_qkt.png")


def fig09_rank1():
    """랭크 1: 구구단 표는 (열 하나) × (행 하나). 평면을 직선으로 누른다."""
    fig = plt.figure(figsize=(13, 5.0))
    ax = fig.add_subplot(1, 2, 1)
    ax.axis("off")
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 6.2)
    u = np.arange(1, 6)
    v = np.arange(1, 6)
    T = np.outer(u, v)
    cell = 0.72
    x0, y0 = 1.3, 5.2
    for j, vv in enumerate(v):
        ax.add_patch(Rectangle((x0 + j * cell, y0), cell, cell * 0.75, fc=ACCENT_SOFT, ec=ACCENT))
        ax.text(x0 + (j + 0.5) * cell, y0 + cell * 0.37, str(vv), ha="center", va="center", fontsize=11)
    for i, uu in enumerate(u):
        ax.add_patch(Rectangle((x0 - cell * 0.9, y0 - (i + 1) * cell), cell * 0.75, cell, fc=GOOD_SOFT, ec=GOOD))
        ax.text(x0 - cell * 0.52, y0 - (i + 0.5) * cell, str(uu), ha="center", va="center", fontsize=11)
        for j in range(5):
            ax.add_patch(Rectangle((x0 + j * cell, y0 - (i + 1) * cell), cell, cell, fc=DATA_SOFT, ec=DATA, lw=0.8))
            ax.text(x0 + (j + 0.5) * cell, y0 - (i + 0.5) * cell, str(T[i, j]), ha="center", va="center", fontsize=11)
    ax.text(x0 + 2.5 * cell, 0.75, "숫자 25개짜리 표가 숫자 10개(열 5 + 행 5)로 만들어진다\n= 랭크 1 행렬 (열 벡터 × 행 벡터)", ha="center", fontsize=10.5, color=INK_2)
    ax.set_title("구구단 표 = (1~5의 열) × (1~5의 행)", fontsize=12)
    ax = fig.add_subplot(1, 2, 2)
    M = np.array([[1, 0.5], [0.5, 0.25]])
    frame(ax, 2.6)
    warped_grid(ax, np.eye(2), n=3, color="#ececec")
    pts = np.random.default_rng(0).uniform(-2, 2, (35, 2))
    out = pts @ M.T
    for p, q in zip(pts, out):
        ax.plot([p[0], q[0]], [p[1], q[1]], color="#d0d0d0", lw=0.6, zorder=1)
    ax.scatter(pts[:, 0], pts[:, 1], s=14, color=GOOD, zorder=3, label="바꾸기 전의 점")
    ax.scatter(out[:, 0], out[:, 1], s=14, color=DATA, zorder=4, label="랭크 1 행렬을 곱한 뒤")
    tt = np.linspace(-2.6, 2.6, 2)
    ax.plot(tt, tt * 0.5, color=DATA, lw=1, ls="--", zorder=2)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("랭크 1: 평면 전체가 직선 하나로 눌린다\n[[1, 0.5], [0.5, 0.25]] = (1, 0.5)ᵀ × (1, 0.5)", fontsize=11)
    plt.tight_layout()
    save(fig, "fig09_rank1.png")


if __name__ == "__main__":
    fig01_two_stores()
    fig02_grid()
    fig03_gallery()
    fig04_columns()
    fig05_order()
    fig06_shapes()
    fig07_tensor()
    fig08_qkt()
    fig09_rank1()
