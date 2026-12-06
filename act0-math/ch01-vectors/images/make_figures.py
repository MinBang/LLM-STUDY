"""0.1 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch01-vectors/images/make_figures.py

그림 1~10은 이 스크립트가, 그림 11(손글씨 숫자 사이의 거리)은 노트북 01이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 0막에서 첫 번째 벡터는 보라, 두 번째 벡터는 주황, 결과는 진회색입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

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


def vec(ax, start, end, color=DATA, lw=2.4, ms=16, ls="-", alpha=1.0, z=3):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, alpha=alpha, zorder=z))


def grid(ax, xlim, ylim, ticks=True):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks(range(int(np.ceil(xlim[0])), int(xlim[1]) + 1))
    ax.set_yticks(range(int(np.ceil(ylim[0])), int(ylim[1]) + 1))
    ax.grid(True, color="#e6e6e6", lw=0.8, zorder=0)
    ax.axhline(0, color=FADED, lw=1, zorder=1)
    ax.axvline(0, color=FADED, lw=1, zorder=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if not ticks:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    ax.tick_params(labelsize=9)


def fig01_treasure_map():
    """벡터 = 지시문: '동쪽으로 3걸음, 북쪽으로 2걸음'."""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    grid(ax, (-0.5, 7.5), (-0.5, 5.5), ticks=False)
    ax.add_patch(Rectangle((-0.5, -0.5), 8, 6, fc="#fbf6ea", ec="none", zorder=0))
    ax.grid(True, color="#e8dfc8", lw=0.8)
    ax.plot(1, 1, "o", ms=11, color=INK, zorder=5)
    ax.text(1, 0.55, "출발", ha="center", va="top", fontsize=11)
    vec(ax, (1, 1), (4, 1), color=FADED, lw=1.6, ms=12, ls="--")
    vec(ax, (4, 1), (4, 3), color=FADED, lw=1.6, ms=12, ls="--")
    ax.text(2.5, 0.72, "동쪽으로 3걸음", ha="center", va="top", fontsize=10, color=INK_2)
    ax.text(4.15, 2.0, "북쪽으로\n2걸음", ha="left", va="center", fontsize=10, color=INK_2)
    vec(ax, (1, 1), (4, 3), color=DATA, lw=3)
    ax.text(2.25, 2.35, "(3, 2)", ha="center", fontsize=15, color=DATA, weight="bold", rotation=33)
    ax.plot(4, 3, marker="*", ms=24, color=ACCENT, zorder=6)
    ax.text(4, 3.45, "보물", ha="center", fontsize=11, color=ACCENT, weight="bold")
    # 두 번째 지시문
    vec(ax, (4, 3), (6, 4.5), color=ACCENT, lw=2.6)
    ax.text(5.15, 4.15, "(2, 1.5)", ha="center", fontsize=12, color=ACCENT, rotation=37)
    ax.text(6.05, 4.75, "다음 보물", ha="center", fontsize=10, color=ACCENT)
    ax.text(7.4, -0.35, "동 →", ha="right", va="bottom", fontsize=9, color=INK_2)
    ax.text(-0.4, 5.4, "↑ 북", ha="left", va="top", fontsize=9, color=INK_2)
    ax.set_title("벡터는 '어느 쪽으로 얼마나'를 적은 지시문: (3, 2) = 동쪽으로 3, 북쪽으로 2", fontsize=11.5)
    save(fig, "fig01_treasure_map.png")


def fig02_same_vector():
    """출발점이 달라도 지시문이 같으면 같은 벡터."""
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    grid(ax, (-1.5, 8.5), (-1.5, 6.5))
    for (x, y) in [(0, 0), (4, -1), (1, 3), (5, 2.5)]:
        vec(ax, (x, y), (x + 3, y + 2), color=DATA if (x, y) == (0, 0) else DATA_SOFT if False else DATA, lw=2.4,
            alpha=1.0 if (x, y) == (0, 0) else 0.45)
        ax.plot(x, y, "o", ms=4, color=INK_2, zorder=4)
    ax.plot(3, 2, "o", ms=8, color=ACCENT, zorder=5)
    ax.text(3.15, 1.6, "점 (3, 2)", fontsize=10, color=ACCENT)
    ax.text(0.2, 1.2, "원점에서 그린\n벡터 (3, 2)", fontsize=10, color=DATA)
    ax.text(6.0, -0.9, "어디서 출발해도\n같은 (3, 2)", fontsize=10, color=INK_2, ha="left")
    ax.set_title("화살표를 옮겨도 길이와 방향이 같으면 같은 벡터. 원점에서 그리면 끝이 점 (3, 2)", fontsize=11)
    save(fig, "fig02_same_vector.png")


def fig03_color_cube():
    """3차원 벡터: 색 (빨강, 초록, 파랑)."""
    fig = plt.figure(figsize=(7.6, 6.6))
    ax = fig.add_subplot(111, projection="3d")
    edges = [((0, 0, 0), (1, 0, 0)), ((0, 0, 0), (0, 1, 0)), ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 1, 0)),
             ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (1, 1, 0)), ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)),
             ((0, 0, 1), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)), ((1, 0, 1), (1, 1, 1)), ((0, 1, 1), (1, 1, 1))]
    for a, b in edges:
        ax.plot(*zip(a, b), color="#cccccc", lw=1)
    colors = [("빨강 (255, 0, 0)", (1, 0, 0)), ("초록 (0, 255, 0)", (0, 1, 0)), ("파랑 (0, 0, 255)", (0, 0, 1)),
              ("노랑 (255, 255, 0)", (1, 1, 0)), ("하양 (255, 255, 255)", (1, 1, 1)), ("회색 (128, 128, 128)", (0.5, 0.5, 0.5)),
              ("주황 (255, 128, 0)", (1, 0.5, 0))]
    for label, c in colors:
        ax.quiver(0, 0, 0, *c, color=INK_2, lw=1.2, arrow_length_ratio=0.06, alpha=0.7)
        ax.scatter(*c, s=170, color=c, edgecolor=INK, linewidth=0.8, depthshade=False, zorder=5)
        off, ha = {"하양 (255, 255, 255)": ((-0.05, 0.0, 0.09), "right"), "노랑 (255, 255, 0)": ((-0.05, 0.0, 0.08), "right"),
                   "초록 (0, 255, 0)": ((-0.03, 0.0, 0.09), "right"), "회색 (128, 128, 128)": ((0.06, 0.0, 0.05), "left"),
                   "주황 (255, 128, 0)": ((0.04, 0.0, 0.07), "left")}.get(label, ((0.03, 0.03, 0.06), "left"))
        ax.text(c[0] + off[0], c[1] + off[1], c[2] + off[2], label, fontsize=9, ha=ha)
    ax.scatter(0, 0, 0, s=120, color="black", depthshade=False)
    ax.text(0.02, -0.05, -0.12, "검정 (0, 0, 0)", fontsize=9)
    ax.set_xlabel("빨강의 양")
    ax.set_ylabel("초록의 양")
    ax.set_zlabel("파랑의 양")
    ax.set_xticks([0, 0.5, 1], ["0", "128", "255"])
    ax.set_yticks([0, 0.5, 1], ["0", "128", "255"])
    ax.set_zticks([0, 0.5, 1], ["0", "128", "255"])
    ax.view_init(elev=22, azim=-58)
    ax.set_title("색 하나 = 숫자 세 개 = 3차원 공간의 점(화살표) 하나", fontsize=12)
    save(fig, "fig03_color_cube.png")


def fig04_addition():
    """벡터 더하기: 이어서 걷기."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    a, b = np.array([3, 1]), np.array([1, 2])
    ax = axes[0]
    grid(ax, (-0.5, 5.5), (-0.5, 4.5))
    vec(ax, (0, 0), a, DATA)
    vec(ax, a, a + b, ACCENT)
    vec(ax, (0, 0), a + b, INK, lw=2.6)
    ax.text(1.6, 0.25, "a = (3, 1)", color=DATA, fontsize=11)
    ax.text(3.75, 1.9, "b = (1, 2)", color=ACCENT, fontsize=11)
    ax.text(1.3, 2.25, "a + b = (4, 3)", color=INK, fontsize=12, weight="bold", rotation=36)
    ax.set_title("a를 걸은 다음 b를 걸으면, 한 번에 a + b를 걸은 것과 같다", fontsize=10.5)
    ax = axes[1]
    grid(ax, (-0.5, 5.5), (-0.5, 4.5))
    vec(ax, (0, 0), a, DATA, alpha=0.5)
    vec(ax, a, a + b, ACCENT, alpha=0.5)
    vec(ax, (0, 0), b, ACCENT)
    vec(ax, b, a + b, DATA)
    vec(ax, (0, 0), a + b, INK, lw=2.6)
    ax.add_patch(plt.Polygon([(0, 0), a, a + b, b], closed=True, fc=NEUTRAL_FILL, ec="none", zorder=0.5))
    ax.text(0.05, 1.25, "b 먼저", color=ACCENT, fontsize=10)
    ax.text(1.6, 2.85, "그다음 a", color=DATA, fontsize=10)
    ax.text(2.4, 1.45, "a + b = b + a", color=INK, fontsize=11, weight="bold")
    ax.set_title("순서를 바꿔 걸어도 도착점은 같다(평행사변형)", fontsize=10.5)
    fig.suptitle("벡터 더하기 = 같은 자리 숫자끼리 더하기: (3, 1) + (1, 2) = (3 + 1, 1 + 2) = (4, 3)", fontsize=12)
    plt.tight_layout()
    save(fig, "fig04_addition.png")


def fig05_scaling():
    """실수배(늘이기, 줄이기, 뒤집기)와 빼기."""
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8))
    ax = axes[0]
    grid(ax, (-3.5, 5.5), (-2.5, 3.5))
    a = np.array([2, 1])
    ax.plot([-3.2, 5.2], [-1.6, 2.6], color=FADED, lw=0.8, ls=":", zorder=1)
    # 같은 줄 위에 겹치므로, 긴 것을 굵고 연하게 아래에, 짧은 것을 가늘고 진하게 위에 그린다
    for k, color, label, lw, z, lab_xy in [(2, ACCENT, "2a = (4, 2)", 7, 2, (3.4, 2.4)), (1, DATA, "a = (2, 1)", 4, 3, (1.5, 1.45)),
                                           (0.5, GOOD, "0.5a = (1, 0.5)", 2.2, 4, (0.6, -0.35)),
                                           (-1, INK_2, "−a = (−2, −1)", 2.4, 3, (-3.3, -1.75))]:
        v = k * a
        vec(ax, (0, 0), tuple(v), color, lw=lw, ms=16 + lw, z=z, alpha=0.55 if k == 2 else 1.0)
        ax.text(*lab_xy, label, color=color, fontsize=10.5)
    ax.set_title("실수배: 같은 줄(점선) 위에서 늘이고(2배), 줄이고(0.5배), 뒤집는다(−1배)", fontsize=10.5)
    ax = axes[1]
    grid(ax, (-0.5, 5.5), (-0.5, 4.5))
    a, b = np.array([4, 3]), np.array([1, 2])
    vec(ax, (0, 0), a, DATA)
    vec(ax, (0, 0), b, ACCENT)
    vec(ax, b, a, INK, lw=2.6)
    ax.text(2.7, 1.55, "a = (4, 3)", color=DATA, fontsize=11)
    ax.text(0.05, 2.25, "b = (1, 2)", color=ACCENT, fontsize=11)
    ax.text(1.7, 2.62, "a − b = (3, 1)", color=INK, fontsize=11.5, weight="bold", rotation=17)
    ax.set_title("빼기: a − b는 b의 끝에서 a의 끝으로 가는 화살표", fontsize=10.5)
    plt.tight_layout()
    save(fig, "fig05_scaling.png")


def fig06_length():
    """길이 = 피타고라스: 2차원과 3차원."""
    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_subplot(1, 2, 1)
    grid(ax, (-0.5, 4.5), (-0.5, 4.5))
    ax.add_patch(plt.Polygon([(0, 0), (3, 0), (3, 4)], closed=True, fc=DATA_SOFT, ec="none", zorder=0.5))
    vec(ax, (0, 0), (3, 4), DATA, lw=3)
    ax.plot([0, 3], [0, 0], color=ACCENT, lw=2.4)
    ax.plot([3, 3], [0, 4], color=GOOD, lw=2.4)
    ax.add_patch(Rectangle((2.75, 0), 0.25, 0.25, fill=False, ec=INK_2))
    ax.text(1.5, -0.35, "3", color=ACCENT, ha="center", fontsize=13)
    ax.text(3.2, 2, "4", color=GOOD, va="center", fontsize=13)
    ax.text(1.05, 2.15, "길이 5", color=DATA, fontsize=13, weight="bold", rotation=53)
    ax.set_title(r"2차원: $\sqrt{3^2 + 4^2} = \sqrt{25} = 5$", fontsize=12)
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    x, y, z = 2, 3, 6
    for (p, q) in [((0, 0, 0), (x, 0, 0)), ((x, 0, 0), (x, y, 0)), ((0, 0, 0), (0, y, 0)), ((0, y, 0), (x, y, 0)),
                   ((0, 0, z), (x, 0, z)), ((x, 0, z), (x, y, z)), ((0, 0, z), (0, y, z)), ((0, y, z), (x, y, z)),
                   ((0, 0, 0), (0, 0, z)), ((x, 0, 0), (x, 0, z)), ((0, y, 0), (0, y, z))]:
        ax.plot(*zip(p, q), color="#cccccc", lw=1)
    ax.plot([0, x], [0, 0], [0, 0], color=ACCENT, lw=2.4)
    ax.plot([x, x], [0, y], [0, 0], color=GOOD, lw=2.4)
    ax.plot([x, x], [y, y], [0, z], color=INK_2, lw=2.4)
    ax.plot([0, x], [0, y], [0, 0], color=FADED, lw=1.6, ls="--")
    ax.quiver(0, 0, 0, x, y, z, color=DATA, lw=3, arrow_length_ratio=0.06)
    ax.text(x / 2, -0.4, 0, "2", color=ACCENT, fontsize=12)
    ax.text(x + 0.15, y / 2, 0, "3", color=GOOD, fontsize=12)
    ax.text(x - 0.25, y + 0.1, z / 2, "6", color=INK_2, fontsize=12, ha="right")
    ax.text(0.9, 1.9, 0.15, "바닥 대각선", color=INK_2, fontsize=9)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_zticks([0, 2, 4, 6])
    ax.text(0.6, 1.4, z * 0.62, "길이 7", color=DATA, fontsize=13, weight="bold")
    ax.view_init(elev=18, azim=-62)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(r"3차원: $\sqrt{2^2 + 3^2 + 6^2} = \sqrt{49} = 7$ (피타고라스를 두 번)", fontsize=12)
    fig.suptitle("벡터의 길이(노름): 숫자마다 제곱해 모두 더하고 제곱근", fontsize=12.5)
    plt.tight_layout()
    save(fig, "fig06_length.png")


def fig07_distance():
    """거리 = 차이 벡터의 길이: 세 학생의 (국어, 수학) 점수."""
    fig, ax = plt.subplots(figsize=(7.4, 6.0))
    people = {"민지": (80, 90), "서준": (85, 60), "하윤": (60, 85)}
    colors = {"민지": DATA, "서준": ACCENT, "하윤": GOOD}
    ax.set_xlim(50, 100)
    ax.set_ylim(50, 100)
    ax.set_aspect("equal")
    ax.grid(True, color="#e6e6e6")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    m = np.array(people["민지"])
    for name in ("서준", "하윤"):
        p = np.array(people[name])
        ax.plot(*zip(m, p), color=colors[name], lw=2, ls="--", zorder=2)
        d = np.linalg.norm(m - p)
        mid = (m + p) / 2
        ax.text(mid[0] + (1.5 if name == "서준" else -1.5), mid[1] + (0 if name == "서준" else 1.5),
                f"거리 {d:.1f}", color=colors[name], fontsize=11, ha="left" if name == "서준" else "right")
    for name, (x, y) in people.items():
        ax.plot(x, y, "o", ms=13, color=colors[name], zorder=4)
        dy = -3.2 if name == "하윤" else 1.4
        ax.text(x + (-1.5 if name == "하윤" else 1.4), y + dy, f"{name} ({x}, {y})", fontsize=11, color=colors[name])
    ax.set_xlabel("국어 점수")
    ax.set_ylabel("수학 점수")
    ax.set_title("민지와 더 비슷한 사람은? 점수 벡터 사이의 거리로 잰다\n" + r"하윤: $\sqrt{20^2 + 5^2} \approx 20.6$ · 서준: $\sqrt{5^2 + 30^2} \approx 30.4$", fontsize=11)
    save(fig, "fig07_distance.png")


def fig08_unit():
    """단위 벡터: 길이는 1로, 방향만 남긴다. 색으로 보면 밝기는 빼고 색감만 남긴다."""
    fig = plt.figure(figsize=(12, 5.2))
    ax = fig.add_subplot(1, 2, 1)
    grid(ax, (-3.5, 4.5), (-2.5, 4.5))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=FADED, lw=1.2)
    ax.text(0.72, -0.95, "반지름 1인 원", fontsize=9, color=INK_2)
    for v, c in [((3, 4), DATA), ((-3, 1), ACCENT), ((1, -2), GOOD), ((4, 1), INK_2)]:
        v = np.array(v, dtype=float)
        u = v / np.linalg.norm(v)
        vec(ax, (0, 0), v, c, lw=1.6, alpha=0.35)
        vec(ax, (0, 0), u, c, lw=2.8)
        ax.text(v[0] * 1.03, v[1] * 1.03 + 0.15, f"({int(v[0])}, {int(v[1])})", color=c, fontsize=10)
    ax.set_title("연한 화살표를 자기 길이로 나누면 진한 화살표(길이 1)", fontsize=10.5)
    ax = fig.add_subplot(1, 2, 2)
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    rows = [((60, 30, 0), "(60, 30, 0)"), ((120, 60, 0), "(120, 60, 0)"), ((240, 120, 0), "(240, 120, 0)")]
    for i, (rgb, label) in enumerate(rows):
        y = 4.6 - i * 1.45
        ax.add_patch(Rectangle((0.3, y), 1.6, 1.0, fc=np.array(rgb) / 255, ec=INK_2))
        ax.text(2.2, y + 0.5, f"{label}   길이 {np.linalg.norm(rgb):.0f}", va="center", fontsize=10.5)
    u = np.array([240, 120, 0]) / np.linalg.norm([240, 120, 0])
    ax.text(0.3, 0.55, f"셋 다 같은 방향 → 단위 벡터는 모두 ({u[0]:.2f}, {u[1]:.2f}, {u[2]:.2f})\n"
                       "= 밝기는 다르지만 '색감'은 같은 주황", fontsize=10.5, color=INK)
    ax.set_title("색 벡터를 2배 하면 같은 색감으로 2배 밝아진다", fontsize=10.5)
    fig.suptitle("단위 벡터: 길이를 1로 맞춰 '방향'만 남기기", fontsize=12.5)
    plt.tight_layout()
    save(fig, "fig08_unit.png")


def fig09_one_hot():
    """원-핫 벡터: 모든 단어가 서로 직각이고 거리가 같다."""
    fig = plt.figure(figsize=(7.4, 6.4))
    ax = fig.add_subplot(111, projection="3d")
    words = [("고양이 (1, 0, 0)", (1, 0, 0), DATA), ("강아지 (0, 1, 0)", (0, 1, 0), ACCENT), ("자동차 (0, 0, 1)", (0, 0, 1), GOOD)]
    pos = {"고양이 (1, 0, 0)": ((1.0, -0.05, -0.16), "center"), "강아지 (0, 1, 0)": ((0.0, 1.0, -0.17), "center"),
           "자동차 (0, 0, 1)": ((0.0, 0.0, 1.1), "center")}
    for label, v, c in words:
        ax.quiver(0, 0, 0, *v, color=c, lw=3, arrow_length_ratio=0.1)
        (x, y, z), ha = pos[label]
        ax.text(x, y, z, label, color=c, fontsize=11, ha=ha)
    pts = [w[1] for w in words]
    for i in range(3):
        for j in range(i + 1, 3):
            ax.plot(*zip(pts[i], pts[j]), color=INK_2, ls="--", lw=1.2)
    ax.text(0.55, 0.55, 0.05, "√2", fontsize=12, color=INK_2)
    ax.text(0.55, 0.02, 0.55, "√2", fontsize=12, color=INK_2)
    ax.text(0.02, 0.55, 0.55, "√2", fontsize=12, color=INK_2)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.1)
    ax.set_zlim(0, 1.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_zlim(-0.05, 1.15)
    ax.view_init(elev=24, azim=40)
    ax.set_title("원-핫 벡터: 단어마다 자기 축 하나. 어느 둘이든 거리가 √2로 같아서\n'고양이와 강아지가 더 가깝다'를 담지 못한다", fontsize=11)
    save(fig, "fig09_one_hot.png")


def fig10_word_map():
    """학습한 단어 벡터(임베딩)의 장난감 지도."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))
    ax = axes[0]
    grid(ax, (-0.5, 6.5), (-0.5, 5.5), ticks=False)
    groups = [(DATA, {"고양이": (1.0, 4.2), "강아지": (1.6, 4.6), "호랑이": (0.6, 3.6), "토끼": (1.9, 3.8)}),
              (ACCENT, {"자동차": (4.6, 1.0), "버스": (5.2, 1.5), "기차": (5.6, 0.8), "자전거": (4.1, 1.7)}),
              (GOOD, {"사과": (4.4, 4.4), "포도": (5.0, 4.0), "바나나": (4.7, 3.5)})]
    for c, words in groups:
        for w, (x, y) in words.items():
            ax.plot(x, y, "o", ms=9, color=c, zorder=4)
            ax.text(x + 0.12, y + 0.12, w, fontsize=10.5, color=c)
    ax.set_title("뜻이 비슷한 단어는 가까이 모인다(장난감 예)", fontsize=10.5)
    ax = axes[1]
    grid(ax, (-0.5, 5.5), (-0.5, 4.5), ticks=False)
    pts = {"남자": (1, 1), "여자": (1, 3), "왕": (4, 1.2), "여왕": (4.1, 3.3)}
    for w, (x, y) in pts.items():
        ax.plot(x, y, "o", ms=9, color=INK, zorder=5)
        ax.text(x - 0.15, y + 0.2, w, fontsize=11, ha="right")
    vec(ax, pts["남자"], pts["여자"], ACCENT, lw=2.2)
    vec(ax, pts["왕"], (4, 3.2), ACCENT, lw=2.2)
    vec(ax, pts["남자"], pts["왕"], DATA, lw=2.2)
    ax.plot(4, 3.2, "x", ms=10, color=ACCENT, mew=2.5, zorder=6)
    ax.text(4.25, 2.85, "왕 − 남자 + 여자\n= (4, 3.2) ≈ 여왕", fontsize=10, color=ACCENT)
    ax.text(1.15, 2.0, "여자 − 남자\n= (0, 2)", fontsize=10, color=ACCENT)
    ax.text(2.2, 0.75, "'왕다움' 방향", fontsize=10, color=DATA)
    ax.set_title("뜻의 차이가 방향이 된다: 왕 − 남자 + 여자 ≈ 여왕", fontsize=10.5)
    fig.suptitle("임베딩: 단어를 뜻이 담긴 벡터로(1.4에서 실제로 학습한다)", fontsize=12.5)
    plt.tight_layout()
    save(fig, "fig10_word_map.png")


if __name__ == "__main__":
    fig01_treasure_map()
    fig02_same_vector()
    fig03_color_cube()
    fig04_addition()
    fig05_scaling()
    fig06_length()
    fig07_distance()
    fig08_unit()
    fig09_one_hot()
    fig10_word_map()
