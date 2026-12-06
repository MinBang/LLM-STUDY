"""0.5 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch05-derivatives/images/make_figures.py

그림 1~8은 이 스크립트가, 그림 9~12(학습률, 2차원 경사 하강법, 기울기 소실, 섭씨·화씨 맞추기)는 노트북 01이 그립니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
HILL = LinearSegmentedColormap.from_list("hill", ["#f6f3fe", "#cbbdf6", "#8f78ea", "#4b2fb8"])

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


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def m(s):
    """글자 속 '-'를 수학 기호 '−'로."""
    return s.replace("-", "−")


# ---------------------------------------------------------------------------
def hill(x, y):
    """골짜기 두 개(깊은 것, 얕은 것)가 있는 언덕."""
    return (0.06 * (x ** 2 + y ** 2)
            - 2.0 * np.exp(-((x - 1.4) ** 2 + (y - 1.0) ** 2) / 1.5)
            - 1.1 * np.exp(-((x + 1.9) ** 2 + (y + 1.4) ** 2) / 0.7))


def hill_grad(x, y, h=1e-5):
    return np.array([(hill(x + h, y) - hill(x - h, y)) / (2 * h), (hill(x, y + h) - hill(x, y - h)) / (2 * h)])


def descend(start, lr=0.25, steps=300):
    p = np.array(start, dtype=float)
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * hill_grad(*p)
        path.append(p.copy())
    return np.array(path)


def fig01_hill():
    """안개 낀 산: 발밑의 기울기만 보고 내려가면 골짜기에 닿는다. 어느 골짜기인지는 출발점에 달렸다."""
    xs = np.linspace(-4, 4, 160)
    X, Y = np.meshgrid(xs, xs)
    Z = hill(X, Y)
    pa, pb = descend((3.4, -3.0)), descend((-3.6, -2.4))
    print("A 끝:", pa[-1].round(2), round(float(hill(*pa[-1])), 2), "· B 끝:", pb[-1].round(2), round(float(hill(*pb[-1])), 2))
    fig = plt.figure(figsize=(13.5, 5.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax.plot_surface(X, Y, Z, cmap=HILL, rstride=3, cstride=3, linewidth=0.15, edgecolor="white", alpha=0.95, zorder=1)
    for path, c in [(pa, ACCENT), (pb, GOOD)]:
        z = hill(path[:, 0], path[:, 1]) + 0.06
        ax.plot(path[:, 0], path[:, 1], z, color=c, lw=2.4, zorder=5)
        ax.scatter(*path[0], z[0], color=c, s=40, zorder=6)
        ax.scatter(*path[-1], z[-1], color=c, s=60, marker="*", zorder=6)
    ax.view_init(elev=34, azim=-62)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("가중치 1", labelpad=-8)
    ax.set_ylabel("가중치 2", labelpad=-8)
    ax.set_zlabel("손실(높이)", labelpad=-8)
    ax.set_title("손실은 언덕의 높이: 가중치 두 개가 땅 위의 자리", fontsize=11.5, pad=0)
    ax = fig.add_subplot(1, 2, 2)
    ax.contourf(X, Y, Z, levels=18, cmap=HILL, alpha=0.85)
    ax.contour(X, Y, Z, levels=18, colors="white", linewidths=0.6, negative_linestyles="solid")
    for path, c, lab in [(pa, ACCENT, "출발 A"), (pb, GOOD, "출발 B")]:
        ax.plot(path[:, 0], path[:, 1], color=c, lw=2.2)
        for k in [3, 8, 16]:
            ax.annotate("", xy=path[k + 1], xytext=path[k], arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6, mutation_scale=14))
        ax.plot(*path[0], "o", color=c, ms=8, mec="white")
        ax.plot(*path[-1], "*", color=c, ms=16, mec="white")
        ax.text(path[0][0], path[0][1] - 0.42, lab, ha="center", va="top", fontsize=10.5, color=INK, weight="bold")
    ax.text(pa[-1][0] + 0.25, pa[-1][1] + 0.45, "가장 깊은 골짜기", fontsize=10.5, color=INK, weight="bold")
    ax.text(pb[-1][0] - 0.2, pb[-1][1] + 0.55, "얕은 골짜기(극솟값):\nB는 여기서 멈춘다", fontsize=10, color=INK, ha="center")
    ax.set_aspect("equal")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("가중치 1")
    ax.set_ylabel("가중치 2")
    ax.set_title("위에서 본 등고선: 발밑의 가장 가파른 내리막으로 한 걸음씩", fontsize=11.5)
    plt.tight_layout()
    save(fig, "fig01_hill.png")


# ---------------------------------------------------------------------------
def stair(ax, x0, y0, run, rise, label=None, side="right"):
    ax.plot([x0, x0 + run], [y0, y0], color=ACCENT, lw=2)
    ax.plot([x0 + run, x0 + run], [y0, y0 + rise], color=GOOD, lw=2)
    if label:
        ax.text(x0 + run + (0.08 if side == "right" else -0.08), y0 + rise / 2, label, fontsize=10, va="center",
                ha="left" if side == "right" else "right")


def fig02_slope():
    """일차함수는 어디서나 기울기가 같고, 곡선은 자리마다 다르다."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    x = np.linspace(-1, 3, 50)
    ax.plot(x, 2 * x + 1, color=DATA, lw=2.4)
    for x0 in [-0.5, 1.2]:
        stair(ax, x0, 2 * x0 + 1, 1, 2, "오른쪽으로 1 → 위로 2")
    ax.text(-0.9, 6.3, "y = 2x + 1", fontsize=11.5, color=DATA)
    ax.set_title("일차함수: 어디서 재도 '오른쪽으로 1, 위로 2' → 기울기 2", fontsize=11.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_ylim(-1.5, 7.5)
    clean(ax)
    ax = axes[1]
    x = np.linspace(0, 3, 100)
    ax.plot(x, x ** 2, color=DATA, lw=2.4)
    for x0 in [0.25, 1.25, 2.25]:
        rise = (x0 + 0.5) ** 2 - x0 ** 2
        stair(ax, x0, x0 ** 2, 0.5, rise, f"기울기 ≈ {rise / 0.5:g}")
    ax.text(0.1, 7.8, r"$y = x^2$", fontsize=12, color=DATA)
    ax.set_title("곡선: 자리마다 기울기가 다르다. 한 점의 기울기는?", fontsize=11.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0, 3.6)
    clean(ax)
    fig.text(0.5, -0.03, "기울기 = (위로 간 양) ÷ (오른쪽으로 간 양). 주황 = 오른쪽으로 간 양, 초록 = 위로 간 양", ha="center", fontsize=10, color=INK_2)
    plt.tight_layout()
    save(fig, "fig02_slope.png")


# ---------------------------------------------------------------------------
def fig03_secant():
    """할선에서 접선으로: 두 점을 가까이 할수록 기울기가 한 값에 다가간다."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.linspace(0, 3.3, 200)
    ax.plot(x, x ** 2, color=INK, lw=2.2, zorder=3)
    shades = ["#c9c9c9", "#a58ff0", "#6a4ce2"]
    xl = np.linspace(-0.2, 3.4, 10)
    for h, c in zip([2, 1, 0.5], shades):
        s = ((1 + h) ** 2 - 1) / h
        ax.plot(xl, 1 + s * (xl - 1), color=c, lw=1.5)
        ax.plot(1 + h, (1 + h) ** 2, "o", color=c, ms=7, zorder=4)
        ax.text(1 + h + 0.07, (1 + h) ** 2 - 0.1, "Q", fontsize=10, color=INK_2, va="top")
        ax.plot([], [], color=c, lw=1.5, label=f"h = {h:g}: Q = ({1 + h:g}, {(1 + h) ** 2:g}), 기울기 {s:g}")
    ax.plot(xl, 1 + 2 * (xl - 1), color=ACCENT, lw=2, ls="--", label="접선: 기울기 2")
    ax.plot(1, 1, "o", color=ACCENT, ms=9, zorder=5)
    ax.text(0.95, 1.5, "P (1, 1)", fontsize=10.5, ha="right", color=INK)
    ax.set_xlim(-0.2, 3.4)
    ax.set_ylim(-1.5, 10)
    ax.set_xlabel("x")
    ax.set_ylabel(r"$y = x^2$")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("P와 Q를 잇는 직선(할선): Q가 P에 다가갈수록 접선이 된다", fontsize=11.5)
    clean(ax)
    ax = axes[1]
    hs = np.array([2, 1, 0.5, 0.25, 0.1, 0.01, 0.001])
    slopes = ((1 + hs) ** 2 - 1) / hs
    ax.plot(hs, slopes, "o-", color=DATA, lw=2, ms=7)
    for h, s in zip(hs, slopes):
        ax.text(h, s + 0.12, f"{s:g}", ha="center", fontsize=9.5)
    ax.axhline(2, color=ACCENT, ls="--", lw=1.6)
    ax.text(0.0013, 1.82, "접선의 기울기 2", color=ACCENT, fontsize=10.5, va="top")
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks(hs, [f"{h:g}" for h in hs])
    ax.minorticks_off()
    ax.set_ylim(1.5, 4.5)
    ax.set_xlabel("두 점 사이의 거리 h (오른쪽으로 갈수록 0에 가깝다)")
    ax.set_ylabel("할선의 기울기")
    ax.set_title("h를 0에 가깝게 하면 기울기 2 + h는 2에 다가간다", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig03_secant.png")


# ---------------------------------------------------------------------------
def fig04_zoom():
    """확대하면 곡선은 곧은 직선처럼 보인다. 그 직선의 기울기가 미분."""
    f = lambda x: x ** 3 - 3 * x + 3  # noqa: E731
    x0 = 0.5
    slope = 3 * x0 ** 2 - 3
    widths = [2.0, 0.5, 0.05]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for i, (ax, w) in enumerate(zip(axes, widths)):
        x = np.linspace(x0 - w, x0 + w, 300)
        ax.plot(x, f(x), color=DATA, lw=2.6, zorder=3)
        ax.plot(x, f(x0) + slope * (x - x0), color=ACCENT, lw=1.4, ls="--", zorder=2)
        ax.plot(x0, f(x0), "o", color=ACCENT, ms=7, zorder=4)
        if i < 2:
            nw = widths[i + 1]
            ys = f(np.linspace(x0 - nw, x0 + nw, 50))
            pad = (ys.max() - ys.min()) * 0.25 + nw * 0.3
            ax.add_patch(Rectangle((x0 - nw, ys.min() - pad), 2 * nw, ys.max() - ys.min() + 2 * pad, fill=False, ec=INK_2, lw=1, ls=":"))
            ax.text(x0 + nw, ys.max() + pad, "  다음 그림", fontsize=9, color=INK_2, va="bottom")
        ax.set_title(f"{i + 1}. 가로 폭 {2 * w:g}", fontsize=11.5)
        ax.set_xlabel("x")
        clean(ax)
    axes[0].set_ylabel("y")
    axes[2].text(0.04, 0.12, f"보라 곡선과 주황 접선이\n거의 겹친다(기울기 {m(f'{slope:g}')})", transform=axes[2].transAxes, fontsize=10)
    fig.suptitle(f"$y = x^3 - 3x + 3$을 x = {x0}에서 확대: 확대할수록 곧은 직선이 되고, 그 직선의 기울기(${slope:g}$)가 미분", fontsize=12.5, y=1.02)
    plt.tight_layout()
    save(fig, "fig04_zoom.png")


# ---------------------------------------------------------------------------
def tangent_marks(ax, f, df, xs, half=0.45, fmt="{:g}"):
    for x0 in xs:
        s = df(x0)
        dx = half / np.sqrt(1 + s ** 2)
        ax.plot([x0 - dx, x0 + dx], [f(x0) - s * dx, f(x0) + s * dx], color=ACCENT, lw=2.4, zorder=4)
        ax.plot(x0, f(x0), "o", color=ACCENT, ms=5, zorder=5)


def fig05_derivative():
    """위: 함수와 접선. 아래: 접선의 기울기만 모아 그린 도함수."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2), sharex="col", gridspec_kw={"height_ratios": [1.15, 1]})
    # x²
    x = np.linspace(-2.3, 2.3, 200)
    xs = [-2, -1, 0, 1, 2]
    ax = axes[0, 0]
    ax.plot(x, x ** 2, color=DATA, lw=2.4)
    tangent_marks(ax, lambda t: t ** 2, lambda t: 2 * t, xs, half=0.55)
    for x0 in xs:
        if x0 == 0:
            ax.text(0, 0.5, "기울기 0", ha="center", fontsize=9.5)
        else:
            ax.text(x0 + (0.22 if x0 < 0 else -0.22), x0 ** 2 + 0.15, m(f"기울기 {2 * x0:g}"), ha="left" if x0 < 0 else "right", fontsize=9.5)
    ax.set_ylim(-0.6, 6.0)
    ax.set_title(r"함수 $y = x^2$과 다섯 자리의 접선", fontsize=11.5)
    ax.set_ylabel("y")
    clean(ax)
    ax = axes[1, 0]
    ax.plot(x, 2 * x, color=GOOD, lw=2.4)
    ax.plot(xs, [2 * t for t in xs], "o", color=ACCENT, ms=7)
    for x0 in xs:
        ax.text(x0 + 0.1, 2 * x0 - 0.35, m(f"{2 * x0:g}"), fontsize=10, va="top")
    ax.axhline(0, color=FADED, lw=0.8)
    ax.set_title(r"도함수 $y' = 2x$: 위의 기울기들을 높이로 옮긴 것", fontsize=11.5)
    ax.set_xlabel("x")
    ax.set_ylabel("기울기")
    clean(ax)
    # eˣ
    x = np.linspace(-2.2, 1.7, 200)
    xs = [-1.5, -0.5, 0.5, 1.5]
    ax = axes[0, 1]
    ax.plot(x, np.exp(x), color=DATA, lw=2.4)
    tangent_marks(ax, np.exp, np.exp, xs, half=0.5)
    for x0 in xs:
        ax.text(x0 - 0.12, np.exp(x0) + 0.35, f"기울기 {np.exp(x0):.2f}", ha="right", fontsize=9.5)
    ax.set_ylim(-0.3, 5.6)
    ax.set_title(r"함수 $y = e^x$와 네 자리의 접선", fontsize=11.5)
    clean(ax)
    ax = axes[1, 1]
    ax.plot(x, np.exp(x), color=GOOD, lw=2.4)
    ax.plot(xs, np.exp(xs), "o", color=ACCENT, ms=7)
    for x0 in xs:
        ax.text(x0 - 0.1, np.exp(x0) + 0.25, f"{np.exp(x0):.2f}", fontsize=10, ha="right")
    ax.set_title(r"도함수 $y' = e^x$: 자기 자신과 똑같다(0.4)", fontsize=11.5)
    ax.set_xlabel("x")
    clean(ax)
    fig.suptitle("미분 = 자리마다 접선의 기울기를 재어 새 함수로 모으기", fontsize=12.5, y=1.01)
    plt.tight_layout()
    save(fig, "fig05_derivative.png")


# ---------------------------------------------------------------------------
def fig06_fence():
    """울타리 20m로 만드는 가장 넓은 직사각형: 꼭대기에서 기울기는 0."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    ax.set_xlim(-0.5, 21)
    ax.set_ylim(-1.8, 9.5)
    ax.set_aspect("equal")
    ax.axis("off")
    x_off = 0
    for w, c, fc in [(2, FADED, NEUTRAL_FILL), (5, ACCENT, ACCENT_SOFT), (8, FADED, NEUTRAL_FILL)]:
        h = 10 - w
        ax.add_patch(Rectangle((x_off, 0), w, h, fc=fc, ec=c, lw=2))
        ax.text(x_off + w / 2, h / 2, f"넓이\n{w * h}", ha="center", va="center", fontsize=11, weight="bold" if w == 5 else "normal")
        ax.text(x_off + w / 2, -0.4, f"가로 {w}", ha="center", va="top", fontsize=10, color=INK_2)
        ax.text(x_off + w + 0.15, h / 2, f"세로\n{h}", ha="left", va="center", fontsize=9, color=INK_2)
        x_off += w + 2.4
    ax.set_title("둘레 20m 울타리: 가로를 바꾸면 넓이가 바뀐다", fontsize=11.5)
    ax = axes[1]
    x = np.linspace(0, 10, 200)
    ax.plot(x, x * (10 - x), color=DATA, lw=2.4)
    for x0, lab, dy in [(2, "오르막: 기울기 +6", -3.2), (5, "꼭대기: 기울기 0", 2.0), (8, "내리막: 기울기 −6", -3.2)]:
        s = 10 - 2 * x0
        xl = np.array([x0 - 1.3, x0 + 1.3])
        ax.plot(xl, x0 * (10 - x0) + s * (xl - x0), color=ACCENT, lw=2)
        ax.plot(x0, x0 * (10 - x0), "o", color=ACCENT, ms=7)
        ax.text(x0 + (0.3 if x0 == 2 else -0.3 if x0 == 8 else 0), x0 * (10 - x0) + dy, lab, ha="left" if x0 == 2 else "right" if x0 == 8 else "center", fontsize=10.5)
    ax.set_ylim(0, 29)
    ax.set_xlabel("가로 x (m)")
    ax.set_ylabel("넓이 x(10 − x)")
    ax.set_title("넓이 곡선: 가장 높은 곳(x = 5, 넓이 25)에서 접선이 평평하다", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig06_fence.png")


# ---------------------------------------------------------------------------
def fig07_gradient():
    """편미분은 한 방향으로만 자른 단면의 기울기. 기울기 벡터는 가장 가파른 오르막을 가리킨다."""
    f = lambda x, y: x ** 2 + 3 * y ** 2  # noqa: E731
    px, py = 2.0, 1.0
    fig = plt.figure(figsize=(13.5, 5.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    g = np.linspace(-3, 3, 60)
    X, Y = np.meshgrid(g, g)
    ax.plot_surface(X, Y, f(X, Y), cmap=HILL, alpha=0.55, linewidth=0, rstride=2, cstride=2, zorder=1)
    t = np.linspace(-3, 3, 100)
    ax.plot(t, np.full_like(t, py), f(t, py), color=ACCENT, lw=2.2, zorder=5)
    ax.plot(np.full_like(t, px), t, f(px, t), color=GOOD, lw=2.2, zorder=5)
    d = np.linspace(-0.9, 0.9, 10)
    ax.plot(px + d, np.full_like(d, py), f(px, py) + 4 * d, color=ACCENT, lw=1.6, ls="--", zorder=6)
    ax.plot(np.full_like(d, px), py + d, f(px, py) + 6 * d, color=GOOD, lw=1.6, ls="--", zorder=6)
    ax.scatter([px], [py], [f(px, py)], color=INK, s=40, zorder=7)
    ax.plot([], [], color=ACCENT, lw=2.2, label=r"x 방향 단면(y = 1 고정): 접선 기울기 $\partial f/\partial x = 4$")
    ax.plot([], [], color=GOOD, lw=2.2, label=r"y 방향 단면(x = 2 고정): 접선 기울기 $\partial f/\partial y = 6$")
    ax.legend(frameon=False, loc="upper left", fontsize=9.5, bbox_to_anchor=(0.0, 0.98))
    ax.view_init(elev=24, azim=-55)
    ax.set_xlabel("x", labelpad=-4)
    ax.set_ylabel("y", labelpad=-4)
    ax.set_zlabel("f", labelpad=-4)
    ax.tick_params(labelsize=8, pad=-2)
    ax.set_title(r"$f(x, y) = x^2 + 3y^2$: 점 (2, 1)에서 두 방향으로 잘라 본 기울기", fontsize=11.5, pad=0)
    ax = fig.add_subplot(1, 2, 2)
    g = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(g, g)
    ax.contourf(X, Y, f(X, Y), levels=14, cmap=HILL, alpha=0.6)
    cs = ax.contour(X, Y, f(X, Y), levels=[1, 3, 7, 12, 19], colors=INK_2, linewidths=0.8)
    ax.clabel(cs, fontsize=8, fmt="%g")
    q = np.linspace(-2.5, 2.5, 9)
    QX, QY = np.meshgrid(q, q)
    U, V = 2 * QX, 6 * QY
    n = np.hypot(U, V) + 1e-9
    ax.quiver(QX, QY, U / n, V / n, color="white", scale=26, width=0.004, alpha=0.9)
    ax.add_patch(FancyArrowPatch((px, py), (px + 0.2 * 4, py + 0.2 * 6), arrowstyle="-|>", mutation_scale=16, color=ACCENT, lw=2.4, zorder=5))
    ax.add_patch(FancyArrowPatch((px, py), (px - 0.2 * 4, py - 0.2 * 6), arrowstyle="-|>", mutation_scale=16, color=GOOD, lw=2.4, zorder=5))
    ax.plot(px, py, "o", color=INK, ms=6, zorder=6)
    box = dict(fc="white", ec="none", alpha=0.85, pad=2)
    ax.text(2.85, 2.5, "기울기 벡터 (4, 6)\n가장 가파른 오르막", fontsize=10, color=INK, ha="right", va="bottom", bbox=box)
    ax.text(1.05, -0.35, "반대 방향 (−4, −6)\n가장 가파른 내리막", fontsize=10, color=INK, ha="right", va="top", bbox=box)
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("위에서 본 등고선: 기울기 벡터는 등고선에 수직이다", fontsize=11.5)
    plt.tight_layout()
    save(fig, "fig07_gradient.png")


# ---------------------------------------------------------------------------
def fig08_chain():
    """연쇄 법칙: 이어 붙인 기계에서 변화율은 곱해진다."""
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    nodes = [(1.0, "x", "2", "2.001", "+0.001"), (6.5, "u", "6", "6.003", "+0.003"), (12.0, "y", "36", "36.036", "+0.036")]
    for x, name, v0, v1, dv in nodes:
        ax.add_patch(plt.Circle((x, 2.6), 0.55, fc=DATA_SOFT, ec=DATA, lw=1.8))
        ax.text(x, 2.6, name, ha="center", va="center", fontsize=16, weight="bold", color=INK)
        ax.text(x, 1.75, f"{v0} → {v1}", ha="center", va="top", fontsize=10.5)
        ax.text(x, 1.3, f"변화 {dv}", ha="center", va="top", fontsize=10.5, color=ACCENT, weight="bold")
    for (xa, xb, lab, rate) in [(1.0, 6.5, "u = 3x", "× 3배  (du/dx = 3)"), (6.5, 12.0, r"$y = u^2$", "× 12배  (dy/du = 2u = 12)")]:
        mid = (xa + xb) / 2
        ax.add_patch(FancyArrowPatch((xa + 0.6, 2.6), (mid - 1.15, 2.6), arrowstyle="-", color=INK_2, lw=1.4))
        ax.add_patch(FancyBboxPatch((mid - 1.1, 2.25), 2.2, 0.7, boxstyle="round,pad=0.05", fc=ACCENT_SOFT, ec=ACCENT, lw=1.6))
        ax.text(mid, 2.6, lab, ha="center", va="center", fontsize=12)
        ax.add_patch(FancyArrowPatch((mid + 1.15, 2.6), (xb - 0.6, 2.6), arrowstyle="-|>", mutation_scale=14, color=INK_2, lw=1.4))
        ax.text(mid, 3.25, rate, ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.text(6.5, 0.55, r"$\frac{dy}{dx} = \frac{dy}{du} \times \frac{du}{dx} = 12 \times 3 = 36$", ha="center", va="center", fontsize=15)
    ax.text(6.5, 4.15, "x를 0.001 움직이면 u는 3배인 0.003, y는 다시 12배인 0.036 움직인다: 변화율은 곱해진다", ha="center", fontsize=11.5)
    save(fig, "fig08_chain.png")


if __name__ == "__main__":
    fig01_hill()
    fig02_slope()
    fig03_secant()
    fig04_zoom()
    fig05_derivative()
    fig06_fence()
    fig07_gradient()
    fig08_chain()
