"""1.3 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch03-neural-network-basics/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig02, fig05, fig07)을 그립니다.
계산 결과 그림은 노트북이 그립니다: fig03, fig04, fig06, fig08은 01 노트북, fig09는 03 노트북.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Ellipse

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"  # '문제가 되는 곳'을 가리키는 강조색(STYLE_GUIDE 6절)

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
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def fig01_fog_mountain():
    """안개 낀 산을 발밑의 기울기만 느끼며 내려가는 경사 하강법."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    theta = np.linspace(-1.0, 7.0, 400)
    loss = 0.18 * (theta - 4.6) ** 2 + 0.35 * np.sin(1.3 * theta) + 1.2  # 울퉁불퉁한 산비탈

    def L(t):
        return 0.18 * (t - 4.6) ** 2 + 0.35 * np.sin(1.3 * t) + 1.2

    def dL(t):
        return 0.36 * (t - 4.6) + 0.455 * np.cos(1.3 * t)

    ax.fill_between(theta, loss, 0, color=NEUTRAL_FILL, zorder=1)
    ax.plot(theta, loss, color=INK_2, lw=1.6, zorder=2)

    # 경사 하강법으로 걸어 내려간 발자국
    steps = [0.2]
    for _ in range(9):
        steps.append(steps[-1] - 0.9 * dL(steps[-1]))
    steps = np.array(steps)
    ax.plot(steps, L(steps), "o", color=DATA_COLOR, ms=6, zorder=5)
    for a, b in zip(steps[:-1], steps[1:]):
        arrow(ax, (a, L(a) + 0.12), (b, L(b) + 0.12), color=DATA_COLOR, lw=1.3,
              connectionstyle="arc3,rad=-0.3", ms=10, zorder=5)

    # 안개: 지금 서 있는 곳(세 번째 발자국)에서 멀어질수록 하얗게 가린다
    here = steps[2]
    xs = np.linspace(-1.0, 7.0, 600)
    fog = 1 - np.exp(-((xs - here) / 0.9) ** 2)
    ys = np.linspace(0, 5.2, 2)
    ax.imshow(np.tile(np.dstack([np.ones_like(fog)] * 3 + [0.82 * fog]), (len(ys), 1, 1)),
              extent=(-1.0, 7.0, 0, 5.2), aspect="auto", zorder=4, interpolation="bilinear")

    # 지금 서 있는 곳의 기울기(접선)
    slope = dL(here)
    tx = np.linspace(here - 0.75, here + 0.75, 2)
    ax.plot(tx, L(here) + slope * (tx - here), color=INK, lw=2.0, zorder=6)
    ax.plot([here], [L(here)], "o", color=INK, ms=9, zorder=7)
    ax.annotate("지금 서 있는 곳\n발밑의 기울기만 느낄 수 있다", (here, L(here)), xytext=(here + 0.55, L(here) + 1.3),
                fontsize=11, color=INK, zorder=8, arrowprops=dict(arrowstyle="-", color=INK, lw=0.9))
    ax.text(5.2, 0.55, "골짜기(손실이 가장 작은 곳)\n안개 때문에 보이지 않는다", fontsize=10.5, color=INK_2, zorder=8)
    ax.text(-0.85, 0.3, "보라색 발자국: 기울기의 반대쪽으로 한 걸음씩", fontsize=10.5, color=DATA_COLOR, zorder=8)

    ax.set_xlim(-1.0, 7.0)
    ax.set_ylim(0, 5.2)
    ax.set_xlabel(r"가중치 $\theta$")
    ax.set_ylabel(r"손실 $L(\theta)$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("경사 하강법: 안개 낀 산을 발밑의 기울기만 보고 내려가기", loc="left")
    save(fig, "fig01_fog_mountain.png")


def fig02_neuron():
    """생물의 뉴런과 인공 뉴런을 나란히."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.2)
        ax.set_aspect("equal")
        ax.axis("off")

    # 왼쪽: 생물의 뉴런 (가지돌기 → 세포체 → 축삭 → 축삭 끝)
    body = (3.4, 3.0)
    for angle, length in [(150, 2.0), (180, 2.3), (210, 2.0), (125, 1.6), (235, 1.6)]:
        rad = np.deg2rad(angle)
        end = (body[0] + length * np.cos(rad), body[1] + length * np.sin(rad))
        ax1.plot([body[0], end[0]], [body[1], end[1]], color=INK_2, lw=2.2, solid_capstyle="round")
        for da in (-25, 25):  # 잔가지
            r2 = np.deg2rad(angle + da)
            ax1.plot([end[0], end[0] + 0.5 * np.cos(r2)], [end[1], end[1] + 0.5 * np.sin(r2)], color=INK_2, lw=1.4)
    ax1.add_patch(Ellipse(body, 1.5, 1.2, fc=DATA_LIGHT, ec=INK_2, lw=1.6, zorder=3))
    ax1.plot([body[0] + 0.75, 8.2], [body[1], body[1]], color=INK_2, lw=3.0, zorder=2)
    for dy in (-0.5, 0, 0.5):
        ax1.plot([8.2, 8.9], [body[1], body[1] + dy], color=INK_2, lw=1.6)
        ax1.add_patch(Circle((8.95, body[1] + dy), 0.09, color=INK_2))
    ax1.text(0.2, 5.0, "가지돌기: 다른 뉴런의 신호를 받는다", ha="left", fontsize=10.5, color=INK)
    ax1.text(body[0] + 0.5, 2.15, "세포체: 신호를 모은다", ha="left", va="top", fontsize=10.5, color=INK)
    ax1.text(3.7, 3.55, "축삭: 충분히 모이면 신호를 보낸다", ha="left", va="bottom", fontsize=10.5, color=INK)
    ax1.set_title("생물의 뉴런", loc="left")

    # 오른쪽: 인공 뉴런 (입력 × 가중치 → 합 + 편향 → 활성화 함수 → 출력)
    ys = [4.8, 3.0, 1.2]
    s = (5.4, 3.0)
    for k, y in enumerate(ys, start=1):
        ax2.add_patch(Circle((1.0, y), 0.42, fc="white", ec=INK_2, lw=1.4))
        ax2.text(1.0, y, f"$x_{k}$", ha="center", va="center", fontsize=13, color=INK)
        arrow(ax2, (1.45, y), (s[0] - 0.6, s[1] + (y - 3.0) * 0.18), color=INK_2)
        ax2.text(2.9, y + (s[1] - y) * 0.38 + 0.22, f"$w_{k}$", fontsize=12, color=DATA_COLOR)
    ax2.add_patch(Circle(s, 0.6, fc=DATA_LIGHT, ec=INK_2, lw=1.6))
    ax2.text(*s, r"$\Sigma$", ha="center", va="center", fontsize=17, color=INK)
    arrow(ax2, (s[0], 0.6), (s[0], s[1] - 0.62), color=INK_2)
    ax2.text(s[0] + 0.15, 0.45, "편향 $b$", fontsize=11, color=INK)
    f = (7.6, 3.0)
    arrow(ax2, (s[0] + 0.62, 3.0), (f[0] - 0.5, 3.0), color=INK_2)
    ax2.add_patch(FancyBboxPatch((f[0] - 0.5, 2.5), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.15",
                                 fc=DATA_COLOR, ec=DATA_COLOR))
    ax2.text(*f, r"$\sigma$", ha="center", va="center", fontsize=16, color="white")
    arrow(ax2, (f[0] + 0.52, 3.0), (9.6, 3.0), color=INK_2)
    ax2.text(9.75, 3.0, "$y$", ha="left", va="center", fontsize=14, color=INK)
    ax2.text(s[0], 4.35, "가중합 + 편향\n$z = \\mathbf{w} \\cdot \\mathbf{x} + b$", ha="center", fontsize=10.5, color=INK)
    ax2.text(f[0], 1.75, "활성화 함수", ha="center", fontsize=10.5, color=INK)
    ax2.text(1.0, 5.6, "입력", ha="center", fontsize=10.5, color=INK)
    ax2.set_title("인공 뉴런", loc="left")
    save(fig, "fig02_neuron.png")


def fig05_softmax():
    """로짓 → 지수 → 나누기: 소프트맥스가 점수를 확률로 바꾸는 과정."""
    z = np.array([2.0, 1.0, -1.0])
    e = np.exp(z)
    p = e / e.sum()
    labels = ["긍정", "중립", "부정"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [
        ("① 로짓 $z$: 아무 실수", z, [f"{v:g}" for v in z], (-1.6, 2.8)),
        ("② $e^{z}$: 모두 양수로", e, [f"{v:.2f}" for v in e], (0, 8.6)),
        ("③ 합으로 나누기: 합이 1인 확률", p, [f"{v:.3f}" for v in p], (0, 1.0)),
    ]
    for ax, (title, values, texts, ylim) in zip(axes, panels):
        colors = [DATA_COLOR if v >= 0 else DATA_LIGHT for v in values]
        ax.bar(range(3), values, color=colors, width=0.6)
        ax.axhline(0, color=INK_2, lw=0.8)
        for i, (v, t) in enumerate(zip(values, texts)):
            ax.text(i, v + (0.03 * (ylim[1] - ylim[0]) if v >= 0 else -0.1 * (ylim[1] - ylim[0])), t,
                    ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(3), labels)
        ax.set_ylim(*ylim)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, loc="left")
    axes[1].text(2.5, 6.6, f"합 = {e.sum():.2f}", ha="right", fontsize=11, color=INK_2)
    fig.tight_layout(w_pad=4.0)  # 화살표 자리를 정하기 전에 배치를 먼저 확정한다
    for a, b in [(axes[0], axes[1]), (axes[1], axes[2])]:
        fig.add_artist(FancyArrowPatch((a.get_position().x1 + 0.005, 0.5), (b.get_position().x0 - 0.005, 0.5),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14,
                                       color=INK_2, lw=1.4))
    save(fig, "fig05_softmax.png")


def fig07_computational_graph():
    """L = (wx + b - t)^2의 계산 그래프. 순전파 값(검정)과 역전파 기울기(보라)."""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0.1, 5.4)
    ax.axis("off")

    def leaf(x, y, name, value):
        ax.add_patch(FancyBboxPatch((x - 0.55, y - 0.32), 1.1, 0.64, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=NEUTRAL_FILL, ec=INK_2, lw=1.2))
        ax.text(x, y, f"{name} = {value}", ha="center", va="center", fontsize=11, color=INK)

    def op(x, y, symbol):
        ax.add_patch(Circle((x, y), 0.36, fc="white", ec=INK, lw=1.5))
        ax.text(x, y, symbol, ha="center", va="center", fontsize=14, color=INK)

    leaf(0.8, 4.4, "$w$", "0.5")
    leaf(0.8, 2.8, "$x$", "2")
    leaf(3.4, 2.1, "$b$", "0.3")
    leaf(6.0, 2.1, "$t$", "1")
    nodes = {"mul": (2.8, 3.6), "add": (5.2, 3.6), "sub": (7.6, 3.6), "sq": (9.8, 3.6)}
    op(*nodes["mul"], r"$\times$")
    op(*nodes["add"], "$+$")
    op(*nodes["sub"], "$-$")
    op(*nodes["sq"], "$(\\cdot)^2$")
    ax.text(11.2, 3.6, "$L$", ha="center", va="center", fontsize=15, color=INK)

    def edge(a, b):
        arrow(ax, a, b, color=INK_2, lw=1.4, ms=12, shrinkA=6, shrinkB=6)

    edge((1.35, 4.3), (2.45, 3.72))
    edge((1.35, 2.9), (2.45, 3.48))
    edge((3.16, 3.6), (4.84, 3.6))
    edge((3.75, 2.42), (4.95, 3.3))
    edge((5.56, 3.6), (7.24, 3.6))
    edge((6.35, 2.42), (7.35, 3.3))
    edge((8.0, 3.6), (9.4, 3.6))
    edge((10.2, 3.6), (10.95, 3.6))

    # 순전파 값(검정, 선 위)
    for x, text in [(4.0, "$wx = 1.0$"), (6.4, r"$\hat{y} = 1.3$"), (8.7, "$d = 0.3$"), (10.6, "0.09")]:
        ax.text(x, 3.95, text, ha="center", fontsize=11, color=INK)
    # 역전파 기울기(보라, 선 아래)
    grads = [(10.6, "1"), (8.7, r"$2d = 0.6$"), (6.4, "0.6"), (4.0, "0.6")]
    for x, text in grads:
        ax.text(x, 3.05, text, ha="center", fontsize=11, color=DATA_COLOR)
    ax.text(1.55, 4.75, r"$\partial L / \partial w = 0.6 \times x = 1.2$", fontsize=11, color=DATA_COLOR)
    ax.text(3.4, 1.45, r"$\partial L / \partial b = 0.6$", ha="center", fontsize=11, color=DATA_COLOR)
    ax.text(6.0, 1.45, r"$\partial L / \partial t = -0.6$", ha="center", fontsize=11, color=DATA_COLOR)

    arrow(ax, (10.8, 0.95), (2.6, 0.95), color=DATA_COLOR, lw=1.6, ms=14)
    ax.text(6.7, 0.45, "역전파: 출력에서 입력 쪽으로, 받은 기울기에 내 몫의 기울기를 곱해 넘긴다",
            ha="center", fontsize=10.5, color=DATA_COLOR)
    arrow(ax, (2.6, 5.05), (10.8, 5.05), color=INK, lw=1.2, ms=12)
    ax.text(6.7, 5.18, "순전파: 입력에서 출력 쪽으로 값을 계산한다", ha="center", fontsize=10.5, color=INK)
    save(fig, "fig07_computational_graph.png")


if __name__ == "__main__":
    fig01_fog_mountain()
    fig02_neuron()
    fig05_softmax()
    fig07_computational_graph()
