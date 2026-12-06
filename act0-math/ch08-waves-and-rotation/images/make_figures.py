"""0.8 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch08-waves-and-rotation/images/make_figures.py

그림 1~8은 이 스크립트가, 그림 9~10(화음과 'seven'의 스펙트럼, 위치 인코딩의 닮음)은 노트북 01이 그립니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch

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


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def arrow(ax, p0, p1, color, lw=2.2, ms=14, z=4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, zorder=z))


# ---------------------------------------------------------------------------
def fig01_circle_wave():
    """원 위를 도는 점의 높이를 시간에 따라 펼치면 사인파가 된다."""
    fig = plt.figure(figsize=(13.5, 4.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.6], wspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=FADED, lw=1.5))
    ax.plot([-1.3, 1.3], [0, 0], color=FADED, lw=0.8)
    ax.plot([0, 0], [-1.3, 1.3], color=FADED, lw=0.8)
    angles = np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315])
    for k, a in enumerate(angles):
        x, y = np.cos(a), np.sin(a)
        ax.plot(x, y, "o", color=DATA if k != 1 else ACCENT, ms=7, zorder=4)
        ax.text(1.17 * x, 1.17 * y, str(k), ha="center", va="center", fontsize=9.5, color=INK_2)
    a = np.deg2rad(45)
    arrow(ax, (0, 0), (np.cos(a), np.sin(a)), ACCENT)
    ax.plot([np.cos(a), np.cos(a)], [0, np.sin(a)], color=ACCENT, ls=":", lw=1.4)
    ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=0, theta2=45, color=INK_2, lw=1))
    ax.text(0.33, 0.12, "θ", fontsize=11)
    ax.text(np.cos(a) + 0.05, np.sin(a) / 2, "높이 = sin θ", fontsize=9.5, color=ACCENT)
    ax.set_title("반지름 1인 원 위를 일정하게 도는 점", fontsize=11.5)
    ax = fig.add_subplot(gs[1])
    t = np.linspace(0, 2 * np.pi * 1.25, 500)
    ax.plot(t, np.sin(t), color=DATA, lw=2.4)
    for k, a in enumerate(angles):
        ax.plot(a, np.sin(a), "o", color=DATA if k != 1 else ACCENT, ms=7, zorder=4)
        ax.text(a, np.sin(a) + (0.16 if np.sin(a) >= 0 else -0.2), str(k), ha="center", fontsize=9.5, color=INK_2)
    ax.axhline(0, color=FADED, lw=0.8)
    ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", "90°\n(π/2)", "180°\n(π)", "270°\n(3π/2)", "360°\n(2π)"])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("돈 각도 = 지난 시간")
    ax.set_ylabel("점의 높이")
    ax.annotate("", xy=(2 * np.pi, -1.25), xytext=(0, -1.25), arrowprops=dict(arrowstyle="<->", color=INK_2))
    ax.text(np.pi, -1.2, "한 바퀴 = 주기", ha="center", va="bottom", fontsize=10, color=INK_2)
    ax.set_ylim(-1.45, 1.4)
    ax.set_title("점의 높이를 시간에 따라 펼쳐 그리면: 사인파(같은 번호끼리 같은 순간)", fontsize=11.5)
    clean(ax)
    save(fig, "fig01_circle_wave.png")


# ---------------------------------------------------------------------------
def fig02_unit_circle():
    """삼각비를 원 위의 점으로: cos θ = 가로, sin θ = 세로. 각도는 라디안(호의 길이)으로도 잰다."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1]})
    ax = axes[0]
    ax.set_xlim(-1.4, 1.5)
    ax.set_ylim(-1.35, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=FADED, lw=1.5))
    ax.plot([-1.35, 1.35], [0, 0], color=FADED, lw=0.8)
    ax.plot([0, 0], [-1.3, 1.3], color=FADED, lw=0.8)
    for deg, c in [(30, DATA), (150, ACCENT), (240, GOOD)]:
        a = np.deg2rad(deg)
        x, y = np.cos(a), np.sin(a)
        arrow(ax, (0, 0), (x, y), c)
        ax.plot([x, x], [0, y], color=c, ls=":", lw=1.3)
        ax.plot([0, x], [y, y], color=c, ls=":", lw=1.3)
        ax.text(1.12 * x + (0.05 if x > 0 else -0.05), 1.12 * y, f"{deg}°\n({x:.2f}, {y:.2f})".replace("-", "−"), ha="left" if x > 0 else "right",
                va="center", fontsize=9.5, color=c)
    ax.text(0.45, -0.14, "cos 30°", fontsize=9.5, color=DATA)
    ax.text(0.9, 0.22, "sin 30°", fontsize=9.5, color=DATA, rotation=90)
    ax.text(0, 1.38, "점 = (cos θ, sin θ): 가로가 cos, 세로가 sin", ha="center", fontsize=11)
    ax.text(0, -1.33, "왼쪽이면 cos가 음수, 아래쪽이면 sin이 음수", ha="center", fontsize=10, color=INK_2)
    ax = axes[1]
    ax.set_xlim(-1.4, 1.5)
    ax.set_ylim(-1.35, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=FADED, lw=1.5))
    ax.add_patch(Arc((0, 0), 2, 2, theta1=0, theta2=np.rad2deg(1), color=ACCENT, lw=4))
    a = 1.0
    arrow(ax, (0, 0), (1, 0), INK_2, lw=1.6)
    arrow(ax, (0, 0), (np.cos(a), np.sin(a)), INK_2, lw=1.6)
    ax.text(1.05, 0.45, "호의 길이 1\n= 반지름과 같은 길이", fontsize=10, color=ACCENT)
    ax.text(0.22, 0.1, "1라디안\n≈ 57.3°", fontsize=10)
    ax.text(0.5, -0.12, "반지름 1", fontsize=9.5, color=INK_2, ha="center", va="top")
    ax.text(0, 1.38, "라디안: 각도를 '원 위를 걸은 길이'로 잰다", ha="center", fontsize=11)
    ax.text(0, -1.33, "한 바퀴 = 둘레 2π ≈ 6.28라디안 = 360°,  반 바퀴 = π라디안 = 180°", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig02_unit_circle.png")


# ---------------------------------------------------------------------------
def fig03_wave_params():
    """사인파의 세 가지 손잡이: 진폭, 주파수, 위상."""
    t = np.linspace(0, 1, 800)
    base = np.sin(2 * np.pi * 2 * t)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    cases = [("진폭 A: 얼마나 크게 (소리의 세기)", [(1, 2, 0, FADED, "A = 1"), (0.5, 2, 0, DATA, "A = 0.5")]),
             ("주파수 f: 1초에 몇 번 (소리의 높이)", [(1, 2, 0, FADED, "f = 2Hz"), (1, 5, 0, ACCENT, "f = 5Hz")]),
             ("위상 φ: 언제 시작하나 (출발 각도)", [(1, 2, 0, FADED, "φ = 0"), (1, 2, np.pi / 2, GOOD, "φ = 90° (= cos)")])]
    for ax, (title, ws) in zip(axes, cases):
        for A, f, ph, c, lab in ws:
            ax.plot(t, A * np.sin(2 * np.pi * f * t + ph), color=c, lw=2.2 if c != FADED else 1.6, label=lab)
        ax.axhline(0, color=FADED, lw=0.6)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("시간(초)")
        ax.legend(frameon=False, loc="lower right", fontsize=9.5)
        ax.set_ylim(-1.5, 1.5)
        clean(ax)
    axes[0].set_ylabel("y")
    fig.suptitle(r"사인파 $y = A \sin(2\pi f t + \varphi)$: 원 위의 점(그림 1)을 크게·빠르게·먼저 돌리기", fontsize=12.5, y=1.04)
    plt.tight_layout()
    save(fig, "fig03_wave_params.png")


# ---------------------------------------------------------------------------
def fig04_adding_waves():
    """사인파를 더하면 어떤 모양이든: 홀수 배음을 더해 네모파 만들기."""
    t = np.linspace(0, 2, 1200)
    square = np.sign(np.sin(2 * np.pi * t))
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6), sharey=True)
    for ax, n_terms in zip(axes, [1, 2, 5, 25]):
        y = np.zeros_like(t)
        for k in range(n_terms):
            h = 2 * k + 1
            y += 4 / np.pi * np.sin(2 * np.pi * h * t) / h
            if n_terms <= 2:
                ax.plot(t, 4 / np.pi * np.sin(2 * np.pi * h * t) / h, color=FADED, lw=1, ls="--")
        ax.plot(t, square, color=INK_2, lw=1, alpha=0.6)
        ax.plot(t, y, color=DATA, lw=2.2)
        terms = " + ".join([f"sin {2 * k + 1}x/{2 * k + 1}" if k else "sin x" for k in range(min(n_terms, 3))]) + (" + …" if n_terms > 3 else "")
        ax.set_title(f"사인파 {n_terms}개\n{terms}", fontsize=10.5)
        ax.set_ylim(-1.6, 1.6)
        ax.set_xticks([])
        clean(ax)
    fig.suptitle("사인파를 더해 네모파 만들기: 1, 3, 5, 7, …배 빠른 사인파를 1, 1/3, 1/5, …만큼 더할수록 회색 네모에 다가간다(푸리에, 1807)", fontsize=12, y=1.05)
    plt.tight_layout()
    save(fig, "fig04_adding_waves.png")


# ---------------------------------------------------------------------------
def fig05_inner_product():
    """푸리에 변환의 원리: 신호에 시험 사인파를 곱해 더한다. 박자가 맞으면 쌓이고, 안 맞으면 상쇄된다."""
    fs = 16000
    t = np.arange(0, 0.05, 1 / fs)
    signal = np.sin(2 * np.pi * 262 * t) + np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 392 * t)
    fig, axes = plt.subplots(3, 2, figsize=(13.5, 7.2), sharex=True)
    for col, (f, c, verdict) in enumerate([(330, GOOD, "신호 안에 있다"), (300, ACCENT, "신호 안에 없다")]):
        probe = np.sin(2 * np.pi * f * t)
        prod = signal * probe
        axes[0, col].plot(t * 1000, signal, color=DATA, lw=1.6)
        axes[0, col].set_title(f"① 신호: 화음 '도미솔'(262 + 330 + 392Hz)", fontsize=11)
        axes[1, col].plot(t * 1000, probe, color=c, lw=1.6)
        axes[1, col].set_title(f"② 시험 사인파 {f}Hz ({verdict})", fontsize=11)
        axes[2, col].fill_between(t * 1000, prod, 0, where=prod >= 0, color=c, alpha=0.5, lw=0, interpolate=True)
        axes[2, col].fill_between(t * 1000, prod, 0, where=prod < 0, color=FADED, alpha=0.7, lw=0, interpolate=True)
        axes[2, col].plot(t * 1000, prod, color=INK_2, lw=0.6)
        total = prod.sum() / len(t)
        axes[2, col].set_title(f"③ 칸마다 곱하기: 평균 {total:+.3f}".replace("-", "−") + (" → 위쪽(색)이 계속 쌓인다" if f == 330 else " → 위아래가 상쇄된다"),
                               fontsize=11)
        for r in range(3):
            axes[r, col].axhline(0, color=FADED, lw=0.6)
            clean(axes[r, col])
        axes[2, col].set_xlabel("시간(밀리초)")
    fig.suptitle("푸리에 변환 = 시험 사인파와의 내적(0.2): 들어 있는 주파수만 크게 공명한다", fontsize=12.5, y=1.01)
    plt.tight_layout()
    save(fig, "fig05_inner_product.png")


# ---------------------------------------------------------------------------
def fig06_complex():
    """복소수: i를 곱하면 90° 돌기. e^{iθ}는 원 위의 점. 곱하면 각도가 더해진다."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
    for ax in axes:
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.4, 2.4)
        ax.set_aspect("equal")
        ax.axhline(0, color=FADED, lw=0.8)
        ax.axvline(0, color=FADED, lw=0.8)
        ax.set_xticks([-2, -1, 1, 2])
        ax.set_yticks([-2, -1, 1, 2], ["−2i", "−i", "i", "2i"])
        ax.set_xlabel("실수 부분")
        ax.set_ylabel("허수 부분")
        clean(ax)
    ax = axes[0]
    pts = [(1, 0, "1"), (0, 1, "i"), (-1, 0, r"$i^2 = -1$"), (0, -1, r"$i^3 = -i$")]
    for k, (x, y, lab) in enumerate(pts):
        arrow(ax, (0, 0), (x, y), [DATA, ACCENT, GOOD, INK_2][k])
        ax.text(1.25 * x + (0.1 if x >= 0 else -0.1), 1.25 * y + (0.15 if y >= 0 else -0.2), lab, ha="center", fontsize=11)
    ax.add_patch(FancyArrowPatch((1.6, 0.25), (0.25, 1.6), connectionstyle="arc3,rad=0.4", arrowstyle="-|>", mutation_scale=12, color=INK_2, lw=1))
    ax.text(1.35, 1.35, "× i", fontsize=12, color=INK_2)
    ax.set_title("i를 곱할 때마다 90°씩 돈다\n" + r"두 번 돌면 반대쪽: $i^2 = -1$", fontsize=11)
    ax = axes[1]
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=FADED, lw=1.5))
    a = np.deg2rad(50)
    arrow(ax, (0, 0), (np.cos(a), np.sin(a)), DATA)
    ax.plot([np.cos(a), np.cos(a)], [0, np.sin(a)], color=DATA, ls=":", lw=1.2)
    ax.add_patch(Arc((0, 0), 0.6, 0.6, theta1=0, theta2=50, color=INK_2, lw=1))
    ax.text(0.38, 0.14, "θ", fontsize=11)
    ax.text(np.cos(a) + 0.08, np.sin(a) + 0.1, r"$e^{i\theta} = \cos\theta + i \sin\theta$", fontsize=11.5)
    ax.text(0, -1.55, "길이 1, 각도 θ인 화살표(그림 2의 원 위의 점)", ha="center", fontsize=10, color=INK_2)
    ax.set_title("오일러 공식: e의 허수 제곱은 원 위의 점", fontsize=11)
    ax = axes[2]
    z = 1.2 * np.exp(1j * np.deg2rad(20))
    w = 1.5 * np.exp(1j * np.deg2rad(50))
    zw = z * w
    for v, c, lab in [(z, DATA, "z: 길이 1.2, 각도 20°"), (w, ACCENT, "w: 길이 1.5, 각도 50°"), (zw, GOOD, "z × w: 길이 1.8, 각도 70°")]:
        arrow(ax, (0, 0), (v.real, v.imag), c)
        ax.plot([], [], color=c, lw=2.2, label=lab)
    ax.legend(frameon=False, loc="lower left", fontsize=9.5)
    ax.set_title("복소수의 곱: 길이는 곱하고, 각도는 더한다\n= 늘이면서 돌리기", fontsize=11)
    plt.tight_layout()
    save(fig, "fig06_complex.png")


# ---------------------------------------------------------------------------
def fig07_clocks():
    """위치 인코딩: 빠르기가 다른 시계 바늘들로 자리를 적는다."""
    speeds = [1.0, 0.3, 0.1, 0.03]
    positions = [0, 1, 2, 5, 10, 30]
    fig, axes = plt.subplots(len(speeds), len(positions), figsize=(13, 8.2))
    for r, w in enumerate(speeds):
        for c, pos in enumerate(positions):
            ax = axes[r, c]
            ax.set_xlim(-1.3, 1.3)
            ax.set_ylim(-1.3, 1.3)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.add_patch(Circle((0, 0), 1, fc=NEUTRAL_FILL, ec=FADED, lw=1))
            ang = w * pos
            col = [DATA, ACCENT, GOOD, INK_2][r]
            arrow(ax, (0, 0), (0.9 * np.sin(ang), 0.9 * np.cos(ang)), col, lw=2, ms=10)   # 12시에서 시계 방향: (가로, 세로) = (sin, cos)
            ax.text(0, -1.25, f"({np.sin(ang):.2f}, {np.cos(ang):.2f})".replace("-", "−"), ha="center", va="top", fontsize=8.5, color=INK_2)
            if r == 0:
                ax.set_title(f"자리 {pos}", fontsize=11)
        axes[r, 0].text(-1.6, 0, f"바늘 {r + 1}\n자리마다\n{w:g}라디안", ha="right", va="center", fontsize=10, color=[DATA, ACCENT, GOOD, INK_2][r])
    fig.suptitle("위치 인코딩(1.10): 빠른 바늘은 가까운 자리를, 느린 바늘은 먼 자리를 가린다. 자리 = 바늘들의 (sin, cos)를 늘어놓은 벡터",
                 fontsize=12, y=1.0)
    plt.tight_layout()
    save(fig, "fig07_clocks.png")


# ---------------------------------------------------------------------------
def fig08_rope():
    """RoPE: 쿼리와 키를 자리만큼 돌린다. 둘을 똑같이 더 돌려도 사이각은 그대로라, 내적은 자리의 차이만 본다."""
    theta = np.deg2rad(25)
    q0 = np.deg2rad(10)
    k0 = np.deg2rad(70)
    cases = [(1, 3), (5, 7), (2, 6)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
    for ax, (m, n) in zip(axes, cases):
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Circle((0, 0), 1, fill=False, ec=FADED, lw=1))
        aq, ak = q0 + m * theta, k0 + n * theta
        arrow(ax, (0, 0), (np.cos(q0), np.sin(q0)), FADED, lw=1.2, ms=10)
        arrow(ax, (0, 0), (np.cos(k0), np.sin(k0)), FADED, lw=1.2, ms=10)
        arrow(ax, (0, 0), (np.cos(aq), np.sin(aq)), DATA)
        arrow(ax, (0, 0), (np.cos(ak), np.sin(ak)), ACCENT)
        ax.text(1.15 * np.cos(aq), 1.15 * np.sin(aq), f"쿼리\n(자리 {m})", ha="center", va="center", fontsize=9.5, color=DATA)
        ax.text(1.15 * np.cos(ak), 1.15 * np.sin(ak), f"키\n(자리 {n})", ha="center", va="center", fontsize=9.5, color=ACCENT)
        lo, hi = sorted([np.rad2deg(aq), np.rad2deg(ak)])
        ax.add_patch(Arc((0, 0), 0.7, 0.7, theta1=lo, theta2=hi, color=INK, lw=1.4))
        diff = np.rad2deg(ak - aq)
        dot = np.cos(ak - aq)
        ax.text(0, -1.3, f"사이각 {diff:.0f}° → 내적 {dot:.3f}".replace("-", "−"), ha="center", fontsize=11, weight="bold")
        ax.set_title(f"쿼리 자리 {m}, 키 자리 {n}: 거리 {n - m}", fontsize=11.5)
    fig.text(0.5, -0.02, "회색 = 돌리기 전, 색 = 자리 × 25°만큼 돌린 뒤. 거리가 같으면(왼쪽, 가운데) 둘 다 같은 각도만큼 더 돌 뿐이라 사이각과 내적이 같다. 거리가 다르면(오른쪽) 달라진다.",
             ha="center", fontsize=10, color=INK_2)
    fig.suptitle("RoPE(2.9): 자리만큼 돌린 쿼리와 키의 내적은 '몇 칸 떨어졌나'에만 달린다", fontsize=12.5, y=1.02)
    plt.tight_layout()
    save(fig, "fig08_rope.png")


if __name__ == "__main__":
    fig01_circle_wave()
    fig02_unit_circle()
    fig03_wave_params()
    fig04_adding_waves()
    fig05_inner_product()
    fig06_complex()
    fig07_clocks()
    fig08_rope()
