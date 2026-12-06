"""0.6 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch06-probability/images/make_figures.py

그림 1~8은 이 스크립트가, 그림 9~13(큰 수의 법칙, 내적의 분산, 샘플링, 지수 이동 평균, 노이즈 더하기)은 노트북 01이 그립니다.
그림 1, 3의 단어 확률은 설명을 위해 정한 예입니다.
"""
from math import comb
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"
CAT3 = [DATA, ACCENT, GOOD]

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


# ---------------------------------------------------------------------------
def fig01_bags():
    """언어 모델 = 앞 단어마다 다른 주머니. 공의 비율이 다음 단어의 확률."""
    bags = [("'영화가' 다음 주머니", [("재밌다", 5), ("지루하다", 3), ("길다", 2)]),
            ("'날씨가' 다음 주머니", [("좋다", 6), ("춥다", 3), ("덥다", 1)])]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4), gridspec_kw={"width_ratios": [1, 1.25]})
    rng = np.random.default_rng(3)
    for row, (title, words) in enumerate(bags):
        ax = axes[row, 0]
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((-1.15, -1.15), 2.3, 2.05, boxstyle="round,pad=0.12,rounding_size=0.6", fc=NEUTRAL_FILL, ec=INK_2, lw=1.6))
        ax.add_patch(Polygon([[-0.5, 0.95], [0.5, 0.95], [0.32, 1.3], [-0.32, 1.3]], closed=True, fc=NEUTRAL_FILL, ec=INK_2, lw=1.6))
        pos = []
        while len(pos) < 10:
            p = rng.uniform([-0.85, -0.85], [0.85, 0.65])
            if all(np.hypot(*(p - q)) > 0.42 for q in pos):
                pos.append(p)
        k = 0
        for (w, n), c in zip(words, CAT3):
            for _ in range(n):
                ax.add_patch(Circle(pos[k], 0.19, fc=c, ec="white", lw=1.2))
                k += 1
        ax.set_title(title, fontsize=11.5)
        ax = axes[row, 1]
        names = [w for w, _ in words]
        probs = [n / 10 for _, n in words]
        bars = ax.barh(names[::-1], probs[::-1], color=CAT3[:len(words)][::-1], height=0.55)
        for b_, (w, n) in zip(bars, words[::-1]):
            ax.text(b_.get_width() + 0.015, b_.get_y() + b_.get_height() / 2, f"공 {n}개 / 10개 = {n / 10:g}", va="center", fontsize=10.5)
        ax.set_xlim(0, 0.95)
        ax.set_xlabel("다음 단어의 확률" if row == 1 else "")
        ax.set_title("공의 비율 = 확률 (모두 더하면 1)", fontsize=11.5)
        clean(ax)
    fig.suptitle("언어 모델은 앞 단어마다 다른 주머니에서 다음 단어를 꺼낸다(1.1, 2.8)", fontsize=12.5, y=1.0)
    plt.tight_layout()
    save(fig, "fig01_bags.png")


# ---------------------------------------------------------------------------
def fig02_area():
    """조건부 확률 = 보는 칸을 좁히기. 100일을 10×10 칸으로."""
    rain = lambda x: x < 3  # noqa: E731
    umb = lambda x, y: (rain(x) and y < 8) or (not rain(x) and y == 0)  # noqa: E731
    panels = [("① 100일 전체에서 우산을 가져온 날", "all", "P(우산) = 31 / 100 = 0.31"),
              ("② 비 온 날(30일)만 보면", "rain", "P(우산 | 비) = 24 / 30 = 0.8"),
              ("③ 우산을 가져온 날(31일)만 보면", "umb", "P(비 | 우산) = 24 / 31 ≈ 0.77")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.2))
    for ax, (title, mode, formula) in zip(axes, panels):
        ax.set_xlim(-0.3, 10.3)
        ax.set_ylim(-1.9, 10.9)
        ax.set_aspect("equal")
        ax.axis("off")
        for x in range(10):
            for y in range(10):
                inside = mode == "all" or (mode == "rain" and rain(x)) or (mode == "umb" and umb(x, y))
                fc = DATA_SOFT if rain(x) else NEUTRAL_FILL
                ax.add_patch(Rectangle((x + 0.05, y + 0.05), 0.9, 0.9, fc=fc, ec="white", lw=0.5, alpha=1 if inside else 0.25))
                if umb(x, y):
                    ax.add_patch(Circle((x + 0.5, y + 0.5), 0.28, fc=ACCENT, ec="none", alpha=1 if inside else 0.25))
        if mode == "rain":
            ax.add_patch(Rectangle((0, 0), 3, 10, fill=False, ec=DATA, lw=2.4))
        ax.plot([3, 3], [0, 10], color=INK_2, lw=1.2, ls=":")
        ax.text(1.5, 10.25, "비 30일", ha="center", fontsize=10, color=DATA, weight="bold")
        ax.text(6.5, 10.25, "맑음 70일", ha="center", fontsize=10, color=INK_2, weight="bold")
        ax.text(5, -0.75, formula, ha="center", fontsize=11.5, color=INK, weight="bold")
        ax.set_title(title, fontsize=11.5, pad=14)
    fig.text(0.5, -0.02, "한 칸 = 하루, 주황 점 = 우산을 가져온 날(비 온 날 24일, 맑은 날 7일). "
             "조건부 확률은 '조건에 맞는 칸만 남기고' 그 안에서 다시 세는 것이다. ②와 ③은 같은 24칸을 다른 전체로 나눈다.",
             ha="center", fontsize=10, color=INK_2)
    plt.tight_layout()
    save(fig, "fig02_area.png")


# ---------------------------------------------------------------------------
def fig03_tree():
    """확률의 연쇄 법칙: 가지를 따라 조건부 확률을 곱한다."""
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.set_xlim(-0.4, 10.6)
    ax.set_ylim(-0.4, 10.9)
    ax.axis("off")

    def node(x, y, text, hi=False):
        ax.add_patch(FancyBboxPatch((x - 0.62, y - 0.3), 1.24, 0.6, boxstyle="round,pad=0.04", fc=ACCENT_SOFT if hi else "white",
                                    ec=ACCENT if hi else INK_2, lw=1.8 if hi else 1))
        ax.text(x, y, text, ha="center", va="center", fontsize=11, weight="bold" if hi else "normal")

    def edge(x0, y0, x1, y1, p, hi=False):
        ax.add_patch(FancyArrowPatch((x0 + 0.65, y0), (x1 - 0.65, y1), arrowstyle="-|>", mutation_scale=12,
                                     color=ACCENT if hi else FADED, lw=2.2 if hi else 1.1))
        t = 0.62
        xm, ym = x0 + 0.65 + t * (x1 - x0 - 1.3), y0 + t * (y1 - y0)
        ax.text(xm, ym + 0.14, f"{p:g}", ha="center", va="bottom", fontsize=10.5, color=ACCENT if hi else INK_2,
                weight="bold" if hi else "normal", bbox=dict(fc="white", ec="none", pad=0.5))

    node(0.4, 4.6, "(시작)")
    for w, p, y, hi in [("나는", 0.2, 7.6, True), ("너는", 0.1, 4.6, False), ("오늘", 0.15, 1.6, False)]:
        edge(0.4, 4.6, 3.4, y, p, hi)
        node(3.4, y, w, hi)
    for w, p, y, hi in [("학교에", 0.3, 9.1, True), ("밥을", 0.4, 7.6, False), ("집에", 0.2, 6.1, False)]:
        edge(3.4, 7.6, 6.4, y, p, hi)
        node(6.4, y, w, hi)
    for w, p, y, hi in [("간다", 0.6, 9.8, True), ("왔다", 0.3, 8.4, False)]:
        edge(6.4, 9.1, 9.4, y, p, hi)
        node(9.4, y, w, hi)
    for x, lab in [(3.4, "첫 단어\nP(나는)"), (6.4, "둘째 단어\nP(학교에 | 나는)"), (9.4, "셋째 단어\nP(간다 | 나는, 학교에)")]:
        ax.text(x, 0.2, lab, ha="center", va="center", fontsize=10, color=INK_2)
    ax.text(7.6, 3.9, "P(나는, 학교에, 간다)\n= P(나는) × P(학교에 | 나는) × P(간다 | 나는, 학교에)\n= 0.2 × 0.3 × 0.6 = 0.036",
            ha="center", va="center", fontsize=12, color=INK,
            bbox=dict(boxstyle="round,pad=0.5", fc=ACCENT_SOFT, ec=ACCENT))
    ax.set_title("가지마다 '앞이 정해졌을 때'의 확률(조건부 확률)이 적혀 있다. 한 길의 확률 = 가지들의 곱", fontsize=11.5)
    save(fig, "fig03_tree.png")


# ---------------------------------------------------------------------------
def fig04_likelihood():
    """동전을 10번 던져 앞면 7번: 어떤 p가 이 결과를 가장 잘 설명하나."""
    p = np.linspace(0.001, 0.999, 500)
    L = p ** 7 * (1 - p) ** 3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.plot(p, L * 1000, color=DATA, lw=2.4)
    for pv, c, lab in [(0.5, FADED, "p = 0.5"), (0.7, ACCENT, "p = 0.7 (가장 높다)"), (0.9, FADED, "p = 0.9")]:
        lv = pv ** 7 * (1 - pv) ** 3
        ax.plot([pv, pv], [0, lv * 1000], color=c, lw=1.4, ls="--")
        ax.plot(pv, lv * 1000, "o", color=c if c != FADED else INK_2, ms=7)
        ax.text(pv + (0.02 if pv != 0.9 else 0.02), lv * 1000 + 0.06, f"{lab}\n{lv:.5f}", fontsize=9.5, va="bottom")
    ax.set_xlabel("동전의 앞면 확률 p (모르는 값)")
    ax.set_ylabel("우도 × 1000")
    ax.set_ylim(0, 2.9)
    ax.set_title(r"우도 $p^7 (1-p)^3$: '이 p라면 지금의 결과가 나올 확률'", fontsize=11.5)
    clean(ax)
    ax = axes[1]
    ll = 7 * np.log(p) + 3 * np.log(1 - p)
    ax.plot(p, ll, color=GOOD, lw=2.4)
    best = 7 * np.log(0.7) + 3 * np.log(0.3)
    ax.plot([0.55, 0.85], [best, best], color=ACCENT, lw=2)
    ax.plot(0.7, best, "o", color=ACCENT, ms=7)
    ax.text(0.7, best + 0.6, f"꼭대기 p = 0.7: 기울기 0 (0.5)\n로그 우도 {best:.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(-16, -3)
    ax.set_xlabel("동전의 앞면 확률 p")
    ax.set_ylabel("로그 우도")
    ax.set_title("로그를 씌워도 꼭대기는 같은 자리: 7 ln p + 3 ln(1 − p)", fontsize=11.5)
    clean(ax)
    fig.text(0.5, -0.03, "결과: 앞 앞 뒤 앞 앞 앞 뒤 앞 뒤 앞 (10번 중 앞면 7번). 가장 그럴듯한 p는 '센 비율' 7/10 = 0.7이다(최대우도 추정).",
             ha="center", fontsize=10.5, color=INK_2)
    plt.tight_layout()
    save(fig, "fig04_likelihood.png")


# ---------------------------------------------------------------------------
def seesaw(ax, xs, ws, colors, title, xlim=(0, 10)):
    mean = float(np.dot(xs, ws) / np.sum(ws))
    ax.set_xlim(xlim[0] - 0.5, xlim[1] + 0.5)
    ax.set_ylim(-1.7, 3.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([xlim[0], xlim[1]], [0, 0], color=INK, lw=3, solid_capstyle="round")
    for t in range(xlim[0], xlim[1] + 1):
        ax.plot([t, t], [-0.08, 0.08], color=INK_2, lw=1)
        ax.text(t, -0.32, str(t), ha="center", va="top", fontsize=9, color=INK_2)
    ax.add_patch(Polygon([[mean, -0.05], [mean - 0.35, -0.95], [mean + 0.35, -0.95]], closed=True, fc=ACCENT, ec="none"))
    ax.text(mean, -1.15, f"받침점 = {mean:g}", ha="center", va="top", fontsize=10.5, color=ACCENT, weight="bold")
    stack = {}
    for x, w, c in zip(xs, ws, colors):
        r = 0.22 + 0.5 * np.sqrt(w / max(ws)) if len(set(ws)) > 1 else 0.3
        h = stack.get(x, 0)
        ax.add_patch(Circle((x, 0.1 + h + r), r, fc=c, ec="white", lw=1.2))
        if len(set(ws)) > 1:
            ax.text(x, 0.1 + h + 2 * r + 0.12, f"무게 {w:g}", ha="center", fontsize=9.5)
        stack[x] = h + 2 * r
    ax.set_title(title, fontsize=11.5)
    return mean


def fig05_seesaw():
    """평균 = 시소의 받침점. 가중 평균 = 무게가 다른 공들의 받침점."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 3.8))
    m = seesaw(axes[0], [2, 3, 5, 6, 9], [1] * 5, [DATA] * 5, "평균: 같은 무게의 공 2, 3, 5, 6, 9 → 받침점 5에서 수평")
    axes[0].text(5, 2.6, "받침점에서 떨어진 거리 −3, −2, 0, +1, +4: 합이 0", ha="center", fontsize=10, color=INK_2)
    seesaw(axes[1], [1, 4, 9], [0.2, 0.5, 0.3], [DATA, ACCENT, GOOD], "가중 평균: 무게 0.2, 0.5, 0.3 → 무거운 쪽으로 받침점이 옮겨 간다")
    axes[1].text(5, 2.6, "0.2 × 1 + 0.5 × 4 + 0.3 × 9 = 4.9", ha="center", fontsize=10.5, color=INK)
    plt.tight_layout()
    save(fig, "fig05_seesaw.png")


# ---------------------------------------------------------------------------
def fig06_variance():
    """분산 = 평균에서 떨어진 거리로 만든 정사각형들의 평균 넓이."""
    sets = [("A: 3, 4, 5, 6, 7", [3, 4, 5, 6, 7], DATA), ("B: 1, 2, 5, 8, 9", [1, 2, 5, 8, 9], ACCENT)]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    for ax, (name, xs, c) in zip(axes, sets):
        xs = np.array(xs, dtype=float)
        mu = xs.mean()
        var = ((xs - mu) ** 2).mean()
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-1.9, 5.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.plot([0, 10], [0, 0], color=INK, lw=1.5)
        for t in range(0, 11):
            ax.text(t, -0.35, str(t), ha="center", va="top", fontsize=9, color=INK_2)
        ax.plot([mu, mu], [-0.2, 4.8], color=INK_2, ls=":", lw=1.2)
        ax.text(mu, 4.9, f"평균 {mu:g}", ha="center", fontsize=10, color=INK_2)
        for x in xs:
            d = x - mu
            if d != 0:
                x0 = min(x, mu)
                ax.add_patch(Rectangle((x0, 0), abs(d), abs(d), fc=c, alpha=0.18, ec=c, lw=1.2))
                left = x < mu
                ax.text(x0 + 0.1 if left else x0 + abs(d) - 0.1, abs(d) - 0.1, f"{d * d:g}", ha="left" if left else "right", va="top", fontsize=10)
            ax.plot(x, 0, "o", color=c, ms=9, zorder=4)
        ax.text(5, -1.1, f"분산 = (정사각형 넓이의 평균) = {var:g},   표준편차 = $\\sqrt{{{var:g}}}$ ≈ {np.sqrt(var):.2f}", ha="center", va="top",
                fontsize=11, weight="bold")
        ax.set_title(f"{name}: 평균은 같고 퍼진 정도가 다르다", fontsize=11.5)
    fig.text(0.5, 0.0, "점마다 평균까지의 거리를 한 변으로 하는 정사각형을 세운다. 평균에서 멀수록 넓이가 빠르게 커진다(제곱).", ha="center", fontsize=10, color=INK_2)
    plt.tight_layout()
    save(fig, "fig06_variance.png")


# ---------------------------------------------------------------------------
def fig07_galton():
    """갈톤 보드: 못에 부딪힐 때마다 왼쪽·오른쪽 반반. 길의 수는 파스칼의 삼각형, 모이면 종 모양."""
    rows = 8
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-3.6, 9.4)
    ax.set_aspect("equal")
    ax.axis("off")
    path = [0, 1, 1, 0, 1, 0, 1, 1]       # 0 = 왼쪽, 1 = 오른쪽 (그림 속 한 공의 길)
    pos = 0.0
    pts = [(0, 9.0)]
    for r in range(rows):
        y = 8.2 - r
        for k in range(r + 1):
            x = (k - r / 2)
            ax.add_patch(Circle((x, y), 0.13, fc=INK_2, ec="none"))
            ax.text(x, y + 0.22, str(comb(r, k)), ha="center", va="bottom", fontsize=8, color=DATA)
        pts.append((pos, y + 0.05))
        pos += 0.5 if path[r] else -0.5
    pts.append((pos, 0.6))
    ax.plot(*zip(*pts), color=ACCENT, lw=2.2)
    ax.add_patch(Circle(pts[0], 0.22, fc=ACCENT, ec="none"))
    for k in range(rows + 1):
        x = k - rows / 2
        h = comb(rows, k) / 70 * 3.2
        ax.add_patch(Rectangle((x - 0.42, -3.2), 0.84, h, fc=DATA_SOFT, ec=DATA, lw=1))
        ax.text(x, -3.2 + h + 0.12, str(comb(rows, k)), ha="center", va="bottom", fontsize=9, color=INK)
        ax.plot([x - 0.5, x - 0.5], [-3.2, 0.5], color=FADED, lw=0.8)
    ax.plot([rows / 2 + 0.5, rows / 2 + 0.5], [-3.2, 0.5], color=FADED, lw=0.8)
    ax.text(0, -3.55, r"칸마다 그 칸으로 가는 길의 수(모두 $2^8$ = 256개)", ha="center", va="top", fontsize=10, color=INK_2)
    ax.set_title("갈톤 보드: 못마다 왼쪽·오른쪽 반반, 보라 숫자 = 그 못에 닿는 길의 수", fontsize=11.5)
    ax = axes[1]
    n = 40
    k = np.arange(n + 1)
    pk = np.array([comb(n, i) for i in k]) / 2 ** n
    ax.bar(k, pk, color=DATA_SOFT, ec=DATA, lw=0.6, width=0.9, label="못 40줄을 지난 공이 칸 k에 떨어질 확률")
    mu, sd = n / 2, np.sqrt(n / 4)
    xs = np.linspace(0, n, 400)
    ax.plot(xs, np.exp(-(xs - mu) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)), color=ACCENT, lw=2.4, label=f"정규 분포 (평균 {mu:g}, 표준편차 {sd:.2f})")
    ax.axvspan(mu - sd, mu + sd, color=GOOD, alpha=0.12)
    inside = pk[(k >= mu - sd) & (k <= mu + sd)].sum()
    ax.text(mu, 0.142, f"평균 ± 표준편차 1개 안에\n공의 {inside:.0%} (정규 분포로는 68%)", ha="center", fontsize=10, color=INK)
    ax.set_xlim(5, 35)
    ax.set_ylim(0, 0.16)
    ax.set_xlabel("떨어진 칸 k (오른쪽으로 꺾인 횟수)")
    ax.set_ylabel("확률")
    ax.legend(frameon=False, loc="upper right", fontsize=9.5, bbox_to_anchor=(1.0, 0.86))
    ax.set_title("작은 반반을 많이 더하면 종 모양이 된다(중심극한정리)", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig07_galton.png")


# ---------------------------------------------------------------------------
def fig08_grid_dp():
    """최단 경로의 수: 칸마다 '왼쪽에서 온 수 + 아래에서 온 수'를 적어 나간다(동적 계획법)."""
    W, H = 6, 3
    cnt = np.zeros((W + 1, H + 1), dtype=int)
    for x in range(W + 1):
        for y in range(H + 1):
            cnt[x, y] = 1 if x == 0 or y == 0 else cnt[x - 1, y] + cnt[x, y - 1]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(-0.9, W + 3.6)
    ax.set_ylim(-1.0, H + 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    for x in range(W + 1):
        ax.plot([x, x], [0, H], color=FADED, lw=1.2)
    for y in range(H + 1):
        ax.plot([0, W], [y, y], color=FADED, lw=1.2)
    hx, hy = 4, 2
    ax.add_patch(FancyArrowPatch((hx - 1 + 0.25, hy), (hx - 0.25, hy), arrowstyle="-|>", mutation_scale=14, color=ACCENT, lw=2.2))
    ax.add_patch(FancyArrowPatch((hx, hy - 1 + 0.25), (hx, hy - 0.25), arrowstyle="-|>", mutation_scale=14, color=GOOD, lw=2.2))
    for x in range(W + 1):
        for y in range(H + 1):
            hi = (x, y) == (hx, hy)
            end = (x, y) == (W, H)
            ax.add_patch(Circle((x, y), 0.27, fc=ACCENT_SOFT if hi else DATA if end else "white", ec=ACCENT if hi else DATA, lw=1.6, zorder=3))
            ax.text(x, y, str(cnt[x, y]), ha="center", va="center", fontsize=10 if cnt[x, y] < 100 else 9,
                    color="white" if end else INK, weight="bold" if hi or end else "normal", zorder=4)
    ax.text(0, -0.55, "출발", ha="center", va="top", fontsize=10.5)
    ax.text(W, H + 0.45, "도착", ha="center", va="bottom", fontsize=10.5)
    ax.text(W + 0.7, 2.3, f"{cnt[hx, hy]} = {cnt[hx - 1, hy]}(왼쪽에서) + {cnt[hx, hy - 1]}(아래에서)", fontsize=11, color=INK, va="center")
    ax.text(W + 0.7, 1.55, f"도착점까지의 길: {cnt[W, H]}가지", fontsize=11, color=INK, va="center", weight="bold")
    ax.text(W + 0.7, 0.8, "칸 하나에 덧셈 한 번:\n모든 길을 하나하나 세지 않는다", fontsize=10, color=INK_2, va="center")
    ax.set_title("오른쪽 또는 위로만 가는 최단 경로의 수: 칸마다 앞 칸 두 개의 수를 더해 적는다(동적 계획법)", fontsize=11.5)
    save(fig, "fig08_grid_dp.png")


if __name__ == "__main__":
    fig01_bags()
    fig02_area()
    fig03_tree()
    fig04_likelihood()
    fig05_seesaw()
    fig06_variance()
    fig07_galton()
    fig08_grid_dp()
