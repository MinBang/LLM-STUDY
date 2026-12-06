"""0.4 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch04-exponents-and-logs/images/make_figures.py

그림 1~7은 이 스크립트가, 그림 8~9(거듭제곱 법칙 맞추기, 소프트맥스와 온도)는 노트북 01이 그립니다.
그림 3의 모델 크기는 각 논문이 밝힌 매개변수 수입니다.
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


# 수식 안에 한글을 쓸 때(그림 7)만 쓰는 설정
KO_MATH = {"mathtext.fontset": "custom", "mathtext.rm": "NanumGothic", "mathtext.it": "NanumGothic", "mathtext.bf": "NanumGothic:bold"}


def sci(v):
    """0.003은 그대로, 아주 작은 수는 2.4 × 10^-6 꼴(수식 글꼴)로."""
    if v >= 1e-3:
        return f"{v:.2g}"
    m, e = f"{v:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig01_folding():
    """종이 접기: 접을 때마다 두께가 2배."""
    fig = plt.figure(figsize=(13, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25])
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    for k in range(6):
        x = 0.25 + k * 0.95
        n = 2 ** k
        h = 0.1 * n
        for i in range(n):
            ax.add_patch(Rectangle((x, 0.6 + i * 0.1), 0.7, 0.1, fc=DATA_SOFT if i % 2 == 0 else "#d6ccf7", ec=DATA, lw=0.4))
        ax.text(x + 0.35, 0.6 + h + 0.12, f"{n}겹", ha="center", fontsize=10.5)
        ax.text(x + 0.35, 0.3, f"{k}번", ha="center", fontsize=10, color=INK_2)
    ax.text(3.0, 0.0, "접은 횟수", ha="center", fontsize=10, color=INK_2)
    ax.set_title(r"한 번 접을 때마다 두께가 2배: $2^0, 2^1, 2^2, 2^3, 2^4, 2^5$", fontsize=11.5)
    ax = fig.add_subplot(gs[1])
    n = np.arange(0, 43)
    thick = 0.1e-3 * 2.0 ** n      # 미터
    ax.semilogy(n, thick, "o-", ms=3.5, color=DATA, lw=1.8)
    marks = [(0.1e-3, "종이 한 장 0.1mm"), (8849, "에베레스트 8,849m"), (384400e3, "달까지 384,400km")]
    for v, label in marks:
        k = int(np.ceil(np.log2(v / 0.1e-3)))   # 처음으로 v를 넘는 접기 횟수
        ax.axhline(v, color=FADED, lw=1, ls="--")
        ax.text(3.5 if k == 0 else 0.5, v * 1.6, f"{label}  ({k}번 접으면 넘는다)" if k > 0 else label, fontsize=10, color=INK)
    ax.set_xlabel("접은 횟수 n")
    ax.set_ylabel("두께(미터, 로그 눈금)")
    ax.set_yticks([1e-4, 1e-2, 1, 1e2, 1e4, 1e6, 1e8], ["0.1mm", "1cm", "1m", "100m", "10km", "1,000km", "10만km"])
    ax.minorticks_off()
    clean(ax)
    ax.set_title(r"0.1mm × $2^n$: 27번이면 에베레스트, 42번이면 달까지", fontsize=11.5)
    plt.tight_layout()
    save(fig, "fig01_folding.png")


def fig02_powers():
    """지수와 값: 지수를 1씩 늘리면 값은 2배씩. 로그는 그 반대."""
    fig, ax = plt.subplots(figsize=(12.5, 3.8))
    ax.set_xlim(-3.6, 4.6)
    ax.set_ylim(-1.4, 1.9)
    ax.axis("off")
    ax.plot([-3.3, 4.3], [0.8, 0.8], color=DATA, lw=1.5)
    ax.plot([-3.3, 4.3], [-0.5, -0.5], color=ACCENT, lw=1.5)
    ax.text(-3.55, 0.8, "지수", ha="right", va="center", fontsize=11, color=DATA, weight="bold")
    ax.text(-3.55, -0.5, "값", ha="right", va="center", fontsize=11, color=ACCENT, weight="bold")
    vals = {-3: "1/8", -2: "1/4", -1: "1/2", 0: "1", 1: "2", 2: "4", 3: "8", 4: "16"}
    for k, v in vals.items():
        ax.plot(k, 0.8, "o", ms=8, color=DATA, zorder=3)
        ax.plot(k, -0.5, "o", ms=8, color=ACCENT, zorder=3)
        ax.text(k, 1.05, str(k).replace("-", "−"), ha="center", fontsize=12)
        ax.text(k, -0.85, v, ha="center", va="top", fontsize=12)
        ax.add_patch(FancyArrowPatch((k, 0.68), (k, -0.38), arrowstyle="<|-|>", mutation_scale=10, color=FADED, lw=1))
    ax.text(0.5, 1.55, r"지수를 1씩 늘리면(덧셈) → 값은 2배씩(곱셈). 아래에서 위로 거슬러 가는 것이 로그: $\log_2 8 = 3,\ \log_2 1 = 0,\ \log_2 (1/4) = -2$",
            ha="center", fontsize=11)
    ax.text(0.12, 0.32, r"↓ $2^x$", fontsize=11, color=INK_2)
    ax.text(0.12, -0.08, r"↑ $\log_2$", fontsize=11, color=INK_2)
    save(fig, "fig02_powers.png")


def fig03_log_axis():
    """같은 데이터, 두 눈금: 보통 눈금과 로그 눈금."""
    models = [("이 강의의 미니 GPT(2.8)", 1.04e6), ("GPT-1 (2018)", 117e6), ("BERT-large (2018)", 340e6),
              ("GPT-2 (2019)", 1.5e9), ("T5-11B (2019)", 11e9), ("GPT-3 (2020)", 175e9), ("PaLM (2022)", 540e9)]
    names = [m[0] for m in models][::-1]
    vals = np.array([m[1] for m in models])[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    ax.barh(names, vals / 1e9, color=DATA, height=0.6)
    ax.set_xlabel("매개변수(십억 개)")
    ax.set_title("보통 눈금: 작은 모델들은 보이지도 않는다", fontsize=11.5)
    clean(ax)
    ax = axes[1]
    ax.barh(names, vals, color=ACCENT, height=0.6)
    ax.set_xscale("log")
    ax.set_xticks([1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12], ["100만", "1,000만", "1억", "10억", "100억", "1,000억", "1조"])
    ax.minorticks_off()
    ax.set_xlim(3e5, 2e12)
    for y, v in enumerate(vals):
        lab = f"{v / 1e9:g}B" if v >= 1e9 else f"{v / 1e6:g}M"
        ax.text(v * 1.3, y, lab, va="center", fontsize=9.5)
    ax.set_xlabel("매개변수(로그 눈금: 한 칸마다 10배)")
    ax.set_title("로그 눈금: 한 칸 = 10배. 100만에서 5,000억까지 한눈에", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig03_log_axis.png")


def fig04_e():
    """자연상수 e: 이자를 잘게 나눠 붙이면 2.718…에 다가간다. eˣ와 ln x는 y = x에 비친 거울."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    ax = axes[0]
    ns = np.array([1, 2, 4, 12, 52, 365, 8760])
    vals = (1 + 1 / ns) ** ns
    ax.semilogx(ns, vals, "o-", color=DATA, lw=2, ms=7)
    ax.axhline(np.e, color=ACCENT, ls="--", lw=1.4)
    ax.text(1.1, np.e + 0.03, f"e = {np.e:.5f}…", color=ACCENT, fontsize=11)
    labels = ["1년에 1번", "2번", "4번", "매달", "매주", "매일", "매시간"]
    for n, v, l in zip(ns, vals, labels):
        last = n == ns[-1]
        ax.text(n if last else n * 1.12, v - (0.05 if last else 0.03), f"{l}\n{v:.4f}", ha="center" if last else "left",
                va="top", fontsize=8.5, color=INK_2)
    ax.set_ylim(1.75, 2.85)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("1년 이자 100%를 몇 번에 나눠 붙이나 (로그 눈금)")
    ax.set_ylabel("1년 뒤 원금의 몇 배")
    ax.set_title("나눠 붙일수록 늘지만 끝없이 늘지는 않는다 → e", fontsize=11.5)
    clean(ax)
    ax = axes[1]
    x = np.linspace(-2.5, 2.2, 200)
    ax.plot(x, np.exp(x), color=DATA, lw=2.4, label=r"$y = e^x$ (exp)")
    x2 = np.linspace(0.05, 9, 300)
    ax.plot(x2, np.log(x2), color=ACCENT, lw=2.4, label=r"$y = \ln x$ (자연로그)")
    ax.plot([-3, 9], [-3, 9], color=FADED, ls=":", lw=1.2, label="y = x (거울)")
    for (px, py) in [(0, 1), (1, np.e)]:
        ax.plot(px, py, "o", color=DATA, ms=6)
        ax.plot(py, px, "o", color=ACCENT, ms=6)
    ax.text(-0.25, 1.25, "(0, 1)", color=DATA, fontsize=9.5, ha="right")
    ax.text(1.3, np.e - 0.35, "(1, e)", color=DATA, fontsize=9.5)
    ax.text(1.05, -0.45, "(1, 0)", color=ACCENT, fontsize=9.5)
    ax.text(np.e + 0.15, 0.3, "(e, 1)", color=ACCENT, fontsize=9.5)
    ax.set_xlim(-2.6, 9)
    ax.set_ylim(-3, 9)
    ax.set_aspect("equal")
    ax.axhline(0, color=FADED, lw=1)
    ax.axvline(0, color=FADED, lw=1)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_title(r"$e^x$와 $\ln x$는 서로 되돌리는 짝: y = x에 비친 거울", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig04_e.png")


def fig05_logprob():
    """확률을 곱하면 금세 0에 가까워진다. 로그를 쓰면 더하기가 된다."""
    probs = [0.2, 0.05, 0.3, 0.1, 0.4, 0.02, 0.25, 0.1, 0.15, 0.3, 0.05, 0.2]
    prod = np.cumprod(probs)
    logs = np.cumsum(np.log(probs))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    k = np.arange(1, len(probs) + 1)
    ax.plot(k, prod, "o-", color=DATA, lw=2)
    for i in [0, 2, 5, 11]:
        ax.text(k[i] + 0.15, prod[i] + 0.004, sci(prod[i]), fontsize=9.5)
    ax.set_xlabel("단어 수")
    ax.set_ylabel("문장 확률(곱)")
    ax.set_title(f"확률을 곱하면: 단어 12개에 {sci(prod[-1])} — 금세 0에 붙는다", fontsize=11)
    clean(ax)
    ax = axes[1]
    ax.plot(k, logs, "o-", color=ACCENT, lw=2)
    for i in [0, 2, 5, 11]:
        ax.text(k[i] + 0.15, logs[i] + 0.4, f"{logs[i]:.1f}".replace("-", "−"), fontsize=9.5)
    ax.set_xlabel("단어 수")
    ax.set_ylabel("로그 확률(합)")
    ax.set_title(f"로그 확률을 더하면: {logs[-1]:.1f}처럼 다루기 좋은 수 (ln 곱 = ln의 합)".replace("-", "−"), fontsize=11)
    clean(ax)
    fig.text(0.5, -0.02, "단어마다의 다음 단어 확률: " + ", ".join(f"{p:g}" for p in probs), ha="center", fontsize=10, color=INK_2)
    plt.tight_layout()
    save(fig, "fig05_logprob.png")


def fig06_softmax():
    """소프트맥스: 점수 → e를 올리기(모두 양수, 차이를 키움) → 합으로 나누기(합이 1)."""
    names = ["고양이", "강아지", "자동차", "구름"]
    z = np.array([2.0, 1.5, -0.5, -2.0])
    e = np.exp(z)
    p = e / e.sum()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    data = [(z, "① 점수 z (음수도 있다)", DATA, "{:+.1f}"), (e, r"② $e^z$ (모두 양수, 큰 점수는 더 크게)", ACCENT, "{:.2f}"),
            (p, "③ 합 ({:.2f})으로 나누기 = 확률 (합 1)".format(e.sum()), GOOD, "{:.0%}")]
    for ax, (v, title, c, fmt) in zip(axes, data):
        bars = ax.bar(names, v, color=c, width=0.6)
        ax.axhline(0, color=INK_2, lw=0.8)
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + (0.05 * max(abs(v.max()), 1) if val >= 0 else -0.05 * max(abs(v.max()), 1)),
                    fmt.format(val).replace("-", "−"), ha="center", va="bottom" if val >= 0 else "top", fontsize=10.5)
        ax.set_title(title, fontsize=11)
        clean(ax)
    axes[0].set_ylim(-2.8, 2.8)
    axes[2].set_ylim(0, 0.75)
    fig.suptitle("소프트맥스: 점수를 확률로 — 1.3의 분류, 1.9의 어텐션, 2.8의 다음 토큰 고르기", fontsize=12.5)
    plt.tight_layout()
    save(fig, "fig06_softmax.png")


def fig07_float_bits():
    """컴퓨터 속의 수: 부호, 지수, 가수. 32비트, 16비트, bf16."""
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")
    ax.set_xlim(0, 13)
    ax.set_ylim(-0.1, 4.6)
    formats = [("float32 (32비트)", 1, 8, 23), ("float16 (16비트)", 1, 5, 10), ("bfloat16 (16비트)", 1, 8, 7)]
    w = 0.3
    for r, (name, s, e, m) in enumerate(formats):
        y = 3.7 - r * 1.25
        ax.text(0.1, y + 0.17, name, fontsize=11, va="center", weight="bold")
        x = 2.6
        for k, (n, fc, ec, lab) in enumerate([(s, NEUTRAL_FILL, INK_2, "부호"), (e, ACCENT_SOFT, ACCENT, "지수"), (m, DATA_SOFT, DATA, "가수")]):
            for i in range(n):
                ax.add_patch(Rectangle((x + i * w, y), w, 0.36, fc=fc, ec=ec, lw=0.6))
            if n:
                ax.text(x + n * w / 2, y - 0.12, f"{lab} {n}", ha="center", va="top", fontsize=9, color=ec)
            x += n * w + 0.08
    with plt.rc_context(KO_MATH):
        ax.text(0.1, 0.55, r"수 = ±(1.가수) × $2^{\mathrm{지수}}$", fontsize=13, color=INK)
        ax.text(0.1, 0.05, r"과학적 표기법(3.14 × $10^2$)을 2진수로 쓴 것. 지수 칸이 '얼마나 큰 수까지'(범위), 가수 칸이 '몇 자리까지 정확히'(정밀도)를 정한다."
                "\nbf16은 float32와 지수 칸이 같아 범위가 같고, 정밀도만 줄였다(2.11의 양자화).", fontsize=10.5, color=INK_2)
        save(fig, "fig07_float_bits.png")   # 수식은 저장할 때 그려지므로 저장도 이 설정 안에서


if __name__ == "__main__":
    fig01_folding()
    fig02_powers()
    fig03_log_axis()
    fig04_e()
    fig05_logprob()
    fig06_softmax()
    fig07_float_bits()
