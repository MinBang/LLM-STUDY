"""2.8 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part3-generation/ch08-gpt/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다. 학습 결과 그림은 노트북 01~03이 그립니다.
fig03과 fig05의 숫자는 각 논문과 모델 카드에 적힌 값입니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 3부(생성)의 주인공 색은 보라입니다.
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
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
SOUND_C, SOUND_SOFT = "#00b894", "#d4f3ec"
MASK_C = "#d9d9d9"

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
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text, fc, ec=INK_2, fs=10, color=INK, weight="normal", lw=1.0, round_=True, **kw):
    style = "round,pad=0,rounding_size=0.08" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight, **kw)


def fig01_continuation():
    """비유: 이어 쓰기 장인. 앞을 주면 다음 낱말의 확률을 매기고, 하나를 골라 잇는다(되풀이)."""
    fig, ax = plt.subplots(figsize=(12, 5.0))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.0)
    ax.axis("off")
    ax.text(0.2, 4.7, "이어 쓰기 장인: 앞을 읽고 다음 낱말의 확률을 매긴 뒤, 하나를 골라 붙이고, 다시 읽는다", fontsize=12.5,
            weight="bold", color=INK)
    words = ["이", "영화", "진짜"]
    x = 0.3
    for w in words:
        box(ax, x, 3.3, 0.95, 0.6, w, DATA_SOFT, ec=DATA, fs=11, round_=False)
        x += 1.05
    box(ax, x, 3.3, 0.95, 0.6, "?", "white", ec=ACCENT, fs=13, round_=False, lw=1.6)
    arrow(ax, (x + 1.1, 3.6), (x + 1.7, 3.6))
    box(ax, x + 1.8, 3.0, 2.0, 1.2, "GPT\n(디코더 전용\n트랜스포머)", ACCENT_SOFT, ec=ACCENT, fs=10.5, weight="bold")
    cands = [("재밌다", 0.41), ("최고", 0.22), ("별로", 0.14), ("감동", 0.09), ("…", 0.14)]
    bx = x + 4.3
    for i, (w, p) in enumerate(cands):
        y = 4.1 - i * 0.42
        ax.add_patch(Rectangle((bx + 1.0, y - 0.13), p * 6, 0.26, fc=DATA if i == 0 else DATA_SOFT, ec="none"))
        ax.text(bx + 0.9, y, w, ha="right", va="center", fontsize=10, color=INK)
        ax.text(bx + 1.05 + p * 6, y, f"{p:.2f}", va="center", fontsize=9, color=INK_2)
    arrow(ax, (x + 3.85, 3.6), (bx + 0.1, 3.6))
    ax.text(bx + 1.0, 4.45, "다음 낱말의 확률", fontsize=9.5, color=INK_2)
    # 되풀이
    x2 = 0.3
    for w in words + ["재밌다"]:
        box(ax, x2, 1.2, 0.95, 0.6, w, DATA_SOFT if w != "재밌다" else DATA, ec=DATA, fs=11, round_=False,
            color=INK if w != "재밌다" else "white")
        x2 += 1.05
    box(ax, x2, 1.2, 0.95, 0.6, "?", "white", ec=ACCENT, fs=13, round_=False, lw=1.6)
    ax.add_patch(FancyArrowPatch((bx + 1.6, 1.85), (x2 - 0.2, 1.55), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                 mutation_scale=12, color=ACCENT, lw=1.4))
    ax.text(x2 + 1.2, 1.5, "고른 낱말을 붙이고 다시 앞을 읽는다(자기회귀)", fontsize=10, color=ACCENT, va="center")
    ax.text(0.3, 0.45, "디코딩 전략 = 장인의 성격: 늘 1등만 고르면 무난하지만 지루하고(그리디), 주사위를 너무 자유롭게 굴리면 횡설수설한다(높은 온도)",
            fontsize=10, color=INK_2)
    save(fig, "fig01_continuation.png")


def fig02_causal():
    """인과 마스크: 자리 i는 0..i만 본다. 한 번의 계산으로 모든 자리의 다음 글자를 동시에 맞힌다."""
    chars = ["이", " ", "영", "화", " ", "최"]
    nxt = [" ", "영", "화", " ", "최", "고"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axes[0]
    n = len(chars)
    m = np.tril(np.ones((n, n)))
    ax.imshow(m, cmap=plt.matplotlib.colors.ListedColormap(["white", DATA_SOFT]), vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, "✓" if m[i, j] else "×", ha="center", va="center", fontsize=12,
                    color=DATA if m[i, j] else MASK_C)
    lab = [c if c != " " else "␣" for c in chars]
    ax.set_xticks(range(n), lab)
    ax.set_yticks(range(n), lab)
    ax.set_xlabel("볼 수 있는 글자(키)")
    ax.set_ylabel("지금 자리(쿼리)")
    ax.set_title("인과 마스크: 자기와 앞만 본다", fontsize=12)
    for s in ax.spines.values():
        s.set_color(FADED)
    ax.tick_params(length=0)
    ax = axes[1]
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    for i, (c, y) in enumerate(zip(chars, nxt)):
        x = 0.3 + i * 1.1
        box(ax, x, 0.4, 0.85, 0.6, c if c != " " else "␣", DATA_SOFT, ec=DATA, fs=12, round_=False)
        arrow(ax, (x + 0.42, 1.05), (x + 0.42, 1.65), color=FADED, lw=1, ms=8)
        box(ax, x, 3.2, 0.85, 0.6, y if y != " " else "␣", ACCENT_SOFT, ec=ACCENT, fs=12, round_=False)
        arrow(ax, (x + 0.42, 2.55), (x + 0.42, 3.15), color=FADED, lw=1, ms=8)
    box(ax, 0.3, 1.7, 6.35, 0.8, "디코더 전용 트랜스포머 (블록 × N, 인과 마스크)", NEUTRAL_FILL, fs=10.5, weight="bold")
    ax.text(0.3, 4.05, "정답 = 한 칸씩 밀린 다음 글자: 자리 6개의 '다음 글자 맞히기'를 한 번에", fontsize=10.5, color=INK)
    ax.text(0.3, 0.05, "입력 글자", fontsize=9.5, color=INK_2)
    save(fig, "fig02_causal.png")


def fig03_gpt_sizes():
    """GPT-1·2·3의 매개변수 수(로그 눈금)와 학습 데이터."""
    names = ["GPT-1\n(2018)", "GPT-2\n(2019)", "GPT-3\n(2020)"]
    params = [1.17e8, 1.5e9, 1.75e11]
    labels = ["1억 1,700만", "15억", "1,750억"]
    notes = ["책 7,000권 남짓(BooksCorpus)\n사전학습 + 미세조정", "웹 문서 800만 개(WebText, 40GB)\n미세조정 없이: 제로샷",
             "토큰 3,000억 개\n예시 몇 개로: 퓨샷"]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.arange(3)
    ax.bar(xs, params, color=[DATA_SOFT, "#b8a6f2", DATA], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(1e7, 3e13)
    for x, p, l, nt in zip(xs, params, labels, notes):
        ax.text(x, p * 1.6, l, ha="center", fontsize=12, weight="bold", color=INK)
        ax.text(x, p * 12, nt, ha="center", fontsize=9.5, color=INK_2, va="bottom")
    ax.set_xticks(xs, names, fontsize=11)
    ax.set_ylabel("매개변수 수 (로그 눈금)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0e}".replace("e+0", "e").replace("e+", "e")))
    ax.set_title("GPT-1 → GPT-2 → GPT-3: 2년 사이 1,500배", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig03_gpt_sizes.png")


def fig04_topk_topp():
    """top-k와 top-p의 후보 선택 비교: 뾰족한 분포와 평평한 분포."""
    sharp = np.array([0.62, 0.18, 0.07, 0.04, 0.03, 0.02, 0.015, 0.01, 0.008, 0.007])
    flat = np.array([0.14, 0.13, 0.12, 0.11, 0.10, 0.10, 0.09, 0.08, 0.07, 0.06])
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 5.6), sharey="row")
    for r, (dist, dname) in enumerate([(sharp, "뾰족한 분포(다음이 거의 정해진 자리)"), (flat, "평평한 분포(무엇이 와도 될 자리)")]):
        for c, (rule, title) in enumerate([("k", "top-k (k = 5)"), ("p", "top-p (p = 0.9)")]):
            ax = axes[r, c]
            if rule == "k":
                keep = np.arange(len(dist)) < 5
            else:
                keep = (np.cumsum(dist) - dist) < 0.9
            ax.bar(range(len(dist)), dist, color=[DATA if k else MASK_C for k in keep])
            ax.set_xticks(range(len(dist)), [f"{i + 1}" for i in range(len(dist))], fontsize=9)
            ax.set_title(f"{title} · {dname}: 후보 {keep.sum()}개", fontsize=10.5)
            ax.spines[["top", "right"]].set_visible(False)
            if c == 0:
                ax.set_ylabel("확률")
    axes[1, 0].set_xlabel("다음 토큰 후보(확률 순위)")
    axes[1, 1].set_xlabel("다음 토큰 후보(확률 순위)")
    fig.suptitle("보라 = 남기는 후보. top-k는 늘 k개, top-p는 분포의 모양에 따라 후보 수가 바뀐다", fontsize=11.5)
    plt.tight_layout()
    save(fig, "fig04_topk_topp.png")


def fig05_tokens_vs_params():
    """모델 크기와 학습 토큰 수: 친칠라의 D ≈ 20N 선과 실제 모델들."""
    # (이름, N, D, 글자 위치(점에서 떨어진 거리, 포인트), 글자 정렬). 점이 겹치는 Chinchilla와 LLaMA 65B는 선으로 잇는다.
    models = [("GPT-3", 175e9, 300e9, (-25, -42), "right"), ("Gopher", 280e9, 300e9, (15, -42), "left"),
              ("LLaMA 65B", 65e9, 1.4e12, (-30, 34), "right"), ("Chinchilla", 70e9, 1.4e12, (34, -14), "left"),
              ("Llama 3 8B", 8e9, 15e12, (14, -2), "left"), ("Qwen2.5-0.5B", 0.5e9, 18e12, (-6, 24), "left")]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    n = np.geomspace(1e8, 1e12, 50)
    ax.loglog(n, 20 * n, "--", color=INK_2, lw=1.2)
    ax.text(3e9, 1.4e10, "친칠라의 컴퓨트 최적: D ≈ 20N", fontsize=10, color=INK_2)
    for name, N, D, off, ha in models:
        color = ACCENT if D < 20 * N else (DATA if D < 100 * N else SOUND_C)
        ax.loglog(N, D, "o", ms=10, color=color, mec="white", mew=1.2)
        ax.annotate(f"{name}\n(매개변수 하나에 토큰 {D / N:,.0f}개)", (N, D), textcoords="offset points", xytext=off,
                    ha=ha, va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=FADED, lw=0.8, shrinkA=2, shrinkB=6))
    ax.set_xlim(1e8, 2e12)
    ax.set_ylim(1e10, 1e14)
    ax.set_xlabel("매개변수 수 N (로그 눈금)")
    ax.set_ylabel("학습 토큰 수 D (로그 눈금)")
    ax.set_title("모델 크기와 학습 토큰 수: 주황은 선 아래(데이터가 모자람), 청록은 선보다 훨씬 위", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig05_tokens_vs_params.png")


if __name__ == "__main__":
    fig01_continuation()
    fig02_causal()
    fig03_gpt_sizes()
    fig04_topk_topp()
    fig05_tokens_vs_params()
