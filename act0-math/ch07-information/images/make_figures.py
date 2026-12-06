"""0.7 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act0-math/ch07-information/images/make_figures.py

그림 1~7은 이 스크립트가, 그림 8~9(글자 언어 모델의 성적, 교차 엔트로피 줄이기)는 노트북 01이 그립니다.
그림 4의 단어 확률은 설명을 위해 정한 예입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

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


def H(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return abs(float(-(p * np.log2(p)).sum()))     # abs: 확실한 분포에서 −0.00이 찍히지 않게


# ---------------------------------------------------------------------------
def fig01_twenty_questions():
    """1~16 가운데 하나 맞히기: 예/아니오 질문 4번이면 된다."""
    secret = 11
    steps = [(1, 16, "8보다 큰가요?", "예"), (9, 16, "12보다 큰가요?", "아니오"), (9, 12, "10보다 큰가요?", "예"), (11, 12, "11보다 큰가요?", "아니오"), (11, 11, "", "")]
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(-0.2, 24.5)
    ax.set_ylim(-1.4, 5.6)
    ax.axis("off")
    for r, (lo, hi, q, a) in enumerate(steps):
        y = 4.6 - r * 1.15
        for k in range(1, 17):
            alive = lo <= k <= hi
            is_secret = k == secret and r == len(steps) - 1
            fc = ACCENT if is_secret else DATA_SOFT if alive else "white"
            ec = ACCENT if is_secret else DATA if alive else FADED
            ax.add_patch(FancyBboxPatch((k - 1 + 0.1, y - 0.32), 0.8, 0.64, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1.2))
            ax.text(k - 0.5, y, str(k), ha="center", va="center", fontsize=10, color="white" if is_secret else INK if alive else FADED)
        n_alive = hi - lo + 1
        if q:
            ax.text(16.4, y, f"질문 {r + 1}: {q}  → {a}", va="center", fontsize=11)
            ax.text(22.6, y, f"남은 후보 {n_alive}개", va="center", fontsize=10, color=INK_2)
        else:
            ax.text(16.4, y, "답: 11  (남은 후보 1개)", va="center", fontsize=11, weight="bold", color=ACCENT)
    ax.text(12, -1.05, r"후보 16개 → 8 → 4 → 2 → 1: 질문마다 반으로. 예/아니오 4번 = 4비트 = $\log_2 16$. 답을 '예 = 1, 아니오 = 0'으로 적으면 1010",
            ha="center", fontsize=11, color=INK)
    ax.set_title("스무고개: 1~16 가운데 내가 고른 수(11)를 맞히는 가장 빠른 방법", fontsize=12)
    save(fig, "fig01_twenty_questions.png")


# ---------------------------------------------------------------------------
def fig02_surprisal():
    """놀람 = −log₂ p. 확률이 반이 될 때마다 1비트씩 커진다."""
    fig, ax = plt.subplots(figsize=(12.5, 4.9))
    p = np.logspace(-7.3, 0, 300)
    ax.semilogx(p, -np.log2(p), color=DATA, lw=2.4)
    events = [(1.0, "해가 동쪽에서 뜬다"), (1 / 2, "동전 앞면"), (1 / 6, "주사위 6"), (1 / 16, "1~16 중 고른 수 맞히기"),
              (1 / 1024, "동전 10번 모두 앞면"), (1 / 8_145_060, "로또 1등(45개 중 6개)")]
    text_y = {1.0: -0.4, 1 / 2: 1.3, 1 / 6: 3.0, 1 / 16: 4.7}
    for pv, lab in events:
        s = -np.log2(pv)
        ax.plot(pv, s, "o", color=ACCENT, ms=8, zorder=4)
        txt = f"{lab}\n확률 {pv:.3g} → {s:.2f}비트" if pv < 1 else f"{lab}\n확률 1 → 0비트"
        if pv in text_y:          # 왼쪽에 몰린 네 개는 선 아래 빈자리에 적고 가는 선으로 잇는다
            ax.annotate(txt.replace("\n", ": "), (pv, s), xytext=(0.008, text_y[pv]), textcoords="data", fontsize=9.5, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", color=FADED, lw=0.8, relpos=(0, 0.5)))
        else:
            ax.annotate(txt, (pv, s), textcoords="offset points", xytext=(10, 6) if pv > 1e-6 else (12, -18), fontsize=9.5, va="bottom")
    ax.invert_xaxis()
    ax.set_xticks([1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7], ["1", "0.1", "0.01", "0.001", "1만분의 1", "10만분의 1", "100만분의 1", "1000만분의 1"])
    ax.minorticks_off()
    ax.set_xlabel("일어날 확률 p (로그 눈금, 오른쪽으로 갈수록 드문 일)")
    ax.set_ylabel(r"놀람 $-\log_2 p$ (비트)")
    ax.set_ylim(-2, 27)
    ax.set_title("놀람: 드문 일일수록 크다. 확률이 반으로 줄 때마다 1비트씩 (확실한 일은 0)", fontsize=12)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig02_surprisal.png")


# ---------------------------------------------------------------------------
def fig03_coin_entropy():
    """동전의 엔트로피: 반반일 때 가장 크고(1비트), 결과가 확실할수록 0에 가까워진다."""
    fig = plt.figure(figsize=(13.5, 4.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.2, 1, 1, 1])
    ax = fig.add_subplot(gs[0])
    p = np.linspace(0.001, 0.999, 400)
    ax.plot(p, [H([q, 1 - q]) for q in p], color=DATA, lw=2.4)
    for pv, c in [(0.5, ACCENT), (0.9, GOOD), (0.99, INK_2)]:
        h = H([pv, 1 - pv])
        ax.plot(pv, h, "o", color=c, ms=8)
        ax.text(pv - 0.02, h + 0.04, f"앞면 {pv:g}: {h:.2f}비트", ha="right" if pv > 0.6 else "center", fontsize=10)
    ax.set_xlabel("앞면이 나올 확률")
    ax.set_ylabel("엔트로피(비트)")
    ax.set_ylim(0, 1.15)
    ax.set_title("엔트로피 = 놀람의 평균 = 결과를 모를 때의 헷갈림", fontsize=11.5)
    clean(ax)
    for i, (pv, c) in enumerate([(0.5, ACCENT), (0.9, GOOD), (1.0, INK_2)]):
        ax = fig.add_subplot(gs[i + 1])
        ax.bar(["앞", "뒤"], [pv, 1 - pv], color=c, width=0.55)
        for x, v in enumerate([pv, 1 - pv]):
            ax.text(x, v + 0.03, f"{v:g}", ha="center", fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{['반반 동전', '찌그러진 동전', '양면이 앞면'][i]}\n엔트로피 {H([pv, 1 - pv]):.2f}비트", fontsize=10.5)
        clean(ax)
        if i:
            ax.set_yticks([])
    plt.tight_layout()
    save(fig, "fig03_coin_entropy.png")


# ---------------------------------------------------------------------------
def fig04_distributions():
    """같은 8개 후보라도 분포가 뾰족할수록 엔트로피와 퍼플렉서티가 작다."""
    words = ["재밌다", "좋다", "최고다", "별로다", "지루하다", "길다", "슬프다", "무섭다"]
    dists = [("고르게", np.full(8, 1 / 8)),
             ("조금 쏠림", np.array([0.3, 0.2, 0.15, 0.1, 0.1, 0.07, 0.05, 0.03])),
             ("많이 쏠림", np.array([0.7, 0.1, 0.05, 0.05, 0.04, 0.03, 0.02, 0.01])),
             ("확실함", np.array([1, 0, 0, 0, 0, 0, 0, 0.0]))]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2), sharey=True)
    for ax, (name, p) in zip(axes, dists):
        h = H(p)
        ax.bar(range(8), p, color=DATA, width=0.7)
        ax.set_xticks(range(8), words, rotation=60, fontsize=9)
        ax.set_title(f"{name}\n엔트로피 {h:.2f}비트 · 퍼플렉서티 {2 ** h:.2f}", fontsize=11)
        ax.set_ylim(0, 1.05)
        clean(ax)
    axes[0].set_ylabel("'영화가 …' 다음 단어의 확률")
    fig.suptitle(r"후보는 8개로 같아도, 뾰족할수록 덜 헷갈린다: 퍼플렉서티 = $2^H$(H = 엔트로피) = '실제로 헷갈리는 후보 수'", fontsize=12, y=1.04)
    plt.tight_layout()
    save(fig, "fig04_distributions.png")


# ---------------------------------------------------------------------------
def code_tree(ax, leaves, title, probs, colors):
    """leaves: [(이름, 부호)]. 0은 왼쪽 아래, 1은 오른쪽 아래로."""
    ax.set_xlim(-4.6, 4.8)
    ax.set_ylim(-4.4, 0.9)
    ax.axis("off")
    pos = {"": (0.0, 0.0)}
    for name, code in leaves:
        for d in range(1, len(code) + 1):
            pre = code[:d]
            if pre not in pos:
                px, py = pos[pre[:-1]]
                dx = [2.0, 1.2, 0.7][d - 1]
                pos[pre] = (px + (dx if pre[-1] == "1" else -dx), py - 1.0)
                ax.plot([px, pos[pre][0]], [py, pos[pre][1]], color=INK_2, lw=1.2, zorder=1)
                ax.text((px + pos[pre][0]) / 2 + (0.15 if pre[-1] == "1" else -0.15), (py + pos[pre][1]) / 2 + 0.05, pre[-1],
                        ha="center", fontsize=9.5, color=INK_2)
    ax.add_patch(Circle(pos[""], 0.16, fc=INK_2, ec="none", zorder=2))
    for (name, code), p, c in zip(leaves, probs, colors):
        x, y = pos[code]
        ax.add_patch(FancyBboxPatch((x - 0.5, y - 0.32), 1.0, 0.64, boxstyle="round,pad=0.04", fc=c, ec="none", zorder=3))
        ax.text(x, y + 0.02, name, ha="center", va="center", fontsize=11, color="white", weight="bold", zorder=4)
        ax.text(x, y - 0.55, f"부호 {code}\n확률 {p:g}", ha="center", va="top", fontsize=9, zorder=4)
    avg = sum(p * len(code) for (_, code), p in zip(leaves, probs))
    ax.set_title(title, fontsize=11.5)
    return avg


def fig05_codes():
    """부호의 길이: 자주 나오는 것에 짧은 부호. 평균 길이의 최소가 엔트로피."""
    probs = [1 / 2, 1 / 4, 1 / 8, 1 / 8]
    colors = [DATA, ACCENT, GOOD, INK_2]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    a1 = code_tree(axes[0], [("가", "0"), ("나", "10"), ("다", "110"), ("라", "111")], "p에 맞춘 부호: 자주 나오는 '가'는 1자리, 드문 '다'·'라'는 3자리", probs, colors)
    a2 = code_tree(axes[1], [("가", "00"), ("나", "01"), ("다", "10"), ("라", "11")], "q(모두 1/4)에 맞춘 부호: 모두 2자리", probs, colors)
    axes[0].text(0, -4.15, f"평균 길이 = ½×1 + ¼×2 + ⅛×3 + ⅛×3 = {a1:g}비트 = 엔트로피 H(p)", ha="center", fontsize=11, weight="bold")
    axes[1].text(0, -4.15, f"평균 길이 = ½×2 + ¼×2 + ⅛×2 + ⅛×2 = {a2:g}비트 = 교차 엔트로피 H(p, q)", ha="center", fontsize=11, weight="bold")
    fig.suptitle(f"글자 '가, 나, 다, 라'가 확률 ½, ¼, ⅛, ⅛로 나올 때: 틀린 분포 q에 맞춘 부호는 글자마다 {a2 - a1:g}비트를 더 쓴다(KL 발산)",
                 fontsize=12, y=1.0)
    plt.tight_layout()
    save(fig, "fig05_codes.png")


# ---------------------------------------------------------------------------
def fig06_ce_stack():
    """교차 엔트로피 = 엔트로피 + KL 발산."""
    p = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])
    models = [("q = p\n(½, ¼, ⅛, ⅛)", p), ("q = 고르게\n(¼, ¼, ¼, ¼)", np.full(4, 0.25)), ("q = 거꾸로\n(⅛, ⅛, ¼, ½)", np.array([1 / 8, 1 / 8, 1 / 4, 1 / 2]))]
    hp = H(p)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    w = 0.2
    x = np.arange(4)
    for i, ((name, q), c) in enumerate(zip(models, [DATA, ACCENT, GOOD])):
        ax.bar(x + (i - 1) * w, q, width=w, color=c, label=name.replace("\n", " "))
    ax.scatter(x, p, marker="_", s=700, color=INK, zorder=4, label="참 분포 p")
    ax.set_xticks(x, ["가", "나", "다", "라"])
    ax.set_ylabel("확률")
    ax.legend(frameon=False, fontsize=9, loc="upper center")
    ax.set_title("참 분포 p(검은 선)와 모델 q 세 가지", fontsize=11.5)
    clean(ax)
    ax = axes[1]
    for i, ((name, q), c) in enumerate(zip(models, [DATA, ACCENT, GOOD])):
        ce = float(-(p * np.log2(q)).sum())
        kl = ce - hp
        ax.bar(i, hp, color=NEUTRAL_FILL, ec=INK_2, width=0.55)
        ax.bar(i, kl, bottom=hp, color=c, width=0.55)
        ax.text(i, hp / 2, f"엔트로피\n{hp:g}", ha="center", va="center", fontsize=10)
        if kl > 0:
            ax.text(i, hp + kl / 2, f"KL {kl:g}", ha="center", va="center", fontsize=10, color="white", weight="bold")
        ax.text(i, ce + 0.06, f"교차 엔트로피 {ce:g}", ha="center", va="bottom", fontsize=10.5, weight="bold")
    ax.set_xticks(range(3), [m[0] for m in models], fontsize=9.5)
    ax.set_ylabel("비트(글자 하나당)")
    ax.set_ylim(0, 3.1)
    ax.set_title("교차 엔트로피 = 엔트로피(줄일 수 없는 몫) + KL 발산(q가 틀린 값)", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig06_ce_stack.png")


# ---------------------------------------------------------------------------
def fig07_ce_loss():
    """분류의 교차 엔트로피 손실 = 정답에 준 확률의 놀람(−ln q)."""
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    q = np.linspace(0.005, 1, 400)
    ax.plot(q, -np.log(q), color=DATA, lw=2.4)
    for qv, lab, off in [(0.9, "정답에 90%: 손실 0.105", (10, 12)), (0.5, "반반: 0.693", (10, 10)), (0.1, "10%: 2.303", (12, 4)),
                         (0.01, "1%만 줌(확신하고 틀림): 4.605", (14, -4))]:
        ax.plot(qv, -np.log(qv), "o", color=ACCENT, ms=8, zorder=4)
        ax.annotate(lab, (qv, -np.log(qv)), textcoords="offset points", xytext=off, fontsize=10.5)
    ax.set_xlabel("모델이 정답에 준 확률 q")
    ax.set_ylabel(r"손실 $-\ln q$")
    ax.set_ylim(0, 5.5)
    ax.set_title("교차 엔트로피 손실: 정답에 준 확률의 놀람. 정답을 확신하면 0, 정답을 무시하면 끝없이 커진다", fontsize=11.5)
    clean(ax)
    plt.tight_layout()
    save(fig, "fig07_ce_loss.png")


if __name__ == "__main__":
    fig01_twenty_questions()
    fig02_surprisal()
    fig03_coin_entropy()
    fig04_distributions()
    fig05_codes()
    fig06_ce_stack()
    fig07_ce_loss()
