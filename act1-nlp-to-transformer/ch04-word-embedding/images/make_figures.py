"""1.4 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch04-word-embedding/images/make_figures.py

이 스크립트는 개념 그림(fig02, fig03, fig04, fig05, fig06, fig08)을 그립니다.
학습 결과 그림(fig01 단어의 지도, fig07 유추 평행사변형)은 01 노트북이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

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


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def cell_color(v, vmax):
    """양수는 보라, 음수는 회색. 절댓값이 클수록 진하게."""
    a = min(abs(v) / vmax, 1.0)
    base = np.array([0x6a, 0x4c, 0xe2]) / 255 if v >= 0 else np.array([0x66, 0x66, 0x66]) / 255
    return tuple(1 - a * (1 - base))


def cosine(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def fig02_onehot_vs_dense():
    """원-핫 벡터는 모든 단어가 서로 직각, 밀집 벡터는 비슷한 단어가 비슷한 숫자."""
    words = ["재밌다", "재미있다", "팝콘"]
    dense = np.array([
        [0.8, -0.3, 0.5, 0.1, -0.6, 0.4, 0.2, -0.1],
        [0.7, -0.4, 0.5, 0.2, -0.5, 0.3, 0.1, -0.2],
        [-0.2, 0.6, 0.1, -0.7, 0.3, 0.2, -0.5, 0.4],
    ])
    hot = [3, 11, 7]  # 원-핫 벡터에서 1이 들어 있는 칸(예시)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax in (ax1, ax2):
        ax.set_xlim(-2.6, 16.5)
        ax.set_ylim(-1.7, 3.3)
        ax.axis("off")
    ax2.set_xlim(-2.6, 15.5)

    n = 14
    for r, (w, h) in enumerate(zip(words, hot)):
        y = 2 - r
        ax1.text(-0.3, y + 0.4, w, ha="right", va="center", fontsize=12, color=INK)
        for j in range(n):
            on = j == h
            ax1.add_patch(Rectangle((j, y), 0.9, 0.8, fc=DATA_COLOR if on else NEUTRAL_FILL, ec="white"))
            ax1.text(j + 0.45, y + 0.4, "1" if on else "0", ha="center", va="center", fontsize=9,
                     color="white" if on else INK_2)
        ax1.text(n + 0.2, y + 0.4, "… (12,779칸)", va="center", fontsize=10, color=INK_2)
    ax1.set_title("원-핫 벡터: 칸이 어휘집 크기만큼, 1은 딱 한 칸", loc="left")
    ax1.text(-2.4, -1.2, "코사인 유사도   재밌다·재미있다 = 0.00   재밌다·팝콘 = 0.00\n"
             "→ 모든 단어 쌍이 똑같이 남남입니다", linespacing=1.4, fontsize=10.5, color=ACCENT, va="center")

    vmax = np.abs(dense).max()
    for r, w in enumerate(words):
        y = 2 - r
        ax2.text(-0.3, y + 0.4, w, ha="right", va="center", fontsize=12, color=INK)
        for j, v in enumerate(dense[r]):
            c = cell_color(v, vmax)
            ax2.add_patch(Rectangle((j * 1.3, y), 1.2, 0.8, fc=c, ec="white"))
            ax2.text(j * 1.3 + 0.6, y + 0.4, f"{v:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=9,
                     color="white" if abs(v) / vmax > 0.55 else INK)
        ax2.text(10.5, y + 0.4, "… (100칸)", va="center", fontsize=10, color=INK_2)
    ax2.set_title("밀집 벡터: 칸은 적고, 모든 칸에 숫자가 들어 있음", loc="left")
    c1, c2 = cosine(dense[0], dense[1]), cosine(dense[0], dense[2])
    ax2.text(-2.4, -1.2, f"코사인 유사도   재밌다·재미있다 = {c1:.2f}   재밌다·팝콘 = {c2:.2f}\n"
             "→ 뜻이 가까운 단어는 숫자 무늬도 닮습니다 (숫자는 예시)",
             linespacing=1.4, fontsize=10.5, color=DATA_COLOR, va="center")
    fig.tight_layout(w_pad=2)
    save(fig, "fig02_onehot_vs_dense.png")


def fig03_embedding_lookup():
    """원-핫 벡터 × 임베딩 행렬 = 행렬에서 한 줄 꺼내기."""
    words = ["영화", "배우", "사과", "재밌다", "최고"]
    E = np.array([
        [0.2, -0.5, 0.9],
        [0.4, 0.1, -0.3],
        [-0.7, 0.8, 0.6],
        [0.5, 0.3, -0.2],
        [0.6, 0.2, -0.4],
    ])
    k = 2
    fig, ax = plt.subplots(figsize=(11, 3.9))
    ax.set_xlim(-0.5, 16.2)
    ax.set_ylim(-1.6, 6.2)
    ax.axis("off")
    cw, ch = 0.9, 0.9

    # 원-핫 벡터 (1×5)
    ox, oy = 0.3, 2.3
    for j in range(5):
        on = j == k
        ax.add_patch(Rectangle((ox + j * cw, oy), cw * 0.95, ch * 0.95,
                               fc=DATA_COLOR if on else NEUTRAL_FILL, ec="white"))
        ax.text(ox + j * cw + cw * 0.475, oy + ch * 0.475, "1" if on else "0", ha="center", va="center",
                color="white" if on else INK_2, fontsize=11)
        ax.text(ox + j * cw + cw * 0.475, oy + ch + 0.12, words[j], ha="center", va="bottom",
                fontsize=8.5, color=INK_2, rotation=0)
    ax.text(ox + 2.5 * cw, oy - 0.45, "'사과'의 원-핫 벡터\n(1 × 5)", ha="center", va="top", linespacing=1.3, fontsize=10, color=INK)
    ax.text(ox + 5 * cw + 0.35, oy + ch / 2, "×", fontsize=20, ha="center", va="center", color=INK)

    # 임베딩 행렬 (5×3)
    ex, ey = 6.2, 0.7
    for i in range(5):
        y = ey + (4 - i) * ch
        on = i == k
        ax.text(ex - 0.15, y + ch * 0.475, words[i], ha="right", va="center", fontsize=10,
                color=DATA_COLOR if on else INK_2, weight="bold" if on else "normal")
        for j in range(3):
            ax.add_patch(Rectangle((ex + j * cw, y), cw * 0.95, ch * 0.95,
                                   fc=DATA_LIGHT if on else NEUTRAL_FILL, ec="white"))
            ax.text(ex + j * cw + cw * 0.475, y + ch * 0.475, f"{E[i, j]:+.1f}".replace("-", "−"),
                    ha="center", va="center", fontsize=10, color=INK)
    ax.add_patch(Rectangle((ex - 0.05, ey + (4 - k) * ch - 0.05), 3 * cw + 0.05, ch + 0.05,
                           fill=False, ec=DATA_COLOR, lw=2))
    ax.text(ex + 1.5 * cw, ey - 0.3, "임베딩 행렬 E\n(어휘 5개 × 3차원)", ha="center", va="top", linespacing=1.3, fontsize=10, color=INK)
    ax.text(ex + 3 * cw + 0.45, oy + ch / 2, "=", fontsize=20, ha="center", va="center", color=INK)

    # 결과 (1×3)
    rx, ry = 10.3, oy
    for j in range(3):
        ax.add_patch(Rectangle((rx + j * cw, ry), cw * 0.95, ch * 0.95, fc=DATA_LIGHT, ec="white"))
        ax.text(rx + j * cw + cw * 0.475, ry + ch * 0.475, f"{E[k, j]:+.1f}".replace("-", "−"),
                ha="center", va="center", fontsize=10, color=INK)
    ax.text(rx + 1.5 * cw, ry - 0.45, "'사과'의 임베딩\n(1 × 3) = E의 3번째 줄", ha="center", va="top",
            linespacing=1.3, fontsize=10, color=INK)
    arrow(ax, (ex + 3 * cw + 0.1, ey + (4 - k) * ch + ch / 2 + 0.55), (rx - 0.1, ry + ch + 0.25),
          color=DATA_COLOR, lw=1.6, connectionstyle="arc3,rad=-0.35")
    ax.text(13.4, 4.9, "곱셈을 할 필요 없이\n표에서 '사과' 줄만\n꺼내면 같은 결과",
            linespacing=1.3, fontsize=10.5, color=DATA_COLOR, ha="left", va="top")
    save(fig, "fig03_embedding_lookup.png")


def fig04_nnlm():
    """Bengio(2003)의 신경망 언어 모델: 앞 단어들의 임베딩을 이어 붙여 다음 단어를 맞힌다."""
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    ctx = ["고양이가", "방에서", "조용히"]
    xs = [1.4, 3.6, 5.8]
    for x, w in zip(xs, ctx):
        box(ax, x - 0.75, 0.3, 1.5, 0.7, w, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=11)
    ax.text(7.0, 0.65, "입력: 앞 단어 3개", fontsize=10, color=INK_2, va="center")

    # 공유 임베딩 표
    box(ax, 0.55, 1.65, 6.1, 0.75, "임베딩 표 C에서 각 단어의 줄 꺼내기 (세 단어가 같은 표를 씀)",
        fc="white", ec=DATA_COLOR, color=DATA_COLOR, fs=10.5)
    for x in xs:
        arrow(ax, (x, 1.0), (x, 1.62), color=INK_2)
    # 임베딩 벡터
    for x in xs:
        for j in range(4):
            ax.add_patch(Rectangle((x - 0.6 + j * 0.3, 3.0), 0.28, 0.4, fc=DATA_LIGHT, ec="white"))
        arrow(ax, (x, 2.42), (x, 2.98), color=INK_2)
    ax.text(7.0, 3.2, "단어마다 밀집 벡터 하나", fontsize=10, color=INK_2, va="center")
    # 이어 붙이기
    for k in range(12):
        ax.add_patch(Rectangle((1.6 + k * 0.33, 4.2), 0.31, 0.4, fc=DATA_LIGHT, ec="white"))
    for x in xs:
        arrow(ax, (x, 3.42), (min(max(x, 1.9), 5.3), 4.18), color=INK_2, lw=1.1)
    ax.text(7.0, 4.4, "이어 붙이기", fontsize=10, color=INK_2, va="center")
    # 은닉층
    box(ax, 2.1, 5.3, 3.0, 0.65, "은닉층 (tanh)", fc="white", ec=INK_2, fs=11)
    arrow(ax, (3.6, 4.62), (3.6, 5.28), color=INK_2)
    # 소프트맥스
    box(ax, 1.4, 6.6, 4.4, 0.65, "소프트맥스: 어휘집 전체에 확률 나눠 주기", fc="white", ec=ACCENT, color=INK, fs=10.5)
    arrow(ax, (3.6, 5.97), (3.6, 6.58), color=INK_2)
    ax.text(5.95, 6.05, "↑ 단어 수만 개의 점수를\n   매번 모두 계산 (느림)", linespacing=1.3, fontsize=9.5, color=ACCENT, va="center")

    # 출력 확률 막대
    cand = ["걷는다", "잔다", "뛴다", "먹는다", "…"]
    probs = [0.34, 0.27, 0.18, 0.06, 0.0]
    bx = 8.8
    for i, (c, p) in enumerate(zip(cand, probs)):
        y = 7.75 - i * 0.48
        ax.text(bx - 0.1, y, c, ha="right", va="center", fontsize=10, color=INK)
        if p > 0:
            ax.add_patch(Rectangle((bx, y - 0.15), p * 5, 0.3, fc=DATA_COLOR if i == 0 else DATA_LIGHT, ec="none"))
            ax.text(bx + p * 5 + 0.08, y, f"{p:.2f}", va="center", fontsize=9, color=INK_2)
    ax.text(bx + 0.9, 8.35, "다음 단어의 확률", ha="center", fontsize=10.5, color=INK)
    arrow(ax, (5.85, 7.15), (7.95, 7.75), color=INK_2, connectionstyle="arc3,rad=-0.2")
    save(fig, "fig04_nnlm.png")


def fig05_skipgram_window():
    """Skip-gram의 문맥 창: 가운데 단어 하나로 양옆 단어를 맞힌다. 창은 한 칸씩 미끄러진다."""
    toks = ["철수", "는", "영희", "에게", "사과", "를", "건네다", "었", "다"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(-1.6, 11.2)
    ax.set_ylim(-0.6, 5.0)
    ax.axis("off")
    w = 1.05
    for row, (center, y) in enumerate([(4, 3.2), (5, 0.6)]):
        for i, t in enumerate(toks):
            x = i * 1.2
            in_win = abs(i - center) <= 2
            if i == center:
                fc, ec, col = DATA_COLOR, DATA_COLOR, "white"
            elif in_win:
                fc, ec, col = DATA_LIGHT, DATA_LIGHT, INK
            else:
                fc, ec, col = NEUTRAL_FILL, NEUTRAL_FILL, INK_2
            box(ax, x, y, w, 0.7, t, fc=fc, ec=ec, color=col, fs=11.5)
        cx = center * 1.2 + w / 2
        for i in range(center - 2, center + 3):
            if i == center or i < 0 or i >= len(toks):
                continue
            tx = i * 1.2 + w / 2
            arrow(ax, (cx, y + 0.72), (tx, y + 0.74), color=DATA_COLOR, lw=1.3,
                  connectionstyle=f"arc3,rad={-0.5 if i > center else 0.5}")
        ax.add_patch(Rectangle(((center - 2) * 1.2 - 0.1, y - 0.12), 4 * 1.2 + w + 0.2, 0.94,
                               fill=False, ec=DATA_COLOR, lw=1.2, ls="--"))
        pairs = [toks[i] for i in range(center - 2, center + 3) if i != center and 0 <= i < len(toks)]
        ax.text(-1.5, y + 0.35, ["가운데:\n'사과'", "가운데:\n'를'"][row], ha="left", va="center", linespacing=1.3, fontsize=9.5, color=INK_2)
        ax.text(0.0, y - 0.42, "만드는 (가운데, 주변) 쌍:  " +
                "   ".join(f"({toks[center]}, {p})" for p in pairs), fontsize=10, color=INK, va="center")
    ax.text(5.4, 4.75, "문맥 창(크기 2): 가운데 단어 양옆으로 두 칸씩", ha="center", fontsize=11, color=INK)
    arrow(ax, (10.75, 3.0), (10.75, 1.5), color=INK_2, lw=1.2)
    ax.text(10.9, 2.25, "한 칸\n이동", linespacing=1.3, fontsize=9.5, color=INK_2, va="center")
    save(fig, "fig05_skipgram_window.png")


def fig06_negative_sampling():
    """네거티브 샘플링: 진짜 이웃은 당기고, 무작위로 뽑은 가짜 이웃은 민다."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})

    # 왼쪽: 수만 지선다 → O/X 문제 몇 개
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("문제를 바꾸기", loc="left")
    box(ax1, 0.2, 6.3, 9.6, 3.0, "", fc=NEUTRAL_FILL, ec=NEUTRAL_FILL)
    ax1.text(0.5, 8.75, "원래 Skip-gram: 어휘집 전체에서 고르기", fontsize=11, color=INK, va="center")
    ax1.text(0.5, 7.85, "'송강호' 옆에 올 단어는? 12,779개 중 하나", fontsize=10.5, color=INK_2, va="center")
    ax1.text(0.5, 7.0, "→ 소프트맥스 분모에 12,779개의 점수가 모두 필요", fontsize=10.5, color=ACCENT, va="center")
    arrow(ax1, (5, 6.2), (5, 5.35), color=INK_2, lw=1.6)
    box(ax1, 0.2, 0.3, 9.6, 4.9, "", fc="white", ec=DATA_COLOR, lw=1.4)
    ax1.text(0.5, 4.6, "네거티브 샘플링: O/X 문제 몇 개", fontsize=11, color=DATA_COLOR, va="center")
    qs = [("(송강호, 연기)", "진짜 이웃인가?", "O", DATA_COLOR),
          ("(송강호, 팝콘)", "", "X", INK_2),
          ("(송강호, 주말)", "", "X", INK_2),
          ("(송강호, ㅋㅋ)", "무작위로 뽑은 가짜", "X", INK_2),
          ("(송강호, 그래픽)", "", "X", INK_2),
          ("(송강호, 결말)", "", "X", INK_2)]
    for i, (pair, note, ans, col) in enumerate(qs):
        y = 3.85 - i * 0.58
        ax1.text(0.7, y, pair, fontsize=10.5, color=INK, va="center")
        ax1.text(4.6, y, ans, fontsize=11.5, color=col, va="center", weight="bold")
        if note:
            ax1.text(5.4, y, note, fontsize=9.5, color=INK_2, va="center")

    # 오른쪽: 벡터 공간에서 당기고 밀기
    ax2.set_xlim(-3.2, 3.6)
    ax2.set_ylim(-2.95, 2.6)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("한 번의 학습 걸음이 하는 일", loc="left")
    c = np.array([0.0, 0.0])
    ax2.plot(*c, "o", color=DATA_COLOR, ms=12, zorder=5)
    ax2.text(0.0, -0.42, "송강호", ha="center", fontsize=11, color=DATA_COLOR, weight="bold")
    pos = np.array([1.6, 1.0])
    ax2.plot(*pos, "o", color=DATA_COLOR, ms=9, zorder=5)
    ax2.text(pos[0] + 0.15, pos[1] + 0.2, "연기 (진짜 이웃)", fontsize=10.5, color=INK)
    arrow(ax2, pos * 0.92, pos * 0.45, color=DATA_COLOR, lw=2.2, ms=16)
    ax2.text(0.95, 0.85, "당기기", fontsize=10, color=DATA_COLOR, ha="right")
    negs = {"팝콘": (-1.2, 1.1), "주말": (-1.5, -0.4), "ㅋㅋ": (-0.45, -1.2), "그래픽": (1.0, -1.2), "결말": (1.7, -0.1)}
    for name, (x, y) in negs.items():
        p = np.array([x, y])
        ax2.plot(*p, "o", color=INK_2, ms=8, zorder=5)
        d = p / np.linalg.norm(p)
        arrow(ax2, p + d * 0.12, p + d * 0.75, color=INK_2, lw=1.4)
        ax2.text(*(p + d * 0.95 + np.array([0.0, 0.05])), name, fontsize=10, color=INK_2, ha="center", va="center")
    ax2.text(-3.1, -2.85, "가짜 이웃은 밀어내기 (무작위로 K개, 여기서는 5개)", fontsize=10, color=INK_2)
    fig.tight_layout(w_pad=2)
    save(fig, "fig06_negative_sampling.png")


def fig08_fasttext():
    """FastText: 단어를 글자 n-gram으로 쪼개 그 벡터를 모두 더한다."""
    word = "재밌었는데"
    padded = "<" + word + ">"
    grams = [padded[i:i + 3] for i in range(len(padded) - 2)]
    pieces = grams + ["<재밌었는데>"]

    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.text(0.2, 5.5, "단어:", fontsize=11, color=INK_2, va="center")
    box(ax, 1.1, 5.15, 2.3, 0.7, word, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=13)
    ax.text(3.7, 5.62, "앞뒤에 경계 표시 < > 를 붙이고 세 글자씩 자르기", fontsize=10.5, color=INK, va="center")
    ax.text(3.7, 5.17, "그림에는 3글자 조각만 그렸지만 실제로는 여러 길이를 함께 씁니다(영어 기본값 3~6글자, 이 장의 실습 2~4글자).",
            fontsize=9, color=INK_2, va="center")
    n = len(pieces)
    xs = np.linspace(0.9, 11.1, n)
    for i, (x, g) in enumerate(zip(xs, pieces)):
        whole = i == n - 1
        bw = 1.75 if whole else 1.25
        box(ax, x - bw / 2, 3.6, bw, 0.65, g, fc="white", ec=DATA_COLOR if not whole else INK_2,
            color=INK, fs=10.5)
        for j in range(4):
            ax.add_patch(Rectangle((x - 0.6 + j * 0.3, 2.45), 0.28, 0.38, fc=DATA_LIGHT, ec="white"))
        arrow(ax, (x, 3.58), (x, 2.86), color=INK_2, lw=1.1)
        arrow(ax, (x, 2.42), (6.0, 1.33), color=DATA_LIGHT, lw=1.0, ms=8)
    ax.text(xs[-1], 4.45, "단어 전체도\n조각 하나로", ha="center", linespacing=1.3, fontsize=9, color=INK_2)
    for j in range(4):
        ax.add_patch(Rectangle((5.4 + j * 0.3, 0.85), 0.28, 0.45, fc=DATA_COLOR, ec="white"))
    ax.text(5.15, 1.07, "모두 더하기 →", ha="right", va="center", fontsize=10.5, color=INK)
    ax.text(6.75, 1.07, "'재밌었는데'의 벡터", ha="left", va="center", fontsize=10.5, color=DATA_COLOR, weight="bold")
    ax.text(0.2, 0.25, "처음 보는 '재밌었는데요'도 '<재밌', '재밌었', '밌었는', '었는데' 같은 조각을 이미 알고 있으므로 벡터를 만들 수 있습니다.",
            fontsize=10, color=INK, va="center")
    save(fig, "fig08_fasttext.png")


if __name__ == "__main__":
    fig02_onehot_vs_dense()
    fig03_embedding_lookup()
    fig04_nnlm()
    fig05_skipgram_window()
    fig06_negative_sampling()
    fig08_fasttext()
