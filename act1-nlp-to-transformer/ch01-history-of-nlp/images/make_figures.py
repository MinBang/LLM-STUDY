"""1.1 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch01-history-of-nlp/images/make_figures.py

NSMC로 학습한 결과 그림(fig04~fig07)은 노트북 01_build_ngram_lm.ipynb가 그립니다.
fig01의 확률은 노트북 4절에서 센 값입니다('내 인생' 다음 단어, 맥락 218번).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from fractions import Fraction
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL, MASK_FILL = "#efefef", "#d9d9d9"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"  # 이 장에서는 '문제가 되는 곳'을 가리키는 강조색
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

# README 5절의 장난감 말뭉치
TOY = ["나는 사과를 먹었다", "나는 밥을 먹었다", "그녀는 사과를 먹었다", "나는 사과를 했다"]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def fig01_autocomplete():
    fig = plt.figure(figsize=(10, 4.2))
    # 왼쪽: 스마트폰 자동 완성
    ax = fig.add_axes([0.0, 0.0, 0.36, 1.0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1.2, 0.4), 7.6, 11.2, boxstyle="round,pad=0,rounding_size=0.9",
                                fc="white", ec=INK_2, lw=1.6))
    ax.add_patch(FancyBboxPatch((1.9, 6.6), 6.2, 1.3, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=NEUTRAL_FILL, ec="none"))
    ax.text(2.3, 7.25, "내 인생 |", va="center", fontsize=13, color=INK)
    chips = ["최고의", "최악의", "베스트"]
    for i, word in enumerate(chips):
        x = 1.9 + i * 2.1
        ax.add_patch(FancyBboxPatch((x, 4.6), 1.95, 1.2, boxstyle="round,pad=0,rounding_size=0.25",
                                    fc=DATA_COLOR if i == 0 else "white", ec=DATA_COLOR, lw=1.2))
        ax.text(x + 0.975, 5.2, word, ha="center", va="center", fontsize=11,
                color="white" if i == 0 else DATA_COLOR)
    for r in range(3):
        for c in range(6):
            ax.add_patch(Rectangle((1.95 + c * 1.04, 1.2 + r * 0.95), 0.86, 0.75, fc=NEUTRAL_FILL, ec="none"))
    ax.text(5, 9.6, "다음 단어 추천", ha="center", fontsize=12, color=INK_2)

    # 오른쪽: 그 뒤에 있는 확률표
    ax2 = fig.add_axes([0.47, 0.17, 0.5, 0.68])
    words = ["최고의", "최악의", "베스트", "최대의", "그 밖의 모든 단어"]
    counts = [135, 42, 3, 3, 35]  # 노트북 4절: '내 인생' 다음 단어 횟수, 합 218
    probs = np.array(counts) / 218
    colors = [DATA_COLOR, DATA_LIGHT, DATA_LIGHT, DATA_LIGHT, MASK_FILL]
    y = np.arange(len(words))[::-1]
    ax2.barh(y, probs, color=colors, height=0.62)
    for yi, p, c in zip(y, probs, counts):
        ax2.text(p + 0.01, yi, f"{p:.3f}  ({c}/218)", va="center", fontsize=10, color=INK)
    ax2.set_yticks(y, words)
    ax2.set_xlim(0, 0.85)
    ax2.set_xlabel("P(다음 단어 | 내 인생)")
    ax2.set_title("NSMC 학습용 리뷰 약 14만 개에서 센 '내 인생' 다음 단어의 확률", loc="left")
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, "fig01_autocomplete.png")


def fig02_timeline():
    eras = [
        ("출발점", "1913~1950", NEUTRAL_FILL, INK, [
            ("1913", "마르코프, 소설 속\n모음·자음의 연쇄를 세다", "1.1"),
            ("1948", "섀넌, n-gram으로\n영어 문장을 흉내 내다", "1.1"),
            ("1950", "튜링, '기계가\n생각할 수 있는가'", "1.1"),
        ]),
        ("규칙의 시대", "1950~1980년대", NEUTRAL_FILL, INK, [
            ("1954", "조지타운-IBM 번역 실험", "1.1"),
            ("1966", "ELIZA, 규칙으로\n흉내 낸 상담사", "1.1"),
            ("1966", "ALPAC 보고서,\n연구비가 크게 줄다", "1.1"),
        ]),
        ("통계의 시대", "1990~2000년대", "#cce3fd", INK, [
            ("1990", "IBM, 번역을 확률 문제로", "1.1"),
            ("1995", "크네저-나이 스무딩", "1.1"),
            ("2007", "n-gram '대형 언어 모델'", "1.1"),
        ]),
        ("신경망의 시대", "2003~2010년대", "#6aabf1", INK, [
            ("2003", "신경망 언어 모델", "1.4"),
            ("2013", "Word2Vec", "1.4"),
            ("2014", "Seq2Seq, 어텐션", "1.7, 1.8"),
            ("2016", "구글, 신경망\n번역으로 전환", "1.7"),
        ]),
        ("트랜스포머의 시대", "2017~", "#1757ac", "white", [
            ("2017", "트랜스포머", "1.9, 1.10"),
            ("2018", "GPT, BERT", "1.11"),
            ("2022", "ChatGPT", "2.10"),
        ]),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 5)
    ax.set_ylim(-6.3, 1.1)
    ax.axis("off")
    for k, (name, years, color, tc, events) in enumerate(eras):
        ax.add_patch(FancyBboxPatch((k + 0.03, 0.0), 0.94, 0.9, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=color, ec="none"))
        ax.text(k + 0.5, 0.58, name, ha="center", va="center", fontsize=12, weight="bold", color=tc)
        ax.text(k + 0.5, 0.25, years, ha="center", va="center", fontsize=10, color=tc)
        for e, (year, text, ch) in enumerate(events):
            y = -0.55 - e * 1.45
            ax.text(k + 0.06, y, year, ha="left", va="top", fontsize=10.5, weight="bold", color=INK)
            ax.text(k + 0.06, y - 0.42, text, ha="left", va="top", fontsize=9.5, color=INK, linespacing=1.3)
            if ch:
                ax.text(k + 0.95, y, ch, ha="right", va="top", fontsize=9, color=INK_2)
    for k in range(4):
        ax.annotate("", xy=(k + 1.05, 0.45), xytext=(k + 0.95, 0.45),
                    arrowprops=dict(arrowstyle="-|>", color=INK_2, lw=1.2, mutation_scale=12))
    ax.set_title("자연어 처리의 계보: 규칙에서 통계로, 통계에서 신경망으로 (오른쪽 숫자는 다루는 장)",
                 loc="left", fontsize=12.5)
    save(fig, "fig02_timeline.png")


def toy_tables():
    rows = ["<s>", "나는", "그녀는", "사과를", "밥을", "먹었다", "했다"]
    cols = ["나는", "그녀는", "사과를", "밥을", "먹었다", "했다", "</s>"]
    C = np.zeros((len(rows), len(cols)), int)
    for s in TOY:
        w = ["<s>"] + s.split() + ["</s>"]
        for a, b in zip(w[:-1], w[1:]):
            C[rows.index(a), cols.index(b)] += 1
    return rows, cols, C


def draw_table(ax, M, labels, rows, cols, title, vmax, highlight, row_label=True):
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=vmax)
    for i in range(len(rows)):
        for j in range(len(cols)):
            zero = M[i, j] == 0
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=10,
                    color="#b3b3b3" if zero else ("white" if M[i, j] > vmax * 0.6 else INK))
    ax.set_xticks(range(len(cols)), cols, fontsize=10)
    ax.set_yticks(range(len(rows)), rows, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_xlabel("다음 단어", labelpad=8)
    ax.xaxis.set_label_position("top")
    if row_label:  # 세로로 돌린 한글은 읽기 어려우므로, 왼쪽 위 모서리에 가로로 적는다
        ax.text(-0.62, -0.62, "앞 단어 ↓", ha="right", va="bottom", fontsize=10, color=INK_2)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    i, j = highlight
    # 흰 격자선과 겹치지 않게 칸 안쪽으로 조금 들여서 그린다
    ax.add_patch(Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False, ec=ACCENT, lw=2.5, zorder=5))
    ax.set_title(title, loc="left", pad=34)


def fig03_count_to_prob():
    rows, cols, C = toy_tables()
    totals = C.sum(1)
    P = C / totals[:, None]
    count_labels = [[str(v) for v in r] for r in C]
    prob_labels = [[("0" if v == 0 else str(Fraction(int(c), int(t)))) for v, c in zip(pr, cr)]
                   for pr, cr, t in zip(P, C, totals)]
    hl = (rows.index("그녀는"), cols.index("밥을"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"wspace": 0.55})
    draw_table(a1, C, count_labels, rows, cols, "① 바이그램 횟수 C(앞 단어, 다음 단어)", C.max() * 1.6, hl)
    for i, t in enumerate(totals):
        a1.text(len(cols) - 0.1, i, f"합 {t}", va="center", fontsize=10, color=INK_2)
    draw_table(a2, P, prob_labels, rows, cols, "② 확률 P(다음 단어 | 앞 단어)", 1.6, hl, row_label=False)
    fig.add_artist(FancyArrowPatch((0.475, 0.47), (0.535, 0.47), transform=fig.transFigure,
                                   arrowstyle="-|>", mutation_scale=18, color=INK_2, lw=1.5))
    fig.text(0.505, 0.5, "행마다\n합으로 나누기", ha="center", va="bottom", fontsize=10, color=INK_2)
    fig.text(0.5, 0.0, "주황 칸: '그녀는 밥을'은 말뭉치에 없어서 확률이 0이 됩니다. "
             "이 칸 하나 때문에 '그녀는 밥을 먹었다' 전체의 확률이 0입니다.",
             ha="center", fontsize=10.5, color=INK)
    save(fig, "fig03_count_to_prob.png")


def fig08_window():
    words = ["철수는", "영희에게", "사과를", "건넸다", "그녀는", "그것을", "맛있게"]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(-0.6, len(words) - 0.2)
    ax.set_ylim(-1.9, 2.3)
    ax.axis("off")
    w = 0.86
    for i, word in enumerate(words):
        target = i == len(words) - 1
        fc = DATA_COLOR if target else ("white" if i < 4 else NEUTRAL_FILL)
        ax.add_patch(FancyBboxPatch((i - w / 2, -0.3), w, 0.6, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=fc, ec=DATA_COLOR if target else INK_2, lw=1.4))
        ax.text(i, 0, "?" if target else word, ha="center", va="center", fontsize=12,
                color="white" if target else INK, weight="bold" if target else None)
    ax.text(len(words) - 1, -0.55, "맞힐 단어\n(정답: 맛있게)", ha="center", va="top", fontsize=10, color=DATA_COLOR,
            linespacing=1.4)
    # 창 표시
    for (a, b, y, label) in [(5, 5, -0.55, "바이그램이 보는 범위"), (4, 5, -1.3, "트라이그램이 보는 범위")]:
        ax.plot([a - w / 2, a - w / 2, b + w / 2, b + w / 2], [y + 0.12, y, y, y + 0.12], color=INK_2, lw=1.3)
        ax.text(a - w / 2 - 0.08, y, label, ha="right", va="center", fontsize=10, color=INK_2)
    # 필요한 정보로 가는 화살표
    ax.add_patch(FancyArrowPatch((6, 0.32), (2, 0.32), connectionstyle="arc3,rad=0.32",
                                 arrowstyle="-|>", mutation_scale=16, color=ACCENT, lw=1.8, ls="--"))
    ax.text(4, 1.55, "'그것'이 먹을 수 있는 사과라는 정보는 네 칸 앞에 있다 → 창 밖",
            ha="center", va="bottom", fontsize=11, color=ACCENT)
    save(fig, "fig08_ngram_window.png")


if __name__ == "__main__":
    fig01_autocomplete()
    fig02_timeline()
    fig03_count_to_prob()
    fig08_window()
