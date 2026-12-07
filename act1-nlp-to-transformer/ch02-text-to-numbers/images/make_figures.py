"""1.2 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서, `pip install -e .`을 한 뒤):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch02-text-to-numbers/images/make_figures.py

fig01, fig02의 토큰과 번호는 01 노트북에서 만든 BPE(llmstudy.tokenizer.nsmc_bpe, 병합 8,000개)로 자른 결과입니다.
처음 실행하면 NSMC를 내려받고 BPE를 학습하므로 1분 남짓 걸립니다.
NSMC로 계산한 결과 그림(fig04, fig05)은 노트북 01, 02가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import math
from collections import Counter
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from llmstudy.tokenizer import WORD_START, nsmc_bpe, train_bpe

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"  # '문제가 되는 곳'을 가리키는 강조색(STYLE_GUIDE 6절)
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],  # 나눔고딕에 없는 단어 시작 표시 '▁'는 DejaVu Sans로 그린다
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
})

SENTENCE_A1 = "철수는 영희에게 사과를 건넸다"
SENTENCE_A2 = "그녀는 그것을 맛있게 먹었다"
# README 3절의 장난감 말뭉치 {단어: 횟수}
TOY_WORDS = {"먹었다": 5, "먹었고": 2, "먹고": 4, "잡았다": 3, "잡고": 2, "놀았다": 2}
# README 6절의 네 문서
DOCS = ["연기 정말 최고", "스토리 정말 최악", "연기 최고 배우 최고", "정말 정말 지루"]


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def lego(ax, x, y, w, h, text, fc, tc, ec=None, ls="-", studs=True):
    """레고 블록 하나: 둥근 사각형 + 위쪽 돌기."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec or fc, lw=1.6, ls=ls))
    if studs:
        n = max(1, int(round(w / 0.45)))
        for k in range(n):
            cx = x + w * (k + 0.5) / n
            ax.add_patch(Rectangle((cx - 0.09, y + h), 0.18, 0.08, fc=fc, ec=ec or fc, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=11, color=tc)


def fig01_lego():
    bpe = nsmc_bpe()
    words = SENTENCE_A1.split()
    subwords = bpe.tokenize(SENTENCE_A1)
    chars = [c for c in SENTENCE_A1 if c != " "]
    unknown_in_11 = {"철수는", "영희에게", "건넸다"}  # 1.1의 n-gram 어휘집에 없던 단어

    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(-3.2, 13.6)
    ax.set_ylim(-0.3, 4.6)
    ax.axis("off")
    unit = 0.72  # 글자 한 개의 폭
    gap = 0.1
    rows = [
        (3.4, "단어(어절) 단위", f"{len(words)}개", words, DATA_LIGHT, INK),
        (1.9, "서브워드 단위(BPE)", f"{len(subwords)}개", subwords, DATA_COLOR, "white"),
        (0.4, "글자 단위", f"{len(chars)}개", chars, DATA_LIGHT, INK),
    ]
    for y, label, count, pieces, fc, tc in rows:
        ax.text(-3.1, y + 0.3, label, ha="left", va="center", fontsize=12, color=INK, weight="bold")
        ax.text(-3.1, y - 0.12, f"블록 {count}", ha="left", va="center", fontsize=10, color=INK_2)
        x = 0.0
        for p in pieces:
            shown = p.replace(WORD_START, "")
            w = unit * max(len(shown), 1) - gap
            if p.startswith(WORD_START) and x > 0:
                x += 0.25  # 단어가 새로 시작하는 곳은 조금 띄운다
            is_unknown = label.startswith("단어") and p in unknown_in_11
            lego(ax, x, y, w, 0.6, shown, "white" if is_unknown else fc, ACCENT if is_unknown else tc,
                 ec=ACCENT if is_unknown else None, ls="--" if is_unknown else "-")
            x += w + gap
        if label.startswith("단어"):
            ax.text(x + 0.2, y + 0.3, "점선 블록은 1.1의 어휘집에 없던 모양\n→ 처음 보는 모양은 만들 수 없다",
                    ha="left", va="center", fontsize=10, color=ACCENT, linespacing=1.4)
        elif label.startswith("서브"):
            ax.text(x + 0.2, y + 0.3, "자주 쓰는 조각은 크게, 드문 말은 작은 조각으로\n→ 처음 보는 단어도 조립할 수 있다",
                    ha="left", va="center", fontsize=10, color=DATA_COLOR, linespacing=1.4)
        else:
            ax.text(x + 0.2, y + 0.3, "무엇이든 만들 수 있지만\n→ 조립이 한없이 길어진다",
                    ha="left", va="center", fontsize=10, color=INK_2, linespacing=1.4)
    save(fig, "fig01_lego.png")


def fig02_pipeline():
    bpe = nsmc_bpe()
    tokens = bpe.tokenize(SENTENCE_A2)
    ids = bpe.encode(SENTENCE_A2)
    V = len(bpe)

    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(-0.2, 12.4)
    ax.set_ylim(-4.2, 2.3)
    ax.axis("off")
    stage_y = [1.75, 0.75, -0.25]
    labels = ["① 문장", "② 토큰", "③ 번호(정수 인코딩)", "④ 원-핫 벡터"]
    for y, lab in zip(stage_y + [-1.6], labels):
        ax.text(-0.1, y, lab, ha="left", va="center", fontsize=11.5, color=INK, weight="bold")

    x0, cw = 2.8, 1.25
    # ① 문장
    ax.add_patch(FancyBboxPatch((x0, stage_y[0] - 0.28), cw * len(tokens) - 0.1, 0.56,
                                boxstyle="round,pad=0,rounding_size=0.08", fc=NEUTRAL_FILL, ec=INK_2, lw=1.2))
    ax.text(x0 + (cw * len(tokens) - 0.1) / 2, stage_y[0], SENTENCE_A2, ha="center", va="center", fontsize=12.5, color=INK)
    for i, (tok, idx) in enumerate(zip(tokens, ids)):
        cx = x0 + i * cw + (cw - 0.1) / 2
        # ② 토큰
        ax.add_patch(FancyBboxPatch((cx - 0.55, stage_y[1] - 0.25), 1.1, 0.5,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc=DATA_LIGHT, ec="none"))
        ax.text(cx, stage_y[1], tok, ha="center", va="center", fontsize=11.5, color=INK)
        # ③ 번호
        ax.add_patch(FancyBboxPatch((cx - 0.55, stage_y[2] - 0.25), 1.1, 0.5,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=DATA_COLOR, lw=1.4))
        ax.text(cx, stage_y[2], f"{idx:,}", ha="center", va="center", fontsize=11.5, color=DATA_COLOR)
        for ya, yb in [(stage_y[0] - 0.3, stage_y[1] + 0.27), (stage_y[1] - 0.27, stage_y[2] + 0.27),
                       (stage_y[2] - 0.27, -0.72)]:
            ax.add_patch(FancyArrowPatch((cx, ya), (cx, yb), arrowstyle="-|>", mutation_scale=10, color=INK_2, lw=1))
        # ④ 원-핫 벡터: 세로 막대, 자기 번호 자리만 칠한다
        top, bottom = -0.75, -3.6
        ax.add_patch(Rectangle((cx - 0.17, bottom), 0.34, top - bottom, fc="white", ec=INK_2, lw=1))
        pos = top - (idx / V) * (top - bottom)
        ax.add_patch(Rectangle((cx - 0.17, pos - 0.05), 0.34, 0.1, fc=DATA_COLOR, ec="none"))
    ax.text(x0 + cw * len(tokens) + 0.1, -2.2,
            f"길이 {V:,}인 벡터에서\n자기 번호 자리만 1,\n나머지는 모두 0",
            ha="left", va="center", fontsize=10.5, color=INK_2, linespacing=1.4)
    first = x0 + (cw - 0.1) / 2 - 0.25
    ax.text(first, -0.75, "0번 자리", ha="right", va="center", fontsize=9, color=INK_2)
    ax.text(first, -3.6, f"{V - 1:,}번 자리", ha="right", va="center", fontsize=9, color=INK_2)
    save(fig, "fig02_pipeline.png")


def toy_merge_trace():
    """장난감 말뭉치에서 병합 규칙을 배우고, 단계마다 단어가 어떻게 잘려 있는지 돌려준다."""
    merges = train_bpe(TOY_WORDS, 6)
    words = [[WORD_START] + list(w) for w in TOY_WORDS]
    trace = [([list(w) for w in words], None, None)]
    for a, b in merges:
        count = 0
        new_words = []
        for w, f in zip(words, TOY_WORDS.values()):
            out, j = [], 0
            while j < len(w):
                if j < len(w) - 1 and w[j] == a and w[j + 1] == b:
                    out.append(a + b)
                    count += f
                    j += 2
                else:
                    out.append(w[j])
                    j += 1
            new_words.append(out)
        words = new_words
        trace.append(([list(w) for w in words], (a, b), count))
    return trace


def fig03_bpe_toy():
    trace = toy_merge_trace()
    names = list(TOY_WORDS)
    fig, ax = plt.subplots(figsize=(13, 6.2))
    n_rows = len(trace)
    ax.set_xlim(-4.3, 6 * 2.05)
    ax.set_ylim(-n_rows - 0.35, 1.5)
    ax.axis("off")
    for k, name in enumerate(names):
        ax.text(k * 2.05 + 0.9, 1.05, f"{name} ×{TOY_WORDS[name]}", ha="center", va="center",
                fontsize=11.5, color=INK, weight="bold")
    for r, (words, pair, count) in enumerate(trace):
        y = -r
        if pair is None:
            ax.text(-4.2, y, "시작: 글자로 쪼개기", ha="left", va="center", fontsize=11, color=INK)
        else:
            a, b = pair
            ax.text(-4.2, y, f"병합 {r}: {a} + {b} → {a + b}", ha="left", va="center", fontsize=11, color=INK)
            ax.text(-4.2, y - 0.32, f"{count}번 붙어 나옴", ha="left", va="center", fontsize=9.5, color=INK_2)
        for k, w in enumerate(words):
            x = k * 2.05
            total = sum(len(p) for p in w)
            scale = 1.8 / max(total, 4)
            for p in w:
                pw = len(p) * scale
                new = pair is not None and p == pair[0] + pair[1]
                ax.add_patch(FancyBboxPatch((x + 0.02, y - 0.25), pw - 0.04, 0.5,
                                            boxstyle="round,pad=0,rounding_size=0.05",
                                            fc=DATA_COLOR if new else (DATA_LIGHT if len(p) > 1 else NEUTRAL_FILL),
                                            ec="none"))
                ax.text(x + pw / 2, y, p, ha="center", va="center", fontsize=10.5,
                        color="white" if new else INK)
                x += pw
    ax.text(-4.2, -n_rows - 0.15, "진한 칸: 이번 단계에서 새로 생긴 조각 · 연한 칸: 앞 단계에서 합쳐진 조각 · 회색 칸: 아직 글자 하나",
            ha="left", va="center", fontsize=10, color=INK_2)
    save(fig, "fig03_bpe_toy.png")


def fig06_onehot():
    fig = plt.figure(figsize=(11, 4.8))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    vecs = {"영화": (1, 0, 0), "드라마": (0, 1, 0), "ㅋㅋ": (0, 0, 1)}
    ax.set_axis_off()
    for v in vecs.values():  # 회색 축
        ax.plot(*zip((0, 0, 0), np.array(v) * 1.06), color="#b3b3b3", lw=1)
    for i, j in [(0, 1), (1, 2), (0, 2)]:  # 원점의 직각 표시
        e_i, e_j = np.eye(3)[i] * 0.12, np.eye(3)[j] * 0.12
        ax.plot(*zip(e_i, e_i + e_j, e_j), color=INK_2, lw=1)
    for name, v in vecs.items():
        ax.quiver(0, 0, 0, *v, color=DATA_COLOR, arrow_length_ratio=0.12, lw=2.4)
        ax.text(*(np.array(v) * 1.24), name, fontsize=13, color=INK, ha="center", va="center")
    tips = list(vecs.values())
    for i in range(3):
        a, b = np.array(tips[i]), np.array(tips[(i + 1) % 3])
        ax.plot(*zip(a, b), color=ACCENT, ls="--", lw=1.4)
    ax.text(0.5, 0.5, -0.12, r"$\sqrt{2}$", color=ACCENT, fontsize=12)
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.1)
    ax.set_zlim(0, 1.1)
    ax.view_init(elev=22, azim=35)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title("어휘집이 3개뿐인 세상의 원-핫 벡터", loc="left", pad=18)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.axis("off")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    lines = [("영화", "[1, 0, 0]"), ("드라마", "[0, 1, 0]"), ("ㅋㅋ", "[0, 0, 1]")]
    for k, (name, vec) in enumerate(lines):  # 이름과 벡터를 따로 써서 '='의 줄을 맞춘다
        ax2.text(0.02, 0.86 - k * 0.11, name, fontsize=13, color=INK)
        ax2.text(0.20, 0.86 - k * 0.11, f"=  {vec}", fontsize=13, color=INK)
    notes = [
        "• 세 벡터는 서로 직각입니다. 어느 두 벡터의 내적도 0입니다.",
        r"• 끝점 사이의 거리(주황 점선)는 모두 $\sqrt{2}$ ≈ 1.414로 같습니다.",
        "• '영화'와 '드라마'가 '영화'와 'ㅋㅋ'보다 가깝다는 것을\n   나타낼 방법이 없습니다.",
        "• 실제 어휘집은 1만 개가 넘으므로, 1만 개가 넘는 축이\n   모두 서로 직각인 공간입니다.",
    ]
    y = 0.48
    for t in notes:  # 수식이 섞인 줄도 글머리표 모양이 같도록 '•'는 따로 그린다
        ax2.plot(0.03, y - 0.024, "o", ms=3.5, color=INK, clip_on=False)
        ax2.text(0.06, y, t[2:].replace("\n   ", "\n"), fontsize=11, color=INK, va="top", linespacing=1.4)
        y -= 0.13 if "\n" not in t else 0.2
    save(fig, "fig06_onehot.png")


def tfidf_tables():
    toks = [d.split() for d in DOCS]
    terms = sorted({t for d in toks for t in d})
    tf = np.array([[d.count(t) for t in terms] for d in toks], dtype=float)
    df = (tf > 0).sum(0)
    idf = np.log(len(DOCS) / df)
    return terms, tf, idf, tf * idf


def heat(ax, M, row_labels, col_labels, title, fmt, vmax):
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "0" if v == 0 else fmt(v), ha="center", va="center", fontsize=10.5,
                    color="#b3b3b3" if v == 0 else ("white" if v > vmax * 0.55 else INK))
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(col_labels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_labels)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0)
    ax.set_title(title, loc="left", pad=28)


def fig07_tfidf():
    terms, tf, idf, w = tfidf_tables()
    rows = [f"문서{i + 1}  {d}" for i, d in enumerate(DOCS)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"wspace": 0.08})
    heat(a1, tf, rows, terms, "① BoW: 문서에 나온 횟수(tf)", lambda v: f"{v:.0f}", 2.6)
    heat(a2, w, [""] * len(rows), terms, "② TF-IDF: 횟수 × 드문 정도(idf)", lambda v: f"{v:.2f}", 1.9)
    for j, v in enumerate(idf):
        a2.text(j, len(rows) - 0.2, f"idf {v:.2f}", ha="center", va="top", fontsize=9.5,
                color=ACCENT if v < 0.5 else INK_2)
    a2.text(len(terms) - 0.5, len(rows) + 0.45,
            "'정말'은 네 문서 중 세 곳에 나와서 idf가 0.29로 낮다 → 무게가 줄어든다",
            ha="right", va="top", fontsize=10, color=ACCENT)
    save(fig, "fig07_tfidf.png")


def fig08_two_branches():
    """토크나이저 다음의 두 갈래: 언어 모델(다음 토큰의 확률)과 문서 표현(문서 하나 → 벡터 하나), 그리고 1.11에서의 만남."""
    LM, LM_SOFT = DATA_COLOR, "#e4ddfb"
    DOC, DOC_SOFT = "#00b894", "#d4f3ec"
    fig, ax = plt.subplots(figsize=(13.5, 5.0))
    ax.set_xlim(0, 14.6)
    ax.set_ylim(-0.2, 4.9)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=10.5, weight="normal", color=INK):
        ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=fs, weight=weight, color=color, linespacing=1.25)

    def arrow(p, q, color=INK_2, ls="-", rad=0.0):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.4, ls=ls,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))

    mid = 2.1
    box(0.1, mid, 0.9, 0.75, "글", NEUTRAL_FILL, INK_2, fs=12)
    box(1.45, mid, 1.45, 0.95, "토크나이저\n(1.2)", "white", INK, fs=11, weight="bold")
    box(3.35, mid, 1.45, 0.95, "토큰 번호\n(원-핫)", "white", INK_2, fs=11)
    arrow((1.0, mid), (1.45, mid))
    arrow((2.9, mid), (3.35, mid))

    lanes = [
        (3.55, LM, LM_SOFT, "언어 모델", "토큰의 줄 → 다음 토큰의 확률  ·  글 생성, 번역",
         ["1.1\nn-gram", "1.4 신경망\n언어 모델", "1.5\nRNN", "1.7\nSeq2Seq", "1.10\n트랜스포머", "2.8\nGPT"]),
        (0.65, DOC, DOC_SOFT, "문서 표현", "문서 하나 → 벡터 하나  ·  감성 분류, 검색",
         ["1.2\nBoW·TF-IDF", "1.3\n감성 분류", "1.6 LSTM의\n마지막 상태", "1.11 BERT의\n[CLS] 벡터"]),
    ]
    x0, step, w, h = 5.35, 1.55, 1.38, 0.8
    for y, ec, fc, name, desc, chips in lanes:
        ax.text(x0, y + 0.75, name, ha="left", va="bottom", fontsize=12.5, weight="bold", color=ec)
        ax.text(x0 + 1.25, y + 0.77, desc, ha="left", va="bottom", fontsize=10.5, color=INK_2)
        for i, c in enumerate(chips):
            box(x0 + i * step, y, w, h, c, fc, ec, fs=9.8)
            if i:
                arrow((x0 + i * step - (step - w), y), (x0 + i * step, y))
        arrow((4.8, mid + (0.25 if y > mid else -0.25)), (x0, y), color=ec, rad=-0.18 if y > mid else 0.18)
    # 1.11에서 두 갈래가 만난다
    tx = x0 + 4 * step + w / 2
    arrow((tx, 3.55 - h / 2), (x0 + 3 * step + w + 0.03, 0.65), color=INK_2, ls="--", rad=-0.25)
    ax.text(tx + 0.28, 2.1, "1.11에서 만난다: 잘 학습한 언어 모델의\n벡터가 가장 좋은 문서 표현이 된다",
            ha="left", va="center", fontsize=10, color=INK)
    save(fig, "fig08_two_branches.png")


if __name__ == "__main__":
    fig01_lego()
    fig02_pipeline()
    fig03_bpe_toy()
    fig06_onehot()
    fig07_tfidf()
    fig08_two_branches()
