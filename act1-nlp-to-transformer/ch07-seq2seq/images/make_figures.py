"""1.7 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch07-seq2seq/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig06은 01 노트북, fig07~fig09는 02 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
import math
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"
SOFT = "#f1eefd"     # DATA_LIGHT를 흰색에 옅게 섞은 바탕색
FADED = "#b3b3b3"

plt.rcParams.update({
    "font.family": ["NanumGothic", "DejaVu Sans"],
    "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False,
    "font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titlecolor": INK,
    "mathtext.fontset": "dejavusans",
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, style="-|>", ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


# ---------------------------------------------------------------------------
def fig01_three_shapes():
    """지금까지 본 두 가지 입출력 모양과 번역의 모양."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.75]})
    titles = ["문장 하나 → 답 하나\n(1.6 감성 분류)", "토큰마다 → 다음 토큰\n(1.5·1.6 언어 모델)",
              "문장 → 길이가 다른 문장\n(1.7 번역)"]
    for ax, t in zip(axes, titles):
        ax.set_xlim(-0.2, 4.4)
        ax.set_ylim(-0.75, 2.9)
        ax.axis("off")
        ax.set_title(t, fontsize=12, color=INK)

    def cells(ax, xs, y, label_in, label_out=None, out_color=DATA_COLOR, rnn_fc=SOFT):
        for i, x in enumerate(xs):
            box(ax, x - 0.33, y - 0.25, 0.66, 0.5, fc=rnn_fc, ec=DATA_COLOR, lw=1.2)
            if i:
                arrow(ax, (xs[i - 1] + 0.33, y), (x - 0.33, y), color=DATA_COLOR, lw=1.3)
            if label_in and label_in[i] is not None:
                ax.text(x, y - 0.85, label_in[i], ha="center", va="center", fontsize=10, color=INK)
                arrow(ax, (x, y - 0.65), (x, y - 0.25), color=INK_2, lw=1.0, ms=9)
            if label_out and label_out[i] is not None:
                arrow(ax, (x, y + 0.25), (x, y + 0.75), color=out_color, lw=1.0, ms=9)
                ax.text(x, y + 0.95, label_out[i], ha="center", va="center", fontsize=10, color=out_color)

    xs = [0.5, 1.6, 2.7, 3.8]
    cells(axes[0], xs, 1.2, ["배우는", "별로", "지만", "최고"], [None, None, None, "긍정"])
    cells(axes[1], xs, 1.2, ["재", "밌", "어", "요"], ["밌", "어", "요", "¶"])
    ax = axes[2]
    ax.set_xlim(-0.3, 8.0)
    enc = [0.4, 1.5, 2.6]
    dec = [4.0, 5.2, 6.4, 7.6]
    cells(ax, enc, 1.2, ["철수는", "사과를", "건넸다"], None)
    cells(ax, dec, 1.2, ["[BOS]", "cheolsu", "handed", "…"], ["cheolsu", "handed", "…", "[EOS]"],
          rnn_fc="white")
    arrow(ax, (enc[-1] + 0.33, 1.2), (dec[0] - 0.33, 1.2), color=ACCENT, lw=2.0)
    ax.text((enc[-1] + dec[0]) / 2, 1.45, "c", ha="center", fontsize=13, color=ACCENT, weight="bold")
    ax.text(1.5, 2.45, "인코더: 읽기만", ha="center", fontsize=10.5, color=DATA_COLOR)
    ax.text(5.8, 2.45, "디코더: 쓰기만", ha="center", fontsize=10.5, color=DATA_COLOR)
    ax.text(3.9, -0.62, "입력 3토큰, 출력 4토큰: 길이가 달라도 된다", ha="center", fontsize=10, color=INK_2)
    save(fig, "fig01_three_shapes.png")


# ---------------------------------------------------------------------------
def fig02_encoder_decoder():
    """인코더-디코더와 가운데의 병목: 디코더가 받는 것은 문맥 벡터 c 하나뿐이다."""
    fig, ax = plt.subplots(figsize=(14, 5.6))
    ax.set_xlim(-0.4, 14.2)
    ax.set_ylim(-1.3, 4.6)
    ax.axis("off")
    src = ["철수는", "영희에게", "사과를", "건넸다"]
    tgt_in = ["[BOS]", "cheolsu", "handed", "younghee", "an", "apple"]
    tgt_out = ["cheolsu", "handed", "younghee", "an", "apple", "[EOS]"]
    y = 1.6
    ex = [0.6 + 1.25 * i for i in range(len(src))]
    dx = [7.0 + 1.2 * i for i in range(len(tgt_in))]
    # 병 모양 바탕
    bottle = Polygon([(-0.2, -0.75), (4.85, -0.75), (5.55, 1.25), (6.15, 1.25), (6.8, -0.75), (14.0, -0.75),
                      (14.0, 3.95), (6.8, 3.95), (6.15, 1.95), (5.55, 1.95), (4.85, 3.95), (-0.2, 3.95)],
                     closed=True, fc="#fbfbfb", ec=FADED, lw=1.0, ls="--")
    ax.add_patch(bottle)
    ax.text(2.3, 4.15, "인코더: 원문을 차례로 읽는다", ha="center", fontsize=11.5, color=DATA_COLOR)
    ax.text(10.3, 4.15, "디코더: 번역문을 한 토큰씩 쓴다", ha="center", fontsize=11.5, color=DATA_COLOR)
    for i, (x, w) in enumerate(zip(ex, src)):
        box(ax, x - 0.4, y - 0.3, 0.8, 0.6, r"$\mathbf{h}_%d$" % (i + 1), fc=SOFT, ec=DATA_COLOR, fs=11)
        arrow(ax, (x, y - 1.05), (x, y - 0.3), color=INK_2, lw=1.0, ms=9)
        ax.text(x, y - 1.25, w, ha="center", va="center", fontsize=10.5, color=INK)
        if i:
            arrow(ax, (ex[i - 1] + 0.4, y), (x - 0.4, y), color=DATA_COLOR, lw=1.3)
    # 문맥 벡터
    cx = 5.85
    box(ax, cx - 0.32, y - 0.3, 0.64, 0.6, r"$\mathbf{c}$", fc=ACCENT, ec=ACCENT, color="white", fs=14, weight="bold")
    arrow(ax, (ex[-1] + 0.4, y), (cx - 0.32, y), color=DATA_COLOR, lw=1.3)
    ax.text(cx, y - 0.62, r"$= \mathbf{h}_T$", ha="center", fontsize=11, color=ACCENT)
    ax.text(cx, -1.05, "문맥 벡터 하나\n(문장이 길어도 256칸)", ha="center", va="center", fontsize=10.5, color=ACCENT)
    for i, (x, w_in, w_out) in enumerate(zip(dx, tgt_in, tgt_out)):
        box(ax, x - 0.4, y - 0.3, 0.8, 0.6, r"$\mathbf{s}_%d$" % (i + 1), fc="white", ec=DATA_COLOR, fs=11)
        arrow(ax, (x, y - 1.05), (x, y - 0.3), color=INK_2, lw=1.0, ms=9)
        ax.text(x, y - 1.25, w_in, ha="center", va="center", fontsize=9.5, color=INK_2)
        arrow(ax, (x, y + 0.3), (x, y + 1.0), color=DATA_COLOR, lw=1.0, ms=9)
        ax.text(x, y + 1.2, w_out, ha="center", va="center", fontsize=10, color=DATA_COLOR, weight="bold")
        prev = dx[i - 1] + 0.4 if i else cx + 0.32
        arrow(ax, (prev, y), (x - 0.4, y), color=DATA_COLOR if i else ACCENT, lw=1.3 if i else 1.8)
        # c를 매 시점 입력에도 넣는다(점선)
        arrow(ax, (x - 0.24, y + 0.62), (x - 0.24, y + 0.3), color=ACCENT, lw=0.9, ms=7)
    ax.plot([cx, cx, dx[-1] - 0.24], [y + 0.3, y + 0.62, y + 0.62], color=ACCENT, lw=0.9, ls=(0, (3, 2)))
    ax.text(10.3, 3.45, "점선: 매 시점의 입력에도 c를 이어 붙인다", ha="center", fontsize=10, color=ACCENT)
    ax.text(10.3, -1.05, "디코더의 입력: 바로 앞에 쓴 토큰 (처음에는 [BOS])", ha="center", va="center", fontsize=10,
            color=INK_2)
    save(fig, "fig02_encoder_decoder.png")


# ---------------------------------------------------------------------------
def fig03_teacher_forcing():
    """티처 포싱(학습)과 자기 출력 입력(번역): 3번째에서 한 번 틀렸을 때."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6))
    rows = [
        ("학습할 때 — 티처 포싱: 디코더 입력은 언제나 정답",
         ["[BOS]", "cheolsu", "handed", "younghee", "an"], ["cheolsu", "handed", "jiyoung", "an", "apple"],
         [True, True, False, True, True], [False] * 5),
        ("번역할 때 — 디코더 입력은 자기가 방금 쓴 토큰",
         ["[BOS]", "cheolsu", "handed", "jiyoung", "a"], ["cheolsu", "handed", "jiyoung", "a", "photo"],
         [True, True, False, False, False], [False, False, False, True, True]),
    ]
    for ax, (title, ins, outs, ok, from_model) in zip(axes, rows):
        ax.set_xlim(-0.3, 14.6)
        ax.set_ylim(-0.9, 1.7)
        ax.axis("off")
        ax.set_title(title, fontsize=12, loc="left", color=INK)
        xs = [1.0 + 2.2 * i for i in range(5)]
        for i, (x, w_in, w_out) in enumerate(zip(xs, ins, outs)):
            box(ax, x - 0.45, 0.05, 0.9, 0.5, "디코더", fc="white", ec=DATA_COLOR, fs=9.5)
            if i:
                arrow(ax, (xs[i - 1] + 0.45, 0.3), (x - 0.45, 0.3), color=DATA_COLOR, lw=1.1)
            in_color = ACCENT if from_model[i] else INK
            ax.text(x, -0.55, w_in, ha="center", va="center", fontsize=10.5, color=in_color,
                    weight="bold" if from_model[i] else "normal")
            arrow(ax, (x, -0.38), (x, 0.05), color=INK_2, lw=1.0, ms=9)
            arrow(ax, (x, 0.55), (x, 0.95), color=INK_2, lw=1.0, ms=9)
            out_color = DATA_COLOR if ok[i] else ACCENT
            ax.text(x, 1.15, w_out + ("" if ok[i] else "  ✗"), ha="center", va="center", fontsize=10.5,
                    color=out_color, weight="bold")
            if i < 4:
                arrow(ax, (x + 0.55, 1.05), (xs[i + 1] - 0.55, -0.45), color=FADED if ax is axes[0] else ACCENT,
                      lw=0.8, ms=8, ls=(0, (3, 2)))
    axes[0].text(10.6, 0.3, "3번째에서 틀려도\n4번째 입력은 정답 'younghee'\n→ 실수가 번지지 않는다", ha="left",
                 va="center", fontsize=10, color=INK_2)
    axes[1].text(10.6, 0.3, "틀린 'jiyoung'이 그대로\n다음 입력이 된다\n→ 실수가 뒤로 번진다", ha="left",
                 va="center", fontsize=10, color=ACCENT)
    save(fig, "fig03_teacher_forcing.png")


# ---------------------------------------------------------------------------
def fig04_beam_search():
    """그리디 디코딩과 빔 서치(빔 2). 확률은 설명을 위해 지어낸 값."""
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.set_xlim(-0.5, 13.2)
    ax.set_ylim(-0.6, 6.2)
    ax.axis("off")
    # 노드: (x, y, 토큰, 이 단계의 확률, 누적 확률, 남는가, 그리디 길인가)
    X = [0.4, 3.0, 5.9, 8.8, 11.6]
    nodes = {
        "root": (X[0], 3.0, "[BOS]", None),
        "a": (X[1], 4.2, "cheolsu", 0.9), "b": (X[1], 1.6, "younghee", 0.1),
        "aa": (X[2], 5.1, "handed", 0.45), "ab": (X[2], 3.0, "apologized", 0.40),
        "aaa": (X[3], 5.6, "younghee", 0.5), "aab": (X[3], 4.6, "an", 0.3),
        "aba": (X[3], 3.0, "to", 0.95), "abb": (X[3], 2.0, "for", 0.03),
        "aaaa": (X[4], 5.6, "an", 0.6), "abaa": (X[4], 3.0, "younghee", 0.9),
    }
    edges = [("root", "a"), ("root", "b"), ("a", "aa"), ("a", "ab"), ("aa", "aaa"), ("aa", "aab"),
             ("ab", "aba"), ("ab", "abb"), ("aaa", "aaaa"), ("aba", "abaa")]
    parent = {c: p for p, c in edges}

    def cum(k):
        p = 1.0
        while k != "root":
            p *= nodes[k][3]
            k = parent[k]
        return p

    kept = {"a", "b", "aa", "ab", "aaa", "aba", "aaaa", "abaa"}
    greedy = {"a", "aa", "aaa", "aaaa"}
    for p, c in edges:
        x0, y0 = nodes[p][0], nodes[p][1]
        x1, y1 = nodes[c][0], nodes[c][1]
        color = ACCENT if c in greedy else (DATA_COLOR if c in kept else FADED)
        lw = 2.2 if c in greedy or c in {"ab", "aba", "abaa"} else 1.0
        arrow(ax, (x0 + 0.75, y0), (x1 - 0.85, y1), color=color, lw=lw, ms=10)
        ax.text((x0 + x1) / 2 + 0.05, (y0 + y1) / 2 + 0.05, f"{nodes[c][3]:.2f}".rstrip("0").rstrip("."),
                fontsize=9.5, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=1.5))
    for k, (x, y, tok, p) in nodes.items():
        if k == "root":
            box(ax, x - 0.5, y - 0.25, 1.0, 0.5, tok, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=10)
            continue
        fc = "white" if k in kept else NEUTRAL_FILL
        ec = ACCENT if k in greedy else (DATA_COLOR if k in kept else FADED)
        box(ax, x - 0.85, y - 0.25, 1.7, 0.5, tok, fc=fc, ec=ec, color=INK if k in kept else FADED, fs=10)
        ax.text(x, y - 0.42, f"누적 {cum(k):.3f}", ha="center", va="top", fontsize=8.5,
                color=INK_2 if k in kept else FADED)
    ax.text(X[4] + 0.95, 5.6, "그리디\n0.122", fontsize=10, color=ACCENT, va="center")
    ax.text(X[4] + 0.95, 3.0, "빔 서치\n0.308", fontsize=10, color=DATA_COLOR, va="center", weight="bold")
    ax.text(-0.4, 0.55, "그리디(주황): 매 걸음 1등만 따라간다. 2걸음째 handed(0.45)가 apologized(0.40)보다 조금 높아 그쪽으로 갔다.",
            fontsize=10, color=ACCENT)
    ax.text(-0.4, 0.05, "빔 서치(보라, 빔 2): 매 걸음 누적 확률 상위 2개를 남긴다. 2등이던 apologized가 살아남아, 끝까지 가면 누적 확률이 더 높은 문장이 된다.",
            fontsize=10, color=DATA_COLOR)
    ax.text(-0.4, -0.45, "회색: 버려진 후보(younghee 뒤의 후보는 생략). 확률은 설명을 위해 지어낸 값이고, 원문은 '철수는 영희에게 사과를 했다'.",
            fontsize=9.5, color=INK_2)
    save(fig, "fig04_beam_search.png")


# ---------------------------------------------------------------------------
def fig05_bleu():
    """BLEU 계산 예: 겹치는 n-gram을 표시."""
    ref = "minsu ate an apple in the park yesterday".split()
    hyp = "minsu ate a apple in the park".split()
    fig, ax = plt.subplots(figsize=(13, 6.0))
    ax.set_xlim(-0.2, 13)
    ax.set_ylim(-1.4, 6.3)
    ax.axis("off")
    ax.text(0, 5.9, "정답:", fontsize=11, color=INK_2, va="center")
    ax.text(0, 5.35, "번역:", fontsize=11, color=INK_2, va="center")
    w = 1.25
    for i, t in enumerate(ref):
        box(ax, 1.0 + w * i, 5.68, w - 0.1, 0.42, t, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=10)
    for i, t in enumerate(hyp):
        box(ax, 1.0 + w * i, 5.13, w - 0.1, 0.42, t, fc="white", ec=INK_2, fs=10)
    precisions = []
    y = 4.55
    for n in range(1, 5):
        ref_counts = {}
        for i in range(len(ref) - n + 1):
            g = tuple(ref[i:i + n])
            ref_counts[g] = ref_counts.get(g, 0) + 1
        hits = 0
        grams = [tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1)]
        used = {}
        rows = max(n, 2)                       # 겹치지 않게 n줄로 엇갈려 그립니다
        ax.text(0, y - 0.1 * (rows - 1), f"{n}-gram", fontsize=10.5, color=INK, va="center")
        for i, g in enumerate(grams):
            ok = used.get(g, 0) < ref_counts.get(g, 0)
            used[g] = used.get(g, 0) + 1
            hits += ok
            x0 = 1.0 + w * i
            box(ax, x0 + 0.04, y - 0.08 - 0.21 * (i % rows), w * n - 0.18, 0.16, "",
                fc=DATA_LIGHT if ok else "white", ec=DATA_COLOR if ok else FADED, lw=0.9, r=0.04)
        p = hits / len(grams)
        precisions.append(p)
        ax.text(10.3, y - 0.1 * (rows - 1), f"p{n} = {hits}/{len(grams)} = {p:.3f}", fontsize=11, color=DATA_COLOR,
                va="center")
        y -= 0.21 * rows + 0.45
    gm = math.exp(sum(math.log(p) for p in precisions) / 4)
    bp = math.exp(1 - len(ref) / len(hyp))
    ax.text(0, -0.55, f"기하평균 (p1 × p2 × p3 × p4)^(1/4) = {gm:.3f}      간결성 벌점 BP = exp(1 − 8/7) = {bp:.3f}"
                      f"      BLEU = {bp:.3f} × {gm:.3f} = {bp * gm:.3f} → {100 * bp * gm:.1f}점",
            fontsize=11, color=INK)
    ax.text(0, -1.1, "보라색: 정답에도 있는 n-gram. 'an'을 'a'로 쓴 실수 하나가 그 단어를 지나는 2·3·4-gram을 모두 깨뜨린다.",
            fontsize=10, color=INK_2)
    save(fig, "fig05_bleu.png")


if __name__ == "__main__":
    fig01_three_shapes()
    fig02_encoder_decoder()
    fig03_teacher_forcing()
    fig04_beam_search()
    fig05_bleu()
