"""1.5 README의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch05-rnn/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig02, fig04, fig07, fig12)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig03, fig05, fig06은 01 노트북, fig08~fig11은 02 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
ACCENT = "#f47230"  # '문제가 되는 곳'을 가리키는 강조색(STYLE_GUIDE 6절)
NOTE_FILL = "#f1eefd"  # 포스트잇 바탕: DATA_LIGHT를 흰색에 옅게 섞은 색
FADED = "#b3b3b3"  # 흐려진 기억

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
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def fig01_postit_reader():
    """포스트잇 한 장 독자: 단어를 하나 읽을 때마다 메모 전체를 고쳐 쓴다. 오래된 내용은 흐려진다."""
    words = ["철수는", "영희에게", "사과를", "건넸다.", "그녀는", "그것을"]
    # (글, 진하기) 진하기 0=방금 쓴 내용, 1=조금 전 내용, 2=흐려진 내용, 'q'=물음
    notes = [
        [("철수가 …", 0)],
        [("철수가", 1), ("영희에게 …", 0)],
        [("철수가 영희에게", 1), ("사과를 …", 0)],
        [("철수 → 영희", 1), ("사과를 건넴", 0)],
        [("철수→영희, 사과", 2), ("그녀는 …", 0)],
        [("…영희…사과…", 2), ("그녀가", 1), ("그것을 …", 0), ("그것 = ?", "q")],
    ]
    style = {0: (INK, "bold"), 1: (INK_2, "normal"), 2: (FADED, "normal"), "q": (ACCENT, "bold")}
    fig, ax = plt.subplots(figsize=(13, 4.7))
    ax.set_xlim(-0.2, 12.4)
    ax.set_ylim(-0.75, 4.6)
    ax.axis("off")
    gap, w = 2.1, 1.7
    for i, (word, note) in enumerate(zip(words, notes)):
        x = i * gap
        box(ax, x + 0.15, 3.65, w - 0.3, 0.6, word, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=11.5)
        arrow(ax, (x + w / 2, 3.62), (x + w / 2, 3.08), color=INK_2, lw=1.2)
        ax.text(x + w / 2 + 0.08, 3.37, "읽기", fontsize=8.5, color=INK_2, ha="left", va="center")
        box(ax, x, 0.55, w, 2.45, fc=NOTE_FILL, ec=DATA_LIGHT, lw=1.2, r=0.03)
        n = len(note)
        top = 1.78 + 0.27 * (n - 1)
        for j, (text, level) in enumerate(note):
            color, weight = style[level]
            ax.text(x + w / 2, top - 0.54 * j, text, ha="center", va="center", fontsize=10.5,
                    color=color, weight=weight)
        if i < len(words) - 1:
            arrow(ax, (x + w + 0.04, 1.78), (x + gap - 0.04, 1.78), color=DATA_COLOR, lw=1.6)
        ax.text(x + w / 2, 0.32, f"메모 {i + 1}", ha="center", fontsize=9, color=INK_2)
    ax.text(6.15, -0.42, "포스트잇은 한 장뿐입니다. 단어를 읽을 때마다 같은 규칙으로 메모 전체를 고쳐 쓰고, 오래된 내용은 흐려집니다.",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig01_postit_reader.png")


def rnn_cell(ax, x, y, w=1.1, h=0.8, label="RNN", fc=DATA_LIGHT):
    box(ax, x - w / 2, y - h / 2, w, h, label, fc=fc, ec=DATA_COLOR, color=INK, fs=11, r=0.08)


def fig02_folded_unrolled():
    """접힌 RNN(셀 하나와 고리)과 시간 축으로 펼친 RNN."""
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(-0.6, 13.6)
    ax.set_ylim(-0.4, 5.0)
    ax.axis("off")

    # 왼쪽: 접힌 모습
    cx, cy = 1.3, 2.3
    rnn_cell(ax, cx, cy)
    box(ax, cx - 0.5, 0.35, 1.0, 0.55, r"$\mathbf{x}_t$", fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=12)
    arrow(ax, (cx, 0.92), (cx, cy - 0.42))
    box(ax, cx - 0.5, 3.75, 1.0, 0.55, r"$\hat{\mathbf{y}}_t$", fc="white", ec=INK_2, fs=12)
    arrow(ax, (cx, cy + 0.42), (cx, 3.73))
    arrow(ax, (cx + 0.56, cy + 0.18), (cx + 0.56, cy - 0.18), color=DATA_COLOR, lw=1.6,
          connectionstyle="arc3,rad=-2.6")
    ax.text(cx + 1.35, cy, r"$\mathbf{h}_t$", fontsize=12, color=DATA_COLOR, va="center")
    ax.text(cx, -0.25, "접힌 모습: 셀 하나와 고리", ha="center", fontsize=10.5, color=INK)

    ax.text(3.55, cy, "펼치면", ha="center", va="center", fontsize=11, color=INK_2)
    arrow(ax, (3.05, cy - 0.3), (4.05, cy - 0.3), color=INK_2)

    # 오른쪽: 펼친 모습
    words = ["철수는", "영희에게", "사과를", "건넸다"]
    xs = [6.0 + 2.1 * i for i in range(4)]
    box(ax, 4.35, cy - 0.3, 0.7, 0.6, r"$\mathbf{h}_0$", fc="white", ec=INK_2, fs=11)
    arrow(ax, (5.07, cy), (xs[0] - 0.57, cy), color=DATA_COLOR, lw=1.6)
    for i, (x, word) in enumerate(zip(xs, words)):
        rnn_cell(ax, x, cy)
        box(ax, x - 0.65, 0.35, 1.3, 0.55, word, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=11)
        ax.text(x + 0.72, 0.62, rf"$\mathbf{{x}}_{i + 1}$", fontsize=10, color=INK_2, va="center")
        arrow(ax, (x, 0.92), (x, cy - 0.42))
        box(ax, x - 0.5, 3.75, 1.0, 0.55, rf"$\hat{{\mathbf{{y}}}}_{i + 1}$", fc="white", ec=INK_2, fs=12)
        arrow(ax, (x, cy + 0.42), (x, 3.73))
        if i < 3:
            arrow(ax, (x + 0.57, cy), (xs[i + 1] - 0.57, cy), color=DATA_COLOR, lw=1.6)
            ax.text((x + xs[i + 1]) / 2, cy + 0.2, rf"$\mathbf{{h}}_{i + 1}$", fontsize=11,
                    color=DATA_COLOR, ha="center")
        else:
            arrow(ax, (x + 0.57, cy), (x + 1.25, cy), color=DATA_COLOR, lw=1.6)
            ax.text(x + 0.95, cy + 0.2, r"$\mathbf{h}_4$", fontsize=11, color=DATA_COLOR, ha="center")
    ax.text(9.15, -0.25, r"펼친 모습: 네 칸 모두 같은 셀, 같은 가중치($W_{xh}, W_{hh}, W_{hy}$)를 씁니다",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig02_folded_unrolled.png")


def fig12_io_shapes():
    """입력과 출력의 네 가지 모양."""
    panels = [
        ("다대일", "리뷰 → 긍정/부정\n(감성 분류, 1.6)", [1, 1, 1, 1], [0, 0, 0, 1], 4),
        ("다대다 (길이가 같음)", "글자마다 다음 글자\n(언어 모델, 이 장)", [1, 1, 1, 1], [1, 1, 1, 1], 4),
        ("일대다", "그림 한 장 → 설명 문장\n(이미지 캡션, 2막)", [1, 0, 0, 0], [1, 1, 1, 1], 4),
        ("다대다 (길이가 다름)", "한국어 문장 → 영어 문장\n(번역, 1.7)", [1, 1, 1, 0, 0], [0, 0, 0, 1, 1], 5),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0), gridspec_kw={"width_ratios": [4, 4, 4, 5]})
    for ax, (title, desc, ins, outs, n) in zip(axes, panels):
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(-1.6, 3.2)
        ax.axis("off")
        for i in range(n):
            box(ax, i - 0.3, 0.85, 0.6, 0.5, fc=DATA_LIGHT, ec=DATA_COLOR, r=0.06)
            if ins[i]:
                box(ax, i - 0.22, -0.15, 0.44, 0.4, fc=NEUTRAL_FILL, ec=INK_2, r=0.05)
                arrow(ax, (i, 0.27), (i, 0.83), lw=1.1, ms=9)
            if outs[i]:
                box(ax, i - 0.22, 1.95, 0.44, 0.4, fc="white", ec=ACCENT, r=0.05)
                arrow(ax, (i, 1.37), (i, 1.93), lw=1.1, ms=9)
            if i < n - 1:
                arrow(ax, (i + 0.32, 1.1), (i + 0.68, 1.1), color=DATA_COLOR, lw=1.3, ms=9)
        ax.text((n - 1) / 2, 2.75, title, ha="center", fontsize=11.5, color=INK, weight="bold")
        ax.text((n - 1) / 2, -0.95, desc, ha="center", va="center", fontsize=10, color=INK_2)
    fig.text(0.5, -0.03, "회색 칸: 입력   보라 칸: RNN 셀(모두 같은 가중치)   주황 칸: 출력",
             ha="center", fontsize=10, color=INK_2)
    save(fig, "fig12_io_shapes.png")


def fig07_bptt_fading():
    """시간 펼침 역전파: 마지막 손실의 기울기가 과거로 갈수록 옅어진다."""
    fig, ax = plt.subplots(figsize=(13.6, 4.4))
    ax.set_xlim(-0.8, 14.2)
    ax.set_ylim(-0.9, 4.0)
    ax.axis("off")
    n = 6
    xs = [0.6 + 2.3 * i for i in range(n)]
    cy = 2.6
    factor = 0.6
    for i, x in enumerate(xs):
        rnn_cell(ax, x, cy, label=rf"$\mathbf{{h}}_{i + 1}$")
        if i < n - 1:
            arrow(ax, (x + 0.57, cy), (xs[i + 1] - 0.57, cy), color=INK_2, lw=1.3)
    box(ax, xs[-1] + 0.85, cy - 0.3, 0.9, 0.6, "손실 L", fc="white", ec=ACCENT, color=INK, fs=10.5)
    arrow(ax, (xs[-1] + 0.57, cy), (xs[-1] + 0.83, cy), color=INK_2, lw=1.3)
    ax.text(xs[0] - 0.55, cy + 0.75, "앞으로 계산 →", fontsize=10, color=INK_2)
    # 거꾸로 흐르는 기울기
    for i in range(n - 1, -1, -1):
        g = factor ** (n - 1 - i)
        x = xs[i]
        src = (xs[i + 1] - 0.1, 1.3) if i < n - 1 else (xs[-1] + 1.3, cy - 0.33)
        arrow(ax, src, (x + 0.1, 1.3) if i < n - 1 else (x + 0.35, 1.3), color=ACCENT,
              lw=0.6 + 4.5 * g, ms=8 + 8 * g, alpha=max(g, 0.18),
              connectionstyle="arc3,rad=0" if i < n - 1 else "arc3,rad=-0.3")
        ax.text(x, 0.55, f"{g:.2f}" if g < 1 else "1", ha="center", fontsize=11, color=ACCENT if g > 0.1 else FADED,
                weight="bold")
    ax.text(xs[0] - 0.55, 1.65, "← 기울기가 거꾸로", fontsize=10, color=ACCENT)
    ax.text(6.3, -0.45, "한 걸음 거슬러 갈 때마다 기울기가 0.6배가 된다면(수식 ④의 예), 다섯 걸음 앞의 칸에는 8%만 닿습니다.",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig07_bptt_fading.png")


def fig04_temperature():
    """온도에 따라 달라지는 다음 글자 확률."""
    cands = ["재", "최", "감", "별"]
    z = np.array([2.0, 1.0, 0.5, -1.0])
    temps = [0.5, 1.0, 2.0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, T in zip(axes, temps):
        p = np.exp(z / T)
        p = p / p.sum()
        ax.bar(range(4), p, color=DATA_COLOR if T == 1.0 else DATA_LIGHT, edgecolor=DATA_COLOR, width=0.6)
        for i, v in enumerate(p):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10.5, color=INK)
        ax.set_xticks(range(4), cands, fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"T = {T}", fontsize=12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("확률")
    axes[0].text(1.5, 0.93, "낮은 온도: 1등에 몰림", ha="center", fontsize=10, color=INK_2)
    axes[2].text(1.5, 0.93, "높은 온도: 고르게 퍼짐", ha="center", fontsize=10, color=INK_2)
    fig.text(0.5, -0.04, "점수(로짓) 2.0, 1.0, 0.5, -1.0을 온도 T로 나눈 뒤 소프트맥스에 넣은 결과",
             ha="center", fontsize=10, color=INK_2)
    fig.tight_layout()
    save(fig, "fig04_temperature.png")


if __name__ == "__main__":
    fig01_postit_reader()
    fig02_folded_unrolled()
    fig04_temperature()
    fig07_bptt_fading()
    fig12_io_shapes()
