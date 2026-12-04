"""1.6 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch06-lstm-gru/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig02, fig06, fig10, fig11)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig03~fig05는 01 노트북, fig07~fig09는 02 노트북, fig12는 03 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
PAD_FILL = "#d9d9d9"  # 가린 자리(마스크, 패딩)
DATA_COLOR, DATA_LIGHT = "#6a4ce2", "#b9acf2"
BELT_FILL = "#f1eefd"  # 셀 상태(벨트) 바탕: DATA_LIGHT를 흰색에 옅게 섞은 색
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


def line(ax, xs, ys, color=INK_2, lw=1.4, **kw):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", **kw)


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def op(ax, x, y, sym, r=0.2, ec=DATA_COLOR, fs=13):
    """원 안에 연산 기호(×, +)를 그립니다."""
    ax.add_patch(Circle((x, y), r, fc="white", ec=ec, lw=1.6, zorder=4))
    ax.text(x, y - 0.01, sym, ha="center", va="center", fontsize=fs, color=ec, zorder=5, weight="bold")


# ---------------------------------------------------------------------------
def fig01_conveyor_belt():
    """컨베이어 벨트와 세 문지기: 물건(정보)은 벨트를 타고 그대로 흘러가고, 문지기가 내리고·올리고·꺼내 보인다."""
    words = ["철수는", "영희에게", "사과를", "건넸다.", "그녀는", "그것을"]
    # 각 구간(단어를 읽은 뒤) 벨트 위의 물건
    belt_items = [["철수(주어)"], ["철수(주어)", "영희"], ["철수(주어)", "영희", "사과"],
                  ["철수(주어)", "영희", "사과"], ["영희(주어)", "사과"], ["영희(주어)", "사과"]]
    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    ax.set_xlim(-0.6, 13.3)
    ax.set_ylim(-0.7, 5.3)
    ax.axis("off")
    xs = [0.9 + 2.1 * i for i in range(len(words))]
    by, bh = 1.45, 0.55  # 벨트 아래쪽 y, 높이
    box(ax, -0.4, by, 13.4, bh, fc=BELT_FILL, ec=DATA_COLOR, lw=1.6, r=0.25)
    for k in range(26):
        ax.text(-0.1 + 0.52 * k, by + bh / 2, "›", ha="center", va="center", fontsize=13, color=DATA_LIGHT)
    ax.text(-0.4, by - 0.32, "셀 상태 = 컨베이어 벨트 (왼쪽에서 오른쪽으로 흐름)", fontsize=10.5, color=DATA_COLOR,
            va="top")
    for i, (x, w) in enumerate(zip(xs, words)):
        box(ax, x - 0.62, -0.55, 1.24, 0.5, w, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, fs=11.5)
        # 벨트 위 물건: 이 단어를 읽은 직후 구간에 놓인다
        items = belt_items[i]
        for j, it in enumerate(items):
            box(ax, x + 0.08, by + bh + 0.05 + 0.42 * j, 1.55, 0.36, it, fc="white", ec=DATA_COLOR, fs=9.5, r=0.05)
    # 문지기의 동작
    def note(x, y, text, color=INK):
        ax.text(x, y, text, ha="center", va="bottom", fontsize=10, color=color, linespacing=1.35)
    note(xs[0] + 0.85, 3.65, "입력 문지기:\n'철수'를 올림")
    arrow(ax, (xs[0] + 0.85, 3.6), (xs[0] + 0.85, by + bh + 0.45), color=INK_2)
    note(xs[2] + 0.85, 4.15, "입력 문지기:\n'사과'를 올림")
    arrow(ax, (xs[2] + 0.85, 4.1), (xs[2] + 0.85, by + bh + 0.05 + 0.42 * 2 + 0.38), color=INK_2)
    # 망각: '그녀는'을 읽을 때 옛 주어 '철수(주어)'를 내림
    xf = xs[4]
    top = by + bh + 0.05 + 0.42 * len(belt_items[4])        # 이 구간 물건 더미의 윗면
    box(ax, xf + 0.08, top + 0.35, 1.55, 0.36, "철수(주어)", fc="white", ec=FADED, color=FADED, fs=9.5, r=0.05)
    arrow(ax, (xf + 0.85, top - 0.02), (xf + 0.85, top + 0.33), color=FADED)
    note(xf + 0.85, top + 0.8, "망각 문지기:\n새 주어가 나오자\n옛 주어를 내림", color=INK_2)
    # 출력: 그것을에서 '사과'를 꺼내 보임
    xo = xs[5]
    box(ax, xo - 0.2, 3.9, 2.0, 0.55, "그것 = 사과", fc="white", ec=DATA_COLOR, color=DATA_COLOR, fs=11, weight="bold")
    arrow(ax, (xo + 0.85, by + bh + 0.05 + 0.42 + 0.38), (xo + 0.8, 3.88), color=DATA_COLOR, lw=1.6)
    note(xo + 0.8, 4.5, "출력 문지기: 필요한 물건을\n꺼내 보여 줌(은닉 상태)", color=DATA_COLOR)
    save(fig, "fig01_conveyor_belt.png")


# ---------------------------------------------------------------------------
def fig02_lstm_cell():
    """LSTM 셀의 내부. 위쪽 굵은 선이 셀 상태(벨트)이고, 곱하기 한 번과 더하기 한 번만 거쳐 흐른다."""
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    ax.set_xlim(-0.6, 12.4)
    ax.set_ylim(-0.7, 5.4)
    ax.axis("off")
    box(ax, 0.9, 0.35, 10.0, 4.35, fc="#fbfbfb", ec=FADED, lw=1.0, r=0.2)
    yb, yg, yh = 3.95, 2.0, 0.9   # 벨트, 게이트 줄, 아래 은닉 상태 줄
    xf, xi, xg, xo, xadd, xout = 2.6, 4.3, 6.0, 8.0, 5.15, 9.6
    # 셀 상태 벨트
    line(ax, [-0.3, xf - 0.2], [yb, yb], color=DATA_COLOR, lw=3.2)
    line(ax, [xf + 0.2, xadd - 0.2], [yb, yb], color=DATA_COLOR, lw=3.2)
    arrow(ax, (xadd + 0.2, yb), (11.9, yb), color=DATA_COLOR, lw=3.2, ms=16)
    ax.text(-0.3, yb + 0.25, r"$\mathbf{c}_{t-1}$", fontsize=13, color=DATA_COLOR)
    ax.text(11.9, yb + 0.25, r"$\mathbf{c}_t$", fontsize=13, color=DATA_COLOR, ha="right")
    ax.text(7.4, yb + 0.3, "셀 상태(벨트): 곱하기 한 번, 더하기 한 번만 거친다", fontsize=10.5, color=DATA_COLOR,
            ha="center")
    op(ax, xf, yb, "×")
    op(ax, xadd, yb, "+")
    # 아래 입력 줄: h_{t-1}와 x_t
    line(ax, [-0.3, xo], [yh, yh], color=INK_2, lw=1.6)
    ax.text(-0.3, yh + 0.18, r"$\mathbf{h}_{t-1}$", fontsize=13, color=INK)
    arrow(ax, (1.6, -0.55), (1.6, yh), color=INK_2, lw=1.6)
    ax.text(1.75, -0.5, r"$\mathbf{x}_t$", fontsize=13, color=INK)
    ax.text(1.72, yh - 0.12, "이어 붙임", fontsize=9, color=INK_2, ha="left", va="top")
    # 게이트 네 개: 이름은 상자 아래, 들어오는 화살표 오른쪽에
    gates = [(xf, r"$\sigma$", "망각 게이트 f", "얼마나 남길까"),
             (xi, r"$\sigma$", "입력 게이트 i", "얼마나 적을까"),
             (xg, r"$\tanh$", "후보 " + r"$\tilde{\mathbf{c}}$", "무엇을 적을까"),
             (xo, r"$\sigma$", "출력 게이트 o", "얼마나 꺼낼까")]
    for x, sym, name, role in gates:
        arrow(ax, (x, yh), (x, yg - 0.3), color=INK_2, lw=1.2)
        box(ax, x - 0.42, yg - 0.3, 0.84, 0.6, sym, fc=NEUTRAL_FILL, ec=INK_2, fs=13)
        ax.text(x + 0.1, yg - 0.5, name, fontsize=9.5, color=INK, va="center")
        ax.text(x + 0.1, yg - 0.78, role, fontsize=9, color=INK_2, va="center")
    # 망각: f가 위로 올라가 벨트와 곱해짐
    arrow(ax, (xf, yg + 0.3), (xf, yb - 0.2), color=INK_2, lw=1.4)
    # 입력 × 후보 → 더하기
    op(ax, xadd, 3.0, "×", ec=INK_2)
    line(ax, [xi, xi, xadd - 0.2], [yg + 0.3, 3.0, 3.0], color=INK_2, lw=1.4)
    line(ax, [xg, xg, xadd + 0.2], [yg + 0.3, 3.0, 3.0], color=INK_2, lw=1.4)
    arrow(ax, (xadd, 3.2), (xadd, yb - 0.2), color=INK_2, lw=1.4)
    # 출력: tanh(c_t) × o → h_t
    line(ax, [xout, xout], [yb, 3.2], color=DATA_COLOR, lw=1.6)
    box(ax, xout - 0.4, 2.65, 0.8, 0.55, r"$\tanh$", fc="white", ec=DATA_COLOR, color=DATA_COLOR, fs=12)
    arrow(ax, (xout, 2.65), (xout, yg + 0.2), color=DATA_COLOR, lw=1.4)
    op(ax, xout, yg, "×", ec=INK_2)
    line(ax, [xo + 0.42, xout - 0.2], [yg, yg], color=INK_2, lw=1.4)
    arrow(ax, (xout, yg - 0.2), (xout, yh + 0.02), color=INK_2, lw=1.4)
    arrow(ax, (xout, yh), (11.9, yh), color=INK, lw=1.8, ms=14)
    ax.text(11.9, yh + 0.18, r"$\mathbf{h}_t$", fontsize=13, color=INK, ha="right")
    ax.text(11.0, yh - 0.12, "다음 시점과 출력으로", fontsize=9, color=INK_2, ha="left", va="top")
    save(fig, "fig02_lstm_cell.png")


# ---------------------------------------------------------------------------
def fig06_gru_cell():
    """GRU 셀의 내부. 셀 상태를 따로 두지 않고, 갱신 게이트 z 하나로 '옛 메모'와 '새 후보'를 섞는다(PyTorch의 표기)."""
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(-0.6, 10.0)
    ax.set_ylim(-0.7, 5.2)
    ax.axis("off")
    box(ax, 0.9, 0.35, 7.8, 4.2, fc="#fbfbfb", ec=FADED, lw=1.0, r=0.2)
    yb, yg, yh = 3.85, 2.0, 0.9
    xz, xr, xn = 2.2, 4.2, 6.4
    line(ax, [-0.3, xz - 0.2], [yb, yb], color=DATA_COLOR, lw=3.2)
    line(ax, [xz + 0.2, xn - 0.2], [yb, yb], color=DATA_COLOR, lw=3.2)
    arrow(ax, (xn + 0.2, yb), (9.5, yb), color=DATA_COLOR, lw=3.2, ms=16)
    ax.text(-0.3, yb + 0.25, r"$\mathbf{h}_{t-1}$", fontsize=13, color=DATA_COLOR)
    ax.text(9.5, yb + 0.25, r"$\mathbf{h}_t$", fontsize=13, color=DATA_COLOR, ha="right")
    ax.text(4.8, yb + 0.3, "메모가 곧 벨트: z만큼 남기고 1 $-$ z만큼 새것을 받는다", fontsize=10.5,
            color=DATA_COLOR, ha="center")
    op(ax, xz, yb, "×")
    op(ax, xn, yb, "+")
    # 아래 줄: h_{t-1}(벨트에서 내려옴)과 x_t
    line(ax, [1.3, 1.3], [yb, yh], color=INK_2, lw=1.4)
    line(ax, [1.3, xn], [yh, yh], color=INK_2, lw=1.6)
    arrow(ax, (1.75, -0.55), (1.75, yh), color=INK_2, lw=1.6)
    ax.text(1.9, -0.5, r"$\mathbf{x}_t$", fontsize=13, color=INK)
    gates = [(xz, r"$\sigma$", "갱신 게이트 z", "옛 메모를 얼마나 남길까"),
             (xr, r"$\sigma$", "리셋 게이트 r", "옛 메모를 얼마나 볼까"),
             (xn, r"$\tanh$", "후보 n", "무엇을 새로 적을까")]
    for x, sym, name, role in gates:
        arrow(ax, (x, yh), (x, yg - 0.3), color=INK_2, lw=1.2)
        box(ax, x - 0.42, yg - 0.3, 0.84, 0.6, sym, fc=NEUTRAL_FILL, ec=INK_2, fs=13)
        ax.text(x + 0.1, yg - 0.5, name, fontsize=9.5, color=INK, va="center")
        ax.text(x + 0.1, yg - 0.78, role, fontsize=8.5, color=INK_2, va="center")
    # z: 위로 올라가 옛 메모와 곱해짐. 가지 하나는 '1 - z'가 되어 후보 쪽으로
    arrow(ax, (xz, yg + 0.3), (xz, yb - 0.2), color=INK_2, lw=1.4)
    line(ax, [xz, 3.3 - 0.22], [3.0, 3.0], color=INK_2, lw=1.2)
    op(ax, 3.3, 3.0, "1$-$", r=0.22, ec=INK_2, fs=9)
    line(ax, [3.3 + 0.22, xn - 0.2], [3.0, 3.0], color=INK_2, lw=1.2)
    # r: 옛 메모를 걸러 후보 계산에 넣음(점선)
    line(ax, [xr, xr, 5.75], [yg + 0.3, 2.45, 2.45], color=INK_2, lw=1.2, ls="--")
    arrow(ax, (5.75, 2.45), (xn - 0.42, 2.15), color=INK_2, lw=1.2, ls="--", ms=9)
    ax.text(4.95, 2.53, "r이 옛 메모를 걸러 후보에 넣음", fontsize=8.5, color=INK_2, ha="center", va="bottom")
    # (1 - z) × n → +
    arrow(ax, (xn, yg + 0.3), (xn, 2.8), color=INK_2, lw=1.4)
    op(ax, xn, 3.0, "×", ec=INK_2)
    arrow(ax, (xn, 3.2), (xn, yb - 0.2), color=INK_2, lw=1.4)
    save(fig, "fig06_gru_cell.png")


# ---------------------------------------------------------------------------
def fig10_bidirectional():
    """양방향 RNN: 앞→뒤로 읽는 RNN과 뒤→앞으로 읽는 RNN의 메모를 이어 붙인다. '사과' 자리의 두 메모."""
    rows = [("A", ["철수는", "영희에게", "사과를", "건넸다."]), ("B", ["철수는", "영희에게", "사과를", "했다."])]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for ax, (tag, words) in zip(axes, rows):
        ax.set_xlim(-0.8, 8.2)
        ax.set_ylim(-0.8, 4.6)
        ax.axis("off")
        xs = [0.6 + 2.0 * i for i in range(len(words))]
        for i, (x, w) in enumerate(zip(xs, words)):
            hi = i == 2
            box(ax, x - 0.75, -0.6, 1.5, 0.5, w, fc=NEUTRAL_FILL if not hi else BELT_FILL,
                ec=NEUTRAL_FILL if not hi else DATA_COLOR, fs=11.5, weight="bold" if hi else "normal")
            box(ax, x - 0.5, 0.45, 1.0, 0.55, r"$\rightarrow$", fc=DATA_LIGHT, ec=DATA_COLOR, fs=12)
            box(ax, x - 0.5, 1.45, 1.0, 0.55, r"$\leftarrow$", fc="white", ec=INK_2, fs=12)
            arrow(ax, (x, -0.1), (x, 0.45), color=INK_2, lw=1.0, ms=8)
            line(ax, [x - 0.62, x - 0.62], [-0.1, 1.72], color=INK_2, lw=0.8)
            arrow(ax, (x - 0.62, 1.72), (x - 0.5, 1.72), color=INK_2, lw=0.8, ms=7)
            if i < len(words) - 1:
                arrow(ax, (x + 0.5, 0.72), (xs[i + 1] - 0.5, 0.72), color=DATA_COLOR, lw=1.4)
                arrow(ax, (xs[i + 1] - 0.5, 1.72), (x + 0.5, 1.72), color=INK_2, lw=1.4)
        x = xs[2]
        box(ax, x - 0.95, 2.6, 1.9, 0.55, r"$[\,\overrightarrow{\mathbf{h}}\,;\,\overleftarrow{\mathbf{h}}\,]$",
            fc="white", ec=DATA_COLOR, color=DATA_COLOR, fs=12)
        arrow(ax, (x - 0.25, 1.0), (x - 0.25, 2.6), color=DATA_COLOR, lw=1.2, ms=9)
        arrow(ax, (x + 0.25, 2.0), (x + 0.25, 2.6), color=INK_2, lw=1.2, ms=9)
        ax.text(x, 3.35, f"문장 {tag}의 '사과' 자리", ha="center", fontsize=11, color=INK, weight="bold")
        ax.text(x, 3.85, "앞→뒤 메모: A와 B가 같다 · 뒤→앞 메모: " + ("'건넸다'" if tag == "A" else "'했다'") + "를 읽었다",
                ha="center", fontsize=10, color=INK_2)
    fig.text(0.5, -0.02, "보라: 앞에서 뒤로 읽는 RNN   흰색: 뒤에서 앞으로 읽는 RNN   두 메모를 이어 붙여 그 자리의 표현으로 쓴다",
             ha="center", fontsize=10.5, color=INK_2)
    save(fig, "fig10_bidirectional.png")


# ---------------------------------------------------------------------------
def fig11_padding_packing():
    """길이가 다른 문장 묶기: 패딩으로 직사각형을 만들고, packed sequence로 패딩 칸은 계산하지 않는다."""
    sents = [["배우", "는", "최고", "이", "다"], ["지루", "하", "다"], ["시간", "낭비"]]  # 노트북 03의 예: 배우는 최고이다 · 지루하다 · 시간 낭비
    T = 5
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.set_xlim(-1.6, 6.2)
    ax.set_ylim(-1.3, 3.6)
    ax.axis("off")
    ax.set_title("패딩: 짧은 문장 뒤를 빈칸(0번)으로 채워 직사각형을 만든다", fontsize=12)
    for r, s in enumerate(sents):
        y = 2.4 - 1.0 * r
        ax.text(-0.3, y + 0.3, f"리뷰 {r + 1}", ha="right", va="center", fontsize=10.5, color=INK_2)
        for t in range(T):
            real = t < len(s)
            box(ax, t * 1.15, y, 1.05, 0.6, s[t] if real else "<pad>", fc=BELT_FILL if real else PAD_FILL,
                ec=DATA_COLOR if real else PAD_FILL, color=INK if real else INK_2, fs=10.5 if real else 9.5)
        ax.text(T * 1.15 + 0.1, y + 0.3, f"길이 {len(s)}", va="center", fontsize=10, color=INK_2)
    ax.text(2.8, -0.85, "마스크: 진짜 토큰이면 1, 빈칸이면 0. 빈칸이 결과에 섞이지 않게 가린다", ha="center", fontsize=10.5,
            color=INK_2)
    ax = axes[1]
    ax.set_xlim(-0.8, 6.2)
    ax.set_ylim(-1.3, 3.6)
    ax.axis("off")
    ax.set_title("packed sequence: 시점마다 아직 끝나지 않은 문장만 계산", fontsize=12)
    for t in range(T):
        active = sum(len(s) > t for s in sents)
        for r in range(len(sents)):
            y = 2.4 - 1.0 * r
            on = r < active
            box(ax, t * 1.15, y, 1.05, 0.6, "계산" if on else "", fc=DATA_LIGHT if on else "white",
                ec=DATA_COLOR if on else PAD_FILL, color=INK, fs=10, lw=1.0)
        ax.text(t * 1.15 + 0.52, -0.05, f"{active}개", ha="center", fontsize=10.5, color=DATA_COLOR)
        ax.text(t * 1.15 + 0.52, 3.2, f"t = {t + 1}", ha="center", fontsize=10, color=INK_2)
    ax.text(2.8, -0.85, "각 리뷰의 은닉 상태는 그 리뷰의 진짜 마지막 토큰에서 꺼낸다", ha="center", fontsize=10.5,
            color=INK_2)
    save(fig, "fig11_padding_packing.png")


if __name__ == "__main__":
    fig01_conveyor_belt()
    fig02_lstm_cell()
    fig06_gru_cell()
    fig10_bidirectional()
    fig11_padding_packing()
