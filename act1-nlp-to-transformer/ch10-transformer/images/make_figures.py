"""1.10 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch10-transformer/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig07)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig08~fig10은 01 노트북, fig11~fig13은 02 노트북).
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
ACCENT = "#f47230"
SOFT = "#f1eefd"
FADED = "#b3b3b3"
ACCENT_SOFT = "#fde3d6"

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


def sinusoidal(max_len, d):
    pos = np.arange(max_len)[:, None]
    i2 = np.arange(0, d, 2)[None, :]
    angle = pos / 10000 ** (i2 / d)
    pe = np.zeros((max_len, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe


# ---------------------------------------------------------------------------
def fig01_building():
    """층마다 회의실(셀프 어텐션)과 작업실(피드포워드)이 있고, 엘리베이터(잔차 연결)가 층을 건너뛰어 정보를 나른다."""
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.6, 6.4)
    ax.axis("off")
    x0, w = 1.0, 6.2
    floors = [(0.7, "1층"), (3.3, "2층")]
    for y, name in floors:
        box(ax, x0, y, w, 2.2, fc="white", ec=INK_2, lw=1.4, r=0.03)
        ax.text(x0 - 0.15, y + 1.1, name, ha="right", va="center", fontsize=12, color=INK, weight="bold")
        # 정리 담당(층 정규화) 두 명
        for k, xx in enumerate([x0 + 0.25, x0 + 3.25]):
            box(ax, xx, y + 0.55, 0.62, 1.1, "정리\n담당", fc=NEUTRAL_FILL, ec=INK_2, fs=9)
        box(ax, x0 + 1.0, y + 0.35, 2.0, 1.5, "회의실\n(셀프 어텐션)\n모두가 서로에게\n묻고 답한다", fc=SOFT,
            ec=DATA_COLOR, fs=9.5, lw=1.6)
        box(ax, x0 + 4.0, y + 0.35, 2.0, 1.5, "작업실\n(피드포워드)\n각자 자기 노트를\n따로 다듬는다", fc=ACCENT_SOFT,
            ec=ACCENT, fs=9.5, lw=1.6)
        arrow(ax, (x0 + 0.87, y + 1.1), (x0 + 1.0, y + 1.1), lw=1.2)
        arrow(ax, (x0 + 3.0, y + 1.1), (x0 + 3.25, y + 1.1), lw=1.2)
        arrow(ax, (x0 + 3.87, y + 1.1), (x0 + 4.0, y + 1.1), lw=1.2)
    # 엘리베이터(잔차 연결)
    ex = 7.45
    ax.add_patch(Rectangle((ex, 0.5), 0.7, 4.85, fc="white", ec=INK_2, lw=1.4, ls="--"))
    ax.text(ex + 0.35, 5.5, "엘리베이터\n(잔차 연결)", ha="center", va="bottom", fontsize=10.5, color=INK)
    for y in [0.7, 3.3]:
        arrow(ax, (ex + 0.35, y + 0.1), (ex + 0.35, y + 2.1), color=ACCENT, lw=2.4, ms=16)
        ax.text(ex + 0.9, y + 1.1, "방에 들르지 않고\n원래 정보를 그대로\n위층에 실어 나른다", ha="left", va="center",
                fontsize=9.5, color=INK_2)
    # 입출력
    arrow(ax, (x0 + w / 2, -0.35), (x0 + w / 2, 0.68), lw=1.6)
    ax.text(x0 + w / 2 + 0.12, -0.45, "단어 벡터 + 자리 바코드(위치 인코딩)", ha="left", va="center", fontsize=10, color=INK)
    arrow(ax, (x0 + w / 2, 5.52), (x0 + w / 2, 6.2), lw=1.6)
    ax.text(x0 + w / 2 + 0.12, 6.15, "문맥이 담긴 단어 벡터", ha="left", va="center", fontsize=10, color=INK)
    arrow(ax, (x0 + w / 2, 2.92), (x0 + w / 2, 3.28), lw=1.6)
    save(fig, "fig01_building.png")


# ---------------------------------------------------------------------------
def fig02_architecture():
    """논문 그림 1을 부품별로 색칠한 해설도."""
    fig, ax = plt.subplots(figsize=(12.0, 9.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.9, 9.6)
    ax.axis("off")
    bw = 3.0

    def stack(x, kinds, y0):
        ys = []
        y = y0
        for kind, label in kinds:
            if kind == "norm":
                box(ax, x, y, bw, 0.42, label, fc=NEUTRAL_FILL, ec=INK_2, fs=9.5)
                ys.append((y, 0.42))
                y += 0.42 + 0.22
            else:
                fc, ec = {"attn": (SOFT, DATA_COLOR), "cross": (DATA_LIGHT, DATA_COLOR), "ffn": (ACCENT_SOFT, ACCENT)}[kind]
                box(ax, x, y, bw, 0.72, label, fc=fc, ec=ec, fs=10, lw=1.6)
                ys.append((y, 0.72))
                y += 0.72 + 0.22
        return ys

    # 인코더
    ex, dx = 1.4, 7.2
    enc = stack(ex, [("attn", "멀티헤드 셀프 어텐션"), ("norm", "더하기 & 층 정규화"),
                     ("ffn", "피드포워드"), ("norm", "더하기 & 층 정규화")], 2.6)
    dec = stack(dx, [("attn", "마스크드 멀티헤드\n셀프 어텐션"), ("norm", "더하기 & 층 정규화"),
                     ("cross", "크로스 어텐션"), ("norm", "더하기 & 층 정규화"),
                     ("ffn", "피드포워드"), ("norm", "더하기 & 층 정규화")], 2.6)
    for x, ys in [(ex, enc), (dx, dec)]:
        top = ys[-1][0] + ys[-1][1]
        ax.add_patch(FancyBboxPatch((x - 0.35, 2.35), bw + 0.7, top - 2.35 + 0.25,
                                    boxstyle="round,pad=0,rounding_size=0.12", fc="none", ec=INK_2, lw=1.3, ls="--"))
        if x == ex:
            ax.text(x - 0.5, (2.35 + top) / 2, "× N", ha="right", va="center", fontsize=14, color=INK, weight="bold")
        else:
            ax.text(x + bw + 0.5, (2.35 + top) / 2, "× N", ha="left", va="center", fontsize=14, color=INK, weight="bold")
        for (y1, h1), (y2, _) in zip(ys[:-1], ys[1:]):
            arrow(ax, (x + bw / 2, y1 + h1), (x + bw / 2, y2), lw=1.2, ms=10)
    # 잔차 연결(곁길)
    def skip(x, y_from, y_to):
        xs = x + bw + 0.2
        ax.plot([x + bw / 2, xs, xs], [y_from, y_from, y_to + 0.21], color=INK_2, lw=1.1)
        arrow(ax, (xs, y_to + 0.21), (x + bw, y_to + 0.21), lw=1.1, ms=9)
    skip(ex, enc[0][0] - 0.12, enc[1][0])
    skip(ex, enc[1][0] + 0.42 + 0.1, enc[3][0])
    skip(dx, dec[0][0] - 0.12, dec[1][0])
    skip(dx, dec[1][0] + 0.42 + 0.1, dec[3][0])
    skip(dx, dec[3][0] + 0.42 + 0.1, dec[5][0])
    # 입력 쪽
    for x, label, words in [(ex, "원문 토큰 임베딩", "철수는  영희에게  사과를  건넸다"),
                            (dx, "번역문 토큰 임베딩", "[BOS]  cheolsu  handed  younghee  an")]:
        box(ax, x, 0.55, bw, 0.6, label, fc="white", ec=INK_2, fs=10)
        ax.text(x + bw / 2, 0.05, words, ha="center", va="center", fontsize=9.5, color=INK_2)
        arrow(ax, (x + bw / 2, 0.22), (x + bw / 2, 0.53), lw=1.2, ms=10)
        ax.add_patch(plt.Circle((x + bw / 2, 1.62), 0.2, fc="white", ec=INK, lw=1.2))
        ax.text(x + bw / 2, 1.62, "+", ha="center", va="center", fontsize=13, color=INK)
        arrow(ax, (x + bw / 2, 1.15), (x + bw / 2, 1.42), lw=1.2, ms=10)
        arrow(ax, (x + bw / 2, 1.82), (x + bw / 2, 2.6), lw=1.2, ms=10)
        ax.text(x - 0.15, 1.62, "위치 인코딩 ∿", ha="right", va="center", fontsize=10, color=ACCENT)
    ax.text(ex + bw / 2, -0.55, "인코더: 원문을 읽는다", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(dx + bw / 2, -0.55, "디코더: 번역문을 한 토큰씩 쓴다", ha="center", fontsize=12, color=INK, weight="bold")
    # 인코더 출력 → 크로스 어텐션
    etop = enc[-1][0] + enc[-1][1]
    ax.plot([ex + bw / 2, ex + bw / 2], [etop, etop + 0.55], color=DATA_COLOR, lw=1.8)
    cy = dec[2][0] + 0.36
    ax.plot([ex + bw / 2, 5.6, 5.6], [etop + 0.55, etop + 0.55, cy], color=DATA_COLOR, lw=1.8)
    arrow(ax, (5.6, cy), (dx, cy), color=DATA_COLOR, lw=1.8, ms=14)
    ax.text(5.75, cy + 0.15, "키·값", ha="left", va="bottom", fontsize=10, color=DATA_COLOR)
    ax.text(ex + bw / 2 + 0.1, etop + 0.62, "인코더 출력(메모리)", ha="left", va="bottom", fontsize=10, color=DATA_COLOR)
    # 출력
    dtop = dec[-1][0] + dec[-1][1]
    box(ax, dx, dtop + 0.45, bw, 0.5, "선형 층 → 소프트맥스", fc="white", ec=INK_2, fs=10)
    arrow(ax, (dx + bw / 2, dtop + 0.25), (dx + bw / 2, dtop + 0.45), lw=1.2, ms=10)
    arrow(ax, (dx + bw / 2, dtop + 0.95), (dx + bw / 2, dtop + 1.3), lw=1.2, ms=10)
    ax.text(dx + bw / 2, dtop + 1.38, "다음 토큰의 확률 (apple?)", ha="center", va="bottom", fontsize=10.5, color=INK)
    # 범례
    lx, ly = 0.2, 8.85
    for i, (fc, ec, t) in enumerate([(SOFT, DATA_COLOR, "셀프 어텐션 (1.9)"), (DATA_LIGHT, DATA_COLOR, "크로스 어텐션 (1.8의 어텐션)"),
                                     (ACCENT_SOFT, ACCENT, "피드포워드"), (NEUTRAL_FILL, INK_2, "잔차 연결 + 층 정규화")]):
        box(ax, lx + i * 2.95, ly, 0.42, 0.3, fc=fc, ec=ec, lw=1.4)
        ax.text(lx + i * 2.95 + 0.52, ly + 0.15, t, ha="left", va="center", fontsize=9.5, color=INK)
    save(fig, "fig02_architecture.png")


# ---------------------------------------------------------------------------
def fig03_positional_encoding():
    """위치 인코딩: 왼쪽은 위치 × 차원의 히트맵, 오른쪽은 차원마다 주기가 다른 사인파."""
    d, n = 128, 50
    pe = sinusoidal(n, d)
    fig = plt.figure(figsize=(12.5, 4.6))
    ax = fig.add_axes([0.05, 0.12, 0.42, 0.78])
    im = ax.imshow(pe, cmap="PuOr_r", vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
    ax.set_xlabel("차원 (0 ~ 127)")
    ax.set_ylabel("위치 pos (0 ~ 49)")
    ax.set_title("위치마다 다른 '바코드' (d_model = 128)", fontsize=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["-1", "0", "1"])
    ax2 = fig.add_axes([0.56, 0.12, 0.42, 0.78])
    pos = np.linspace(0, 49, 500)
    full = sinusoidal(50, d)
    for dim, color, hand in [(0, ACCENT, "초침"), (20, DATA_COLOR, "분침"), (40, INK_2, "시침")]:
        period = 2 * np.pi * 10000 ** (dim / d)            # 한 바퀴 도는 데 걸리는 칸 수
        y = np.sin(pos / 10000 ** (dim / d))
        ax2.plot(pos, y, color=color, lw=1.8, label=f"{dim}번 차원: 한 바퀴 {period:.1f}칸 ({hand})")
    ax2.set_xlabel("위치 pos")
    ax2.set_ylim(-1.25, 1.6)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_yticklabels(["-1", "0", "1"])
    ax2.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=1)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("차원마다 도는 속도가 다르다", fontsize=12)
    save(fig, "fig03_positional_encoding.png")


# ---------------------------------------------------------------------------
def fig04_pe_similarity():
    """위치 인코딩끼리의 내적: 가까운 자리일수록 크고, 거리에만 달려 있다."""
    d, n = 128, 50
    pe = sinusoidal(n, d)
    sim = pe @ pe.T
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    im = ax.imshow(sim, cmap="Purples", aspect="auto")
    ax.set_xlabel("위치 pos'")
    ax.set_ylabel("위치 pos")
    ax.set_title("PE(pos)와 PE(pos')의 내적", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    ax = axes[1]
    for p, color in [(10, DATA_COLOR), (30, ACCENT)]:
        ax.plot(range(n), sim[p], "o-", ms=3, color=color, lw=1.4, label=f"pos = {p}")
    ax.set_xlabel("위치 pos'")
    ax.set_ylabel("내적")
    ax.set_title("자리가 가까울수록 바코드가 닮았다", fontsize=12)
    ax.legend(frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig04_pe_similarity.png")


# ---------------------------------------------------------------------------
def fig05_post_pre_ln():
    """Post-LN과 Pre-LN: 층 정규화를 잔차 연결의 어디에 두는가."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.4))
    for ax, pre, title in [(axes[0], False, "Post-LN (원 논문, 2017)"), (axes[1], True, "Pre-LN (오늘날 대부분)")]:
        ax.set_xlim(0, 6)
        ax.set_ylim(-0.3, 6.2)
        ax.axis("off")
        ax.set_title(title, fontsize=12.5, color=INK)
        cx = 2.6
        ax.text(cx, -0.15, r"$\mathbf{x}$", ha="center", va="center", fontsize=14, color=INK)
        if pre:
            box(ax, cx - 1.1, 1.2, 2.2, 0.55, "층 정규화", fc=NEUTRAL_FILL, ec=INK_2, fs=10.5)
            box(ax, cx - 1.1, 2.3, 2.2, 0.8, "부품\n(어텐션 또는 FFN)", fc=SOFT, ec=DATA_COLOR, fs=10, lw=1.5)
            arrow(ax, (cx, 0.1), (cx, 1.2))
            arrow(ax, (cx, 1.75), (cx, 2.3))
            add_y = 3.9
            arrow(ax, (cx, 3.1), (cx, add_y - 0.22))
            # 곁길
            ax.plot([cx, 4.6, 4.6], [0.6, 0.6, add_y], color=ACCENT, lw=2.2)
            arrow(ax, (4.6, add_y), (cx + 0.22, add_y), color=ACCENT, lw=2.2)
            ax.add_patch(plt.Circle((cx, add_y), 0.22, fc="white", ec=INK, lw=1.2))
            ax.text(cx, add_y, "+", ha="center", va="center", fontsize=13)
            arrow(ax, (cx, add_y + 0.22), (cx, 5.6))
            ax.text(cx, 5.85, r"$\mathbf{x} + \mathrm{Sublayer}(\mathrm{LN}(\mathbf{x}))$", ha="center", fontsize=12.5)
            ax.text(4.75, 2.2, "곁길에는 아무것도\n끼어 있지 않다", ha="left", va="center", fontsize=9.5, color=ACCENT)
        else:
            box(ax, cx - 1.1, 1.2, 2.2, 0.8, "부품\n(어텐션 또는 FFN)", fc=SOFT, ec=DATA_COLOR, fs=10, lw=1.5)
            arrow(ax, (cx, 0.1), (cx, 1.2))
            add_y = 2.9
            arrow(ax, (cx, 2.0), (cx, add_y - 0.22))
            ax.plot([cx, 4.6, 4.6], [0.6, 0.6, add_y], color=ACCENT, lw=2.2)
            arrow(ax, (4.6, add_y), (cx + 0.22, add_y), color=ACCENT, lw=2.2)
            ax.add_patch(plt.Circle((cx, add_y), 0.22, fc="white", ec=INK, lw=1.2))
            ax.text(cx, add_y, "+", ha="center", va="center", fontsize=13)
            box(ax, cx - 1.1, 3.6, 2.2, 0.55, "층 정규화", fc=NEUTRAL_FILL, ec=INK_2, fs=10.5)
            arrow(ax, (cx, add_y + 0.22), (cx, 3.6))
            arrow(ax, (cx, 4.15), (cx, 5.6))
            ax.text(cx, 5.85, r"$\mathrm{LN}(\mathbf{x} + \mathrm{Sublayer}(\mathbf{x}))$", ha="center", fontsize=12.5)
            ax.text(4.75, 1.7, "잔차 연결\n(곁길)", ha="left", va="center", fontsize=9.5, color=ACCENT)
            ax.text(cx + 1.25, 3.88, "곁길도 매 층\n정규화를 거친다", ha="left", va="center", fontsize=9.5, color=INK_2)
    fig.tight_layout()
    save(fig, "fig05_post_pre_ln.png")


# ---------------------------------------------------------------------------
def fig06_decoder_attention():
    """디코더의 두 어텐션: 마스크드 셀프 어텐션(앞만 본다)과 크로스 어텐션(원문을 본다)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    toks = ["[BOS]", "cheolsu", "handed", "younghee", "an"]
    n = len(toks)
    for i in range(n):
        for j in range(n):
            ok = j <= i
            ax.add_patch(Rectangle((j, n - 1 - i), 1, 1, fc=SOFT if ok else NEUTRAL_FILL, ec="white", lw=2))
            ax.text(j + 0.5, n - 0.5 - i, "볼 수 있음" if ok else "가림", ha="center", va="center",
                    fontsize=8.5, color=DATA_COLOR if ok else FADED)
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(n) + 0.5, toks, fontsize=9.5, rotation=30)
    ax.set_yticks(np.arange(n) + 0.5, toks[::-1], fontsize=9.5)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("① 마스크드 셀프 어텐션: 이미 쓴 토큰끼리,\n자기보다 앞만 본다 (1.9의 인과 마스크)", fontsize=11)
    ax.set_xlabel("키 (번역문)")
    ax.set_ylabel("쿼리 (번역문)")
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    src = ["철수는", "영희에게", "사과를", "건넸다"]
    weights = [0.02, 0.03, 0.93, 0.02]
    for i, (w, wt) in enumerate(zip(src, weights)):
        x = 0.6 + i * 2.3
        box(ax, x, 4.3, 1.8, 0.7, w, fc=DATA_LIGHT if wt > 0.5 else SOFT, ec=DATA_COLOR, fs=10.5, lw=1.4)
        ax.text(x + 0.9, 5.15, f"{wt:.2f}", ha="center", va="bottom", fontsize=10, color=DATA_COLOR if wt > 0.5 else INK_2)
        arrow(ax, (x + 0.9, 4.28), (4.9, 1.75), color=DATA_COLOR, lw=0.6 + 4 * wt, ms=8 + 6 * wt, alpha=0.4 + 0.6 * wt)
    ax.text(0.5, 5.75, "인코더 출력 = 키·값", ha="left", va="bottom", fontsize=10.5, color=DATA_COLOR, weight="bold")
    box(ax, 3.4, 0.9, 3.0, 0.8, "'an' 다음을 쓰려는\n디코더 자리 = 쿼리", fc=ACCENT_SOFT, ec=ACCENT, fs=10, lw=1.4)
    ax.text(6.6, 1.3, "→ apple", ha="left", va="center", fontsize=12, color=INK)
    ax.text(5.0, 0.25, "② 크로스 어텐션: 1.8의 어텐션이 쿼리·키·값의 모습으로 돌아왔다", ha="center",
            va="center", fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, "fig06_decoder_attention.png")


# ---------------------------------------------------------------------------
def fig07_warmup_smoothing():
    """학습률 워밍업 곡선과 레이블 스무딩."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    d, warm = 128, 4000
    steps = np.arange(1, 9381)
    lr = d ** -0.5 * np.minimum(steps ** -0.5, steps * warm ** -1.5)
    ax.plot(steps, lr * 1000, color=DATA_COLOR, lw=2)
    ax.axvline(warm, color=FADED, lw=1, ls="--")
    ax.text(warm + 120, lr.max() * 1000 * 1.02, f"워밍업 끝 (4,000번째 배치)\n학습률 {lr.max():.4f}", ha="left",
            va="bottom", fontsize=9.5, color=INK)
    ax.set_xlabel("학습 단계 (배치 수)")
    ax.set_ylabel("학습률 (× 0.001)")
    ax.set_ylim(0, 1.75)
    ax.set_title("천천히 올렸다가, 서서히 내린다 (d_model = 128)", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(2900, 0.35, "직선으로\n올린다", ha="center", fontsize=9.5, color=INK_2)
    ax.text(7200, 1.12, "단계의 제곱근에\n반비례해 내린다", ha="center", fontsize=9.5, color=INK_2)
    ax = axes[1]
    K = 6
    labels = ["apple", "pear", "hat", "milk", "boat", "…"]
    hard = np.zeros(K)
    hard[0] = 1
    eps = 0.3
    smooth = (1 - eps) * hard + eps / K
    x = np.arange(K)
    ax.bar(x - 0.2, hard, 0.38, color=FADED, label="원래 정답 (원-핫)")
    ax.bar(x + 0.2, smooth, 0.38, color=DATA_COLOR, label=f"레이블 스무딩 (ε = {eps})")
    for xi, v in zip(x, smooth):
        ax.text(xi + 0.2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, color=DATA_COLOR)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("학습 목표 확률")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("정답에 100% 걸지 않게 한다 (어휘 6개, 보기 좋게 ε를 키움)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "fig07_warmup_smoothing.png")


if __name__ == "__main__":
    fig01_building()
    fig02_architecture()
    fig03_positional_encoding()
    fig04_pe_similarity()
    fig05_post_pre_ln()
    fig06_decoder_attention()
    fig07_warmup_smoothing()
