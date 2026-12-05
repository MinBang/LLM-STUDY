"""2.6 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part2-speech/ch06-speech-recognition/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig07)을 그립니다. fig02는 2.0과 같은 'seven' 녹음(Speech Commands 시험 데이터에서
소리가 가장 큰 것)을 쓰므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
학습 결과 그림은 노트북 01~04가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 2부(소리)의 주인공 색은 청록입니다.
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
SR = 16_000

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


def collapse(path, blank="_"):
    out, prev = [], None
    for c in path:
        if c != prev and c != blank:
            out.append(c)
        prev = c
    return "".join(out)


def cell_row(ax, x0, y, path, w=0.62, h=0.62, fs=12, hi=None):
    """경로 한 줄을 칸으로 그린다. 빈칸 '_'은 회색 칸."""
    for i, c in enumerate(path):
        blank = c == "_"
        fc = NEUTRAL_FILL if blank else (hi.get(c, SOUND_SOFT) if hi else SOUND_SOFT)
        box(ax, x0 + i * w, y, w * 0.92, h, "" if blank else c, fc, ec=FADED if blank else SOUND_C, fs=fs,
            round_=False, lw=0.8)
        if blank:
            ax.text(x0 + i * w + w * 0.46, y + h * 0.3, "_", ha="center", va="center", fontsize=fs - 2, color=FADED)


def fig01_dictation():
    """비유: 받아쓰기 시험. 언제 썼는지는 묻지 않고, 축약한 최종 답만 채점한다."""
    rows = [("학생 A", "안안_녕녕녕_하하세_요"), ("학생 B", "_안녕__하하세세요__"), ("학생 C", "안___녕_하_세요__")]
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(-1.6, 14.2)
    ax.set_ylim(-0.2, 4.6)
    ax.axis("off")
    w = 0.62
    ax.text(-1.5, 4.3, "선생님이 \"안녕하세요\"를 불러 줍니다. 학생마다 받아 적는 빠르기가 다릅니다.", fontsize=12, color=INK,
            weight="bold")
    for k in range(12):
        ax.text(k * w + w * 0.46, 3.65, f"{k + 1}", ha="center", fontsize=8.5, color=INK_2)
    ax.text(12 * w / 2, 3.95, "시간 칸(토큰) →", ha="center", fontsize=9.5, color=INK_2)
    for r, (name, path) in enumerate(rows):
        y = 2.7 - r * 1.05
        ax.text(-0.25, y + 0.31, name, ha="right", va="center", fontsize=11, color=INK)
        cell_row(ax, 0, y, path, w=w, fs=13)
        arrow(ax, (12 * w + 0.15, y + 0.31), (12 * w + 1.15, y + 0.31), color=INK_2)
        ax.text(12 * w + 1.35, y + 0.31, collapse(path), va="center", fontsize=14, color=SOUND_C, weight="bold")
        ax.text(12 * w + 4.15, y + 0.31, "○", va="center", ha="center", fontsize=17, color=SOUND_C)
    ax.text(12 * w + 0.65, 3.55, "① 연속 중복 합치기\n② 빈칸(_) 지우기", ha="left", va="center", fontsize=9.5, color=INK_2)
    ax.text(12 * w + 4.15, 3.55, "채점", ha="center", va="center", fontsize=10, color=INK_2)
    ax.text(-1.5, 0.05, "CTC의 채점 방식: 어느 칸에 어떤 글자를 적었는지(정렬)는 묻지 않습니다. 줄여서 나온 최종 답만 맞으면, "
            "세 학생 모두 정답입니다.", fontsize=10.5, color=INK)
    save(fig, "fig01_dictation.png")


def seven_log_mel():
    import torch

    from llmstudy.audio import log_mel_spectrogram
    from llmstudy.data import load_speech_commands
    waves, _, _ = load_speech_commands(("seven",), split="test")
    w = waves[np.argmax(np.abs(waves.astype(np.float32)).mean(1))].astype(np.float32) / 32768
    return log_mel_spectrogram(torch.tensor(w[None]))[0].numpy()


def fig02_alignment():
    """정렬 문제: 같은 'seven' 소리에 맞는 정렬은 여러 가지다."""
    feat = seven_log_mel()                       # (98, 40): 10ms 프레임 98개
    t0, n_tok = 50, 10                           # 0.5초부터 40ms 토큰 10개(0.4초)
    seg = feat[t0:t0 + 4 * n_tok]
    fig = plt.figure(figsize=(10.5, 5.6))
    ax0 = fig.add_axes([0.14, 0.62, 0.62, 0.3])
    ax0.imshow(seg.T, origin="lower", aspect="auto", cmap="magma", extent=[0, n_tok, 0, 40])
    for k in range(1, n_tok):
        ax0.axvline(k, color="white", lw=0.6, alpha=0.7)
    ax0.set_xticks(np.arange(n_tok) + 0.5, [f"{k + 1}" for k in range(n_tok)])
    ax0.set_yticks([])
    ax0.set_ylabel("멜 채널", fontsize=9.5)
    ax0.set_title("'seven'의 0.5~0.9초: 40ms 토큰 10개", fontsize=11)
    ax0.tick_params(length=0, labelsize=8.5)

    ax = fig.add_axes([0.14, 0.04, 0.62, 0.5])
    ax.set_xlim(0, n_tok)
    ax.set_ylim(-0.2, 3.5)
    ax.axis("off")
    paths = [("정렬 ①", "ssee_vvenn"), ("정렬 ②", "s_eevve_n_"), ("정렬 ③", "_s_e_v_en_")]
    hi = {"s": DATA_SOFT, "e": SOUND_SOFT, "v": ACCENT_SOFT, "n": "#fff2b3"}
    for r, (name, p) in enumerate(paths):
        y = 2.6 - r * 1.1
        ax.text(-0.25, y + 0.3, name, ha="right", va="center", fontsize=10.5, color=INK)
        cell_row(ax, 0, y, p, w=1.0, h=0.6, fs=12, hi=hi)
        ax.text(n_tok + 0.4, y + 0.3, f"→ '{collapse(p)}'", va="center", fontsize=12, color=SOUND_C, weight="bold")
    fig.text(0.79, 0.74, "어느 토큰이\n어느 글자일까?\n\n정답 글자열('seven')만\n있고, 글자마다의\n시각은 모릅니다.",
             fontsize=10, color=INK, va="center")
    fig.text(0.14, 0.0, "축약하면 'seven'이 되는 정렬은 이 밖에도 수없이 많습니다. CTC는 그 모두의 확률을 더합니다.",
             fontsize=10.5, color=INK, va="center")
    save(fig, "fig02_alignment.png")


def fig03_collapse():
    """축약 규칙: 연속 중복 합치기 → 빈칸 지우기. 같은 글자가 이웃하려면 사이에 빈칸이 있어야 한다."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(-2.2, 11.4)
    ax.set_ylim(0.75, 5.0)
    ax.axis("off")
    w = 0.6

    def merged(p):
        out = []
        for c in p:
            if not out or out[-1] != c:
                out.append(c)
        return "".join(out)

    examples = [("tthhrre_ee", True), ("tthhrreeee", False)]
    for r, (p, ok) in enumerate(examples):
        y = 3.7 - r * 2.2
        ax.text(-2.1, y + 0.28, "경로" if r == 0 else "빈칸 없이", fontsize=10.5, color=INK, va="center")
        cell_row(ax, 0, y, p, w=w, h=0.56, fs=12)
        m = merged(p)
        arrow(ax, (len(p) * w + 0.1, y + 0.28), (len(p) * w + 0.7, y + 0.28))
        ax.text(len(p) * w + 0.4, y + 0.62, "①", ha="center", fontsize=10, color=INK_2)
        cell_row(ax, len(p) * w + 0.85, y, m, w=w, h=0.56, fs=12)
        x2 = len(p) * w + 0.85 + len(m) * w
        arrow(ax, (x2 + 0.1, y + 0.28), (x2 + 0.7, y + 0.28))
        ax.text(x2 + 0.4, y + 0.62, "②", ha="center", fontsize=10, color=INK_2)
        res = collapse(p)
        ax.text(x2 + 0.85, y + 0.28, f"'{res}'", va="center", fontsize=14, color=SOUND_C if ok else ACCENT,
                weight="bold")
        ax.text(x2 + 0.85, y - 0.3, "정답" if ok else "e 하나가 사라짐", fontsize=10, color=SOUND_C if ok else ACCENT)
        if ok:
            ax.text(0, y - 0.45, "가운데 빈칸이 두 e를 갈라 놓아, ①에서 합쳐지지 않습니다.", fontsize=9.5, color=INK_2)
        else:
            ax.text(0, y - 0.45, "eeee가 ①에서 e 하나로 합쳐집니다. 'three'를 내려면 e 사이에 빈칸이 꼭 필요합니다.",
                    fontsize=9.5, color=INK_2)
    ax.text(-2.1, 4.75, "① 연속으로 반복된 글자를 하나로 합친다   →   ② 빈칸(_)을 지운다", fontsize=11.5, color=INK,
            weight="bold")
    save(fig, "fig03_collapse.png")


def fig04_trellis():
    """CTC 손실의 동적 계획법: α 표. 노트북 01의 작은 예(토큰 4개, 정답 'ab')."""
    probs = np.array([[0.5, 0.4, 0.1], [0.3, 0.6, 0.1], [0.6, 0.1, 0.3], [0.2, 0.1, 0.7]])
    ext = ["_", "a", "_", "b", "_"]
    col = {"_": 0, "a": 1, "b": 2}
    T, S = 4, 5
    alpha = np.zeros((T, S))
    alpha[0, 0], alpha[0, 1] = probs[0, 0], probs[0, 1]
    for t in range(1, T):
        for s in range(S):
            a = alpha[t - 1, s] + (alpha[t - 1, s - 1] if s >= 1 else 0)
            if s >= 2 and ext[s] != "_" and ext[s] != ext[s - 2]:
                a += alpha[t - 1, s - 2]
            alpha[t, s] = a * probs[t, col[ext[s]]]
    # 끝까지 갈 수 있는 칸만 (마지막 토큰에서 끝 칸 두 개에 닿을 수 있어야)
    reach_end = np.zeros((T, S), bool)
    reach_end[T - 1, S - 1] = reach_end[T - 1, S - 2] = True
    for t in range(T - 2, -1, -1):
        for s in range(S):
            nxt = [s, s + 1] + ([s + 2] if s + 2 < S and ext[s + 2] != "_" and ext[s + 2] != ext[s] else [])
            reach_end[t, s] = any(n < S and reach_end[t + 1, n] for n in nxt)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.set_xlim(-1.6, 9.6)
    ax.set_ylim(-1.3, 5.2)
    ax.axis("off")
    dx, dy = 1.9, 1.0
    pos = {(t, s): (t * dx, (S - 1 - s) * dy) for t in range(T) for s in range(S)}
    for t in range(T - 1):
        for s in range(S):
            if alpha[t, s] == 0 or not reach_end[t, s]:
                continue
            for n, kind in [(s, "stay"), (s + 1, "step"), (s + 2, "skip")]:
                if n >= S or not reach_end[t + 1, n]:
                    continue
                if kind == "skip" and (ext[n] == "_" or ext[n] == ext[s]):
                    continue
                (x0, y0), (x1, y1) = pos[(t, s)], pos[(t + 1, n)]
                color = {"stay": FADED, "step": SOUND_C, "skip": DATA}[kind]
                arrow(ax, (x0 + 0.42, y0), (x1 - 0.42, y1), color=color, lw=1.4, ms=10)
    for (t, s), (x, y) in pos.items():
        live = alpha[t, s] > 0 and reach_end[t, s]
        fc = (SOUND_SOFT if ext[s] != "_" else NEUTRAL_FILL) if live else "white"
        ec = (SOUND_C if ext[s] != "_" else INK_2) if live else MASK_C
        ax.add_patch(FancyBboxPatch((x - 0.4, y - 0.27), 0.8, 0.54, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                    ec=ec, lw=1.2 if (t == T - 1 and s >= S - 2) else 0.8))
        ax.text(x, y, f"{alpha[t, s]:.4f}" if live else "·", ha="center", va="center", fontsize=9.5,
                color=INK if live else MASK_C)
    for s in range(S):
        ax.text(-0.85, (S - 1 - s) * dy, ext[s], ha="center", va="center", fontsize=14, color=INK if ext[s] != "_" else INK_2,
                weight="bold")
    ax.text(-0.85, 4.6, "줄", ha="center", fontsize=10, color=INK_2)
    for t in range(T):
        ax.text(t * dx, -0.75, f"토큰 {t + 1}", ha="center", fontsize=10, color=INK_2)
    tot = alpha[-1, -1] + alpha[-1, -2]
    ax.text(3 * dx + 0.65, 0.5, f"더하면\nP('ab') = {tot:.4f}", fontsize=10.5, color=SOUND_C, weight="bold", va="center")
    ax.text(-1.5, -1.25, "칸의 숫자 α = 그 토큰까지 적었을 때 그 칸에 와 있는 모든 경로의 확률 합.  화살표: 회색 = 머물기, "
            "청록 = 한 칸 가기, 보라 = 빈칸 건너뛰기", fontsize=9.5, color=INK_2)
    save(fig, "fig04_trellis.png")


def fig05_conformer():
    """Conformer 블록: 피드포워드(½) → 셀프 어텐션 → 합성곱 → 피드포워드(½) → 층 정규화."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.3, 6.6)
    ax.axis("off")
    x, w, h = 0.6, 3.4, 0.62
    parts = [("피드포워드 (½배)", NEUTRAL_FILL, INK_2),
             ("멀티헤드 셀프 어텐션", DATA_SOFT, DATA),
             ("합성곱 모듈", SOUND_SOFT, SOUND_C),
             ("피드포워드 (½배)", NEUTRAL_FILL, INK_2),
             ("층 정규화", NEUTRAL_FILL, INK_2)]
    ys = [0.75 + i * 1.12 for i in range(len(parts))]
    arrow(ax, (x + w / 2, 0.0), (x + w / 2, ys[0]), color=INK_2)
    ax.text(x + w / 2 + 0.1, 0.1, "토큰 (40ms마다 하나)", fontsize=9.5, color=INK_2)
    for i, ((label, fc, ec), y) in enumerate(zip(parts, ys)):
        box(ax, x, y, w, h, label, fc, ec=ec, fs=11, weight="bold" if ec != INK_2 else "normal")
        if i < len(parts) - 1:
            arrow(ax, (x + w / 2, y + h), (x + w / 2, ys[i + 1]), color=INK_2)
            if i < 4:
                ax.plot([x - 0.25, x - 0.25], [y - 0.18, y + h + 0.28], color=FADED, lw=1.2)
                arrow(ax, (x - 0.25, y + h + 0.28), (x + w / 2 - 0.05, y + h + 0.28), color=FADED, lw=1.2, ms=8)
                ax.text(x + w / 2 + 0.12, y + h + 0.28, "+", fontsize=10, va="center", color=INK_2)
    arrow(ax, (x + w / 2, ys[-1] + h), (x + w / 2, ys[-1] + h + 0.4), color=INK_2)
    ax.text(x - 0.45, (ys[0] + ys[3]) / 2, "잔차 연결", rotation=90, ha="center", va="center", fontsize=9, color=FADED)

    # 오른쪽: 어텐션 = 전역, 합성곱 = 지역
    rx = 5.0
    n = 13
    for k, (label, y0, color, soft, idx) in enumerate([
            ("셀프 어텐션: 멀리 떨어진 토큰까지 한꺼번에 (전역 문맥)", ys[1] + 0.1, DATA, DATA_SOFT, range(n)),
            ("합성곱: 이웃한 토큰 몇 개씩 훑기 (지역 패턴)", ys[2] + 0.1, SOUND_C, SOUND_SOFT, range(5, 8))]):
        for i in range(n):
            fc = soft if i in idx else "white"
            ax.add_patch(Rectangle((rx + i * 0.38, y0), 0.32, 0.4, fc=fc, ec=color if i == 6 else FADED,
                                   lw=1.6 if i == 6 else 0.7))
        xc = rx + 6 * 0.38 + 0.16
        for i in idx:
            if i != 6:
                xi = rx + i * 0.38 + 0.16
                u = np.linspace(0, 1, 40)
                depth = 0.12 + 0.035 * abs(i - 6)
                ax.plot(xc + (xi - xc) * u, y0 - depth * np.sin(np.pi * u), color=color, lw=0.8, alpha=0.8)
        ax.text(rx, y0 + 0.52, label, fontsize=9.5, color=color)
    ax.text(rx, ys[3] + 0.25, "말소리에는 둘 다 필요합니다.\n· 한 소리(음소)는 이웃한 토큰 몇 개에 걸쳐 있고 (지역)\n"
            "· 앞뒤 낱말이 소리를 알아듣는 데 도움을 줍니다 (전역)", fontsize=9.5, color=INK, va="bottom")
    ax.text(rx, ys[0] + 0.12, "피드포워드를 반씩 나눠 앞뒤에 둔 모양(마카롱 구조)", fontsize=9.5, color=INK_2)
    ax.text(0.2, 6.35, "Conformer 블록 (Gulati 외, 2020)", fontsize=12, color=INK, weight="bold")
    save(fig, "fig05_conformer.png")


def fig06_wav2vec2():
    """wav2vec 2.0: 파형 → CNN → 잠재 표현 z → (가리기) → 트랜스포머 → c. 양자화 q 가운데 진짜를 골라내기."""
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(-0.4, 12.2)
    ax.set_ylim(-0.3, 6.2)
    ax.axis("off")
    n, w, x0 = 9, 0.86, 1.4
    masked = {3, 4, 5}
    t_star = 4
    tt = np.linspace(0, n * w, 600)
    wave = np.sin(tt * 9) * (0.25 + 0.2 * np.sin(tt * 1.3)) + 0.06 * rng.standard_normal(600)
    ax.plot(x0 + tt, 0.25 + wave * 0.8, color=SOUND_C, lw=0.9)
    ax.text(-0.3, 0.25, "파형", va="center", fontsize=10.5, color=INK)
    box(ax, x0, 0.95, n * w - 0.1, 0.45, "CNN 특징 인코더: 20ms마다 하나씩", NEUTRAL_FILL, fs=10)
    for i in range(n):
        xi = x0 + i * w
        arrow(ax, (xi + w * 0.42, 1.42), (xi + w * 0.42, 1.78), color=FADED, lw=1, ms=8)
        fc = MASK_C if i in masked else SOUND_SOFT
        box(ax, xi, 1.8, w * 0.84, 0.45, "가림" if i in masked else f"z{i + 1}", fc, ec=INK_2 if i in masked else SOUND_C,
            fs=9, round_=False)
    ax.text(-0.3, 2.02, "잠재 표현", va="center", fontsize=10.5, color=INK)
    box(ax, x0, 2.65, n * w - 0.1, 0.9, "트랜스포머 인코더 (BERT처럼 앞뒤 문맥을 모두 봄)", DATA_SOFT, ec=DATA, fs=10.5,
        weight="bold")
    for i in range(n):
        xi = x0 + i * w
        arrow(ax, (xi + w * 0.42, 2.27), (xi + w * 0.42, 2.63), color=FADED, lw=1, ms=8)
        arrow(ax, (xi + w * 0.42, 3.57), (xi + w * 0.42, 3.93), color=FADED, lw=1, ms=8)
        box(ax, xi, 3.95, w * 0.84, 0.45, f"c{i + 1}", DATA_SOFT if i == t_star else "white", ec=DATA, fs=9,
            round_=False, lw=1.6 if i == t_star else 0.8)
    ax.text(-0.3, 4.17, "문맥 표현", va="center", fontsize=10.5, color=INK)
    cx = x0 + n * w + 0.45
    ax.text(cx, 5.25, f"가린 자리 c{t_star + 1}가 할 일: 후보 가운데 진짜 고르기", fontsize=10.5, color=INK, weight="bold")
    cands = [(f"q{t_star + 1}", True), ("q2", False), ("q8", False), ("q7", False)]
    for k, (lab, true) in enumerate(cands):
        y = 4.55 - k * 0.55
        box(ax, cx, y, 0.75, 0.42, lab, ACCENT_SOFT, ec=ACCENT, fs=9.5, round_=False, lw=1.6 if true else 0.8)
        ax.text(cx + 0.9, y + 0.21, "진짜: 유사도를 높게" if true else "가짜: 유사도를 낮게", va="center", fontsize=9.5,
                color=SOUND_C if true else INK_2, weight="bold" if true else "normal")
    ax.text(cx, 2.2, f"q = 가리기 전의 z를 코드북에서 가장\n    가까운 '소리 낱말'로 바꾼 것\n"
            f"(진짜 q{t_star + 1}은 가리기 전 z{t_star + 1}의 것)\n\n가짜는 같은 녹음의 다른 자리에서 100개\n"
            "= 2.4 CLIP의 InfoNCE와 같은 꼴", fontsize=9.3, color=INK, va="top")
    ax.add_patch(FancyArrowPatch((x0 + t_star * w + 0.36, 4.42), (cx - 0.1, 4.76), connectionstyle="arc3,rad=-0.3",
                                 arrowstyle="-|>", mutation_scale=12, color=DATA, lw=1.4))
    ax.text(-0.3, 5.95, "wav2vec 2.0의 사전학습: 소리를 가리고, 가린 자리의 진짜 소리 조각을 골라내기", fontsize=12,
            color=INK, weight="bold")
    save(fig, "fig06_wav2vec2.png")


def fig07_whisper():
    """Whisper: 30초 로그 멜 → 인코더, 디코더는 특수 토큰으로 할 일을 받아 글을 생성한다."""
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(-0.1, 6.9)
    ax.axis("off")
    ax.text(0.2, 6.6, "Whisper: 68만 시간의 '녹음 + 자막'으로 배운 인코더-디코더", fontsize=12.5, color=INK, weight="bold")
    variants = ["언어 맞히기:  <|startoftranscript|> 다음에 <|ko|>? <|en|>? … (99개 언어)",
                "받아쓰기:  … <|ko|> <|transcribe|> → 한국어 글",
                "번역:  … <|ko|> <|translate|> → 영어 글",
                "시각 표시:  <|notimestamps|>를 빼면 → <|0.00|> 안녕하세요 <|1.20|> …"]
    for k, v in enumerate(variants):
        ax.text(0.3, 6.1 - k * 0.34, "· " + v, fontsize=9.8, color=INK)
    # encoder (left)
    box(ax, 0.3, 0.3, 3.0, 0.75, "로그 멜 스펙트로그램\n멜 80개 × 30초(프레임 3,000개)", SOUND_SOFT, ec=SOUND_C, fs=9.5)
    box(ax, 0.3, 1.35, 3.0, 0.5, "합성곱 2층: 20ms마다 토큰 하나", NEUTRAL_FILL, fs=9.5)
    box(ax, 0.3, 2.15, 3.0, 1.5, "트랜스포머 인코더\n\n토큰 1,500개", SOUND_SOFT, ec=SOUND_C, fs=11, weight="bold")
    arrow(ax, (1.8, 1.07), (1.8, 1.33))
    arrow(ax, (1.8, 1.87), (1.8, 2.13))
    # decoder (right)
    dx0 = 4.4
    inp = ["<|startoftranscript|>", "<|ko|>", "<|transcribe|>", "<|notimestamps|>", "안녕", "하세요"]
    out = ["<|ko|>", "<|transcribe|>", "<|notimestamps|>", "안녕", "하세요", "<|endoftext|>"]
    widths = [0.075 * max(len(a), len(b)) + 0.3 for a, b in zip(inp, out)]
    widths = [max(wd, 0.75) for wd in widths]
    total = sum(widths)
    box(ax, dx0, 2.15, total - 0.06, 1.5, "트랜스포머 디코더\n1.10의 번역기처럼, 크로스 어텐션으로 인코더를 보며 다음 토큰 맞히기",
        DATA_SOFT, ec=DATA, fs=10, weight="bold")
    ax.add_patch(FancyArrowPatch((3.35, 2.9), (dx0 - 0.05, 2.9), arrowstyle="-|>", mutation_scale=14, color=SOUND_C,
                                 lw=2))
    ax.text((3.35 + dx0) / 2, 3.08, "크로스\n어텐션", ha="center", fontsize=8.5, color=SOUND_C)
    x = dx0
    for a, b, wd in zip(inp, out, widths):
        special_in, special_out = a.startswith("<|"), b.startswith("<|")
        box(ax, x, 1.15, wd - 0.08, 0.48, a, ACCENT_SOFT if special_in else "white", ec=ACCENT if special_in else INK_2,
            fs=8.3, round_=False)
        arrow(ax, (x + wd / 2 - 0.04, 1.65), (x + wd / 2 - 0.04, 2.13), color=FADED, lw=1, ms=8)
        arrow(ax, (x + wd / 2 - 0.04, 3.67), (x + wd / 2 - 0.04, 4.1), color=FADED, lw=1, ms=8)
        box(ax, x, 4.12, wd - 0.08, 0.48, b, "white", ec=DATA, fs=8.3, round_=False)
        x += wd
    ax.text(dx0, 0.75, "디코더 입력: 특수 토큰(주황)으로 '무슨 말인지, 무엇을 할지'를 먼저 적고 글을 이어 쓴다", fontsize=9.3,
            color=INK_2)
    ax.text(dx0, 4.72, "디코더 출력: 한 칸씩 밀린 다음 토큰", fontsize=9.3, color=INK_2)
    save(fig, "fig07_whisper.png")


if __name__ == "__main__":
    fig01_dictation()
    fig02_alignment()
    fig03_collapse()
    fig04_trellis()
    fig05_conformer()
    fig06_wav2vec2()
    fig07_whisper()
