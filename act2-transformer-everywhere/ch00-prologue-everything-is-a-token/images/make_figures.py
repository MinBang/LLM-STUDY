"""2.0 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/ch00-prologue-everything-is-a-token/images/make_figures.py

이 스크립트는 개념 그림(fig01, fig03, fig05, fig07)을 그립니다. fig01은 MNIST와 Speech Commands에서
'7' 하나씩을 꺼내 그리므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
데이터와 실험 결과 그림은 노트북이 그립니다(fig02와 fig04는 01 노트북, fig06은 02 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막의 세 감각은 글 보라, 그림 주황, 소리 청록입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
TEXT_C, IMAGE_C, SOUND_C = "#6a4ce2", "#f47230", "#00b894"          # 글, 그림, 소리
TEXT_SOFT, IMAGE_SOFT, SOUND_SOFT = "#f1eefd", "#fde3d6", "#d9f4ec"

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


def box(ax, x, y, w, h, text="", fc="white", ec=INK_2, color=INK, fs=11, lw=1.2, weight="normal", r=0.06, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def sample_sevens():
    """MNIST 시험 데이터의 첫 번째 7과, Speech Commands 시험 데이터에서 소리가 가장 또렷한 'seven' 하나."""
    from llmstudy.data import load_mnist, load_speech_commands
    images, labels = load_mnist("test")
    image = images[np.flatnonzero(labels == 7)[0]]
    waves, _, _ = load_speech_commands(("seven",), split="test")
    wave = waves[np.argmax(np.abs(waves.astype(np.float32)).mean(1))].astype(np.float32) / 32768
    return image, wave


# ---------------------------------------------------------------------------
def fig01_factory():
    """만능 조립 공장: 재료마다 입구(토큰화)는 다르지만, 규격 상자에 담긴 뒤에는 같은 몸통을 지난다."""
    image, wave = sample_sevens()
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(1.05, 5.95, "재료", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(3.55, 5.95, "입구 — 자르기(토큰화)", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(6.35, 5.95, "규격 상자(토큰 벡터)의 줄", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(9.25, 5.95, "몸통", ha="center", fontsize=12, color=INK, weight="bold")
    ax.text(11.75, 5.95, "출구 — 헤드", ha="center", fontsize=12, color=INK, weight="bold")

    rows = [
        (4.75, TEXT_C, TEXT_SOFT, "글", "서브워드로 자르기\n(BPE, 1.2)", 7, "다음 토큰 맞히기\n(2.8 GPT)"),
        (2.95, IMAGE_C, IMAGE_SOFT, "그림", "7×7픽셀 조각으로 자르기\n(패치, 2.2)", 16, "'7'로 분류\n(2.2 ViT)"),
        (1.15, SOUND_C, SOUND_SOFT, "소리", "10ms씩 밀며 자르기\n(프레임, 2.5)", 98, "글자로 받아쓰기\n(2.6 음성 인식)"),
    ]
    labels = {"글": "토큰 7개 (▁손 / 으로 / ▁쓴 / ▁7 / 을 / ▁읽어 / ▁줘)", "그림": "토큰 16개 (4×4 조각)", "소리": "토큰 98개 (1초)"}
    for y, col, soft, name, cut, n_tok, head in rows:
        # 재료
        box(ax, 0.15, y - 0.65, 1.8, 1.3, fc=soft, ec=col, lw=1.4, r=0.05)
        ax.text(0.28, y + 0.47, name, fontsize=10, color=col, weight="bold", va="center")
        if name == "글":
            ax.text(1.05, y - 0.08, "\"손으로 쓴\n7을 읽어 줘\"", ha="center", va="center", fontsize=10, color=INK)
        elif name == "그림":
            ax.imshow(image, cmap="gray_r", extent=(0.7, 1.45, y - 0.55, y + 0.35), zorder=3)
            ax.text(1.62, y - 0.42, "28×28", fontsize=8, color=INK_2, ha="center")
        else:
            t = np.linspace(0.3, 1.85, len(wave))
            ax.plot(t, y + 0.05 + wave / (np.abs(wave).max() + 1e-6) * 0.3, color=col, lw=0.4)
            ax.text(1.85, y + 0.47, "\"seven\"", fontsize=9, color=INK, ha="right", va="center")
            ax.text(1.05, y - 0.62, "1초 = 숫자 16,000개", fontsize=8, color=INK_2, ha="center", va="bottom")
        arrow(ax, (2.0, y), (2.35, y))
        # 입구
        box(ax, 2.4, y - 0.45, 2.3, 0.9, cut, fc="white", ec=col, fs=9.5, lw=1.3)
        arrow(ax, (4.75, y), (5.05, y))
        # 규격 상자 줄
        shown = min(n_tok, 18)
        size, gap = (0.28, 0.06) if n_tok < 10 else (0.115, 0.03)
        for k in range(shown):
            x0 = 5.15 + k * (size + gap)
            ax.add_patch(plt.Rectangle((x0, y - 0.32), size, 0.64, fc=col, ec="white", lw=0.6))
        if shown < n_tok:
            ax.text(5.15 + shown * (size + gap) + 0.02, y, "…", fontsize=12, color=col, va="center")
        ax.text(5.15, y - 0.58, labels[name], fontsize=8.5, color=INK_2)
        arrow(ax, (8.15, y), (8.45, y), color=col)
        # 출구
        box(ax, 10.55, y - 0.45, 2.35, 0.9, head, fc=soft, ec=col, fs=9.5, lw=1.3)

    # 몸통
    box(ax, 8.5, 0.35, 1.5, 5.25, fc=NEUTRAL_FILL, ec=INK, lw=1.6, r=0.08)
    ax.text(9.25, 3.25, "트랜스포머\n블록\n×N", ha="center", va="center", fontsize=13, color=INK, weight="bold")
    ax.text(9.25, 0.62, "1.10의 그 블록\n(셀프 어텐션 +\n피드포워드)", ha="center", va="bottom", fontsize=8.5, color=INK_2)
    for y, col, *_ in rows:
        arrow(ax, (10.05, y), (10.5, y), color=col)

    # 규격 상자 설명
    ax.text(6.35, 0.05, "상자는 모두 같은 규격: 길이 d의 벡터 하나.  몸통은 상자에 무엇이 담겼는지 모릅니다.",
            ha="center", fontsize=10, color=INK)
    save(fig, "fig01_factory.png")


# ---------------------------------------------------------------------------
def fig03_inductive_bias():
    """CNN·RNN·트랜스포머가 미리 품은 가정(귀납 편향)을 연결 모양으로 비교."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.0))
    for ax in axes:
        ax.set_xlim(0, 6)
        ax.set_ylim(-1.7, 6)
        ax.set_aspect("equal")
        ax.axis("off")

    # CNN: 격자와 3×3 창
    ax = axes[0]
    ax.set_title("CNN (2.1)", fontsize=13, color=INK, weight="bold")
    for i in range(6):
        for j in range(6):
            inside = 1 <= i <= 3 and 2 <= j <= 4
            ax.add_patch(plt.Rectangle((j * 0.8 + 0.6, 5.1 - i * 0.8), 0.74, 0.74, fc=IMAGE_SOFT if inside else NEUTRAL_FILL,
                                       ec=IMAGE_C if inside else "white", lw=1.2))
    ax.add_patch(plt.Rectangle((2.2, 2.7), 2.34, 2.34, fill=False, ec=IMAGE_C, lw=2.2))
    ax.text(3.0, 0.75, "한 번에 이웃 3×3칸만 보고,\n같은 필터로 그림 전체를 훑습니다", ha="center", va="center", fontsize=10, color=INK)
    ax.text(3.0, -0.85, "가정: 가까운 픽셀끼리 관련이 깊다\n(지역성), 위치가 달라도 같은 모양은\n같은 방법으로 알아본다(가중치 공유)",
            ha="center", va="center", fontsize=9.5, color=INK_2)

    # RNN: 사슬
    ax = axes[1]
    ax.set_title("RNN (1.5)", fontsize=13, color=INK, weight="bold")
    xs = np.linspace(0.6, 5.4, 6)
    for k, x in enumerate(xs):
        ax.add_patch(Circle((x, 3.4), 0.32, fc=TEXT_SOFT, ec=TEXT_C, lw=1.4))
        ax.text(x, 3.4, f"{k + 1}", ha="center", va="center", fontsize=10, color=INK)
        if k:
            arrow(ax, (xs[k - 1] + 0.34, 3.4), (x - 0.34, 3.4), color=TEXT_C, lw=1.6)
    arrow(ax, (xs[0] + 0.2, 3.85), (xs[-1] - 0.2, 3.85), color=FADED, lw=1.0, ls="--",
          connectionstyle="arc3,rad=-0.35")
    ax.text(3.0, 5.1, "첫 토큰의 정보는 다섯 걸음을 건너야\n마지막 토큰에 닿습니다", ha="center", va="center", fontsize=9.5,
            color=INK_2)
    ax.text(3.0, 0.75, "토큰을 하나씩 차례대로 읽으며\n메모를 다음 걸음으로 넘깁니다", ha="center", va="center", fontsize=10, color=INK)
    ax.text(3.0, -0.85, "가정: 데이터는 차례가 있는 줄이고,\n가까운 과거가 먼 과거보다 중요하다",
            ha="center", va="center", fontsize=9.5, color=INK_2)

    # 트랜스포머: 모두 연결
    ax = axes[2]
    ax.set_title("트랜스포머 (1.10)", fontsize=13, color=INK, weight="bold")
    ang = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 7)[:-1]
    pts = [(3.0 + 1.75 * np.cos(a), 3.3 + 1.75 * np.sin(a)) for a in ang]
    for a in range(6):
        for b in range(a + 1, 6):
            ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=INK_2, lw=0.9, alpha=0.7)
    for k, (x, y) in enumerate(pts):
        ax.add_patch(Circle((x, y), 0.32, fc=NEUTRAL_FILL, ec=INK, lw=1.4, zorder=3))
        ax.text(x, y, f"{k + 1}", ha="center", va="center", fontsize=10, color=INK, zorder=4)
    ax.text(3.0, 0.75, "모든 토큰이 모든 토큰을 한 걸음에 봅니다.\n토큰에 무엇이 담겼는지는 묻지 않습니다", ha="center", va="center",
            fontsize=10, color=INK)
    ax.text(3.0, -0.85, "가정이 거의 없다: 누가 누구와 관련 있는지,\n순서와 거리가 중요한지는 데이터에서 배운다",
            ha="center", va="center", fontsize=9.5, color=INK_2)

    fig.text(0.5, -0.04, "가정이 많을수록 적은 데이터로도 빨리 배우고, 가정이 적을수록 데이터가 많을 때 더 멀리 갑니다.",
             ha="center", fontsize=11.5, color=INK)
    plt.tight_layout()
    save(fig, "fig03_inductive_bias.png")


# ---------------------------------------------------------------------------
EVENTS = [
    # (연, 월, 갈래, 이름, 설명)
    (2017, 6, 0, "트랜스포머", "번역"),
    (2018, 6, 0, "GPT", "다음 토큰"),
    (2018, 10, 0, "BERT", "빈칸 채우기"),
    (2020, 5, 0, "GPT-3", "1,750억 매개변수"),
    (2022, 11, 0, "ChatGPT", "대화"),
    (2020, 5, 1, "DETR", "물체 찾기"),
    (2020, 10, 1, "ViT", "그림 = 조각의 문장"),
    (2021, 3, 1, "Swin", "창 나눠 보기"),
    (2021, 11, 1, "MAE", "가린 조각 맞히기"),
    (2023, 4, 1, "SAM", "무엇이든 분할"),
    (2020, 5, 2, "Conformer", "음성 인식"),
    (2020, 6, 2, "wav2vec 2.0", "가린 소리 맞히기"),
    (2022, 9, 2, "Whisper", "68만 시간 받아쓰기"),
    (2023, 1, 2, "VALL-E", "소리 토큰으로 말하기"),
    (2021, 1, 3, "CLIP · DALL·E", "그림과 글을 잇다"),
    (2022, 12, 3, "DiT", "확산 모델의 몸통"),
    (2023, 4, 3, "LLaVA", "보고 답하는 LLM"),
    (2024, 5, 3, "GPT-4o", "글·그림·소리 한 모델"),
]
LANES = [("글", TEXT_C, TEXT_SOFT), ("그림", IMAGE_C, IMAGE_SOFT), ("소리", SOUND_C, SOUND_SOFT),
         ("생성·멀티모달", INK, NEUTRAL_FILL)]


def fig05_timeline():
    """2017년 이후 트랜스포머가 글에서 그림·소리·생성으로 퍼져 나간 연표."""
    fig, ax = plt.subplots(figsize=(13.5, 7.0))
    ax.set_xlim(2016.4, 2025.5)
    ax.set_ylim(-0.75, 5.35)
    ax.axis("off")
    step = 1.38
    for year in range(2017, 2026):
        ax.axvline(year, ymin=0.08, color=NEUTRAL_FILL, lw=1.0, zorder=0)
    for year in range(2017, 2025):
        ax.text(year + 0.5, -0.55, str(year), ha="center", fontsize=10.5, color=INK_2)
    for lane, (name, col, soft) in enumerate(LANES):
        yc = 4.6 - lane * step
        ax.add_patch(plt.Rectangle((2017, yc - 0.62), 8.0, 1.24, fc=soft, ec="none", zorder=0, alpha=0.6))
        ax.text(2016.92, yc, name, ha="right", va="center", fontsize=11.5, color=col, weight="bold")
    last_x = {}
    for year, month, lane, name, desc in sorted(EVENTS, key=lambda e: (e[2], e[0], e[1])):
        x = year + (month - 0.5) / 12
        yc = 4.6 - lane * step
        prev = last_x.get(lane)
        up = True if prev is None or x - prev[0] > 0.95 else not prev[1]   # 가까운 사건은 위아래로 엇갈려 놓기
        last_x[lane] = (x, up)
        col = LANES[lane][1]
        ax.plot(x, yc, "o", ms=7, color=col, zorder=3)
        sign = 1 if up else -1
        va = "bottom" if up else "top"
        ax.text(x, yc + sign * 0.12, name, fontsize=10, color=INK, weight="bold", va=va, ha="left")
        ax.text(x, yc + sign * 0.36, desc, fontsize=8.3, color=INK_2, va=va, ha="left")
    save(fig, "fig05_timeline.png")


# ---------------------------------------------------------------------------
def fig07_act2_map():
    """2막 지도: 프롤로그에서 세 노선(그림·소리·생성)으로 갈라졌다가 에필로그에서 다시 만난다."""
    fig, ax = plt.subplots(figsize=(14.5, 6.6))
    ax.set_xlim(0, 15.6)
    ax.set_ylim(0.2, 6.6)
    ax.axis("off")

    start, end = (2.3, 3.3), (13.3, 3.3)
    lines = [
        ("1부 그림", IMAGE_C, IMAGE_SOFT, 5.3, [("2.1", "CNN", "픽셀 격자"), ("2.2", "ViT", "그림 → 조각의 문장"),
                                             ("2.3", "MAE", "가린 조각 맞히기"), ("2.4", "CLIP", "그림과 글의 짝")]),
        ("2부 소리", SOUND_C, SOUND_SOFT, 3.3, [("2.5", "스펙트로그램", "소리 → 프레임"), ("2.6", "음성 인식", "소리 → 글"),
                                             ("2.7", "음성 합성", "글 → 소리 토큰")]),
        ("3부 생성", TEXT_C, TEXT_SOFT, 1.3, [("2.8", "GPT", "다음 토큰"), ("2.9", "현대 LLM", "부품 개량"),
                                           ("2.10", "AI 정렬", "사람이 고른 답"), ("2.11", "LoRA·RAG", "가볍게 고쳐 쓰기"),
                                           ("2.12", "확산·DiT", "잡음 맞히며 그리기")]),
    ]
    for name, col, soft, y, stations in lines:
        xs = np.linspace(5.15, 11.45, len(stations))
        ax.plot([start[0], 3.3, 12.3, end[0]], [start[1], y, y, end[1]], color=col, lw=5, solid_joinstyle="round",
                solid_capstyle="round", zorder=1)
        ax.text(3.4, y - 0.42, name, fontsize=11.5, color=col, weight="bold", va="top")
        for x, (num, title, sub) in zip(xs, stations):
            fc = IMAGE_SOFT if num == "2.12" else "white"
            ec = IMAGE_C if num == "2.12" else col
            ax.add_patch(Circle((x, y), 0.22, fc=fc, ec=ec, lw=2.4, zorder=3))
            ax.text(x, y + 0.36, f"{num} {title}", ha="center", fontsize=10, color=INK, weight="bold")
            ax.text(x, y - 0.4, sub, ha="center", va="top", fontsize=8.8, color=INK_2)
    ax.add_patch(Circle(start, 0.42, fc=NEUTRAL_FILL, ec=INK, lw=2.4, zorder=4))
    ax.add_patch(Circle(end, 0.42, fc=NEUTRAL_FILL, ec=INK, lw=2.4, zorder=4))
    ax.text(start[0] - 0.6, start[1], "2.0 프롤로그\n모든 것은 토큰", ha="right", va="center", fontsize=10, color=INK,
            weight="bold")
    ax.text(end[0] + 0.6, end[1], "2.13 에필로그\n보고·듣고·답하기", ha="left", va="center", fontsize=10, color=INK,
            weight="bold")
    ax.text(7.8, 6.35, "1.10의 트랜스포머 블록 하나가 세 노선을 모두 달립니다. 노선마다 다른 것은 입구(토큰)와 목표(무엇을 맞히게 하나)입니다.",
            ha="center", fontsize=10.5, color=INK)
    save(fig, "fig07_act2_map.png")


if __name__ == "__main__":
    fig01_factory()
    fig03_inductive_bias()
    fig05_timeline()
    fig07_act2_map()
