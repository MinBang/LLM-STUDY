"""2.13 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/ch13-epilogue-multimodal/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다. 실습 결과 그림은 노트북 01~02가 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 그림은 주황, 소리는 초록, 글(뇌)은 보라입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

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
    "font.size": 11, "axes.titlesize": 12, "axes.titlecolor": INK,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text, fc, ec=INK_2, fs=10, color=INK, weight="normal", lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def tokens(ax, x, y, n, fc, ec, w=0.22, h=0.32, gap=0.04, labels=None, fs=8):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h, fc=fc, ec=ec, lw=0.8))
        if labels:
            ax.text(x + i * (w + gap) + w / 2, y + h / 2, labels[i], ha="center", va="center", fontsize=fs, color=INK)
    return x + n * (w + gap)


def fig01_llava():
    """LLaVA 구조: 눈(그림 인코더) → 통역 케이블(프로젝터) → 뇌(LLM), 그리고 뇌에 들어가는 토큰 줄."""
    fig, ax = plt.subplots(figsize=(11.6, 5.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    ax.text(0.2, 5.3, "LLaVA: 눈(그림 인코더)과 뇌(LLM) 사이에 통역 케이블(프로젝터) 하나", fontsize=14, weight="bold")
    # 그림
    ax.add_patch(Rectangle((0.3, 2.9), 1.3, 1.3, fc=ACCENT_SOFT, ec=ACCENT, lw=1.2))
    ax.text(0.95, 3.55, "그림", ha="center", va="center", fontsize=11)
    box(ax, 2.1, 2.8, 2.0, 1.5, "눈\n그림 인코더\n(CLIP의 ViT, 2.4)\n얼려 둔다", NEUTRAL_FILL, fs=10)
    box(ax, 4.7, 3.0, 1.8, 1.1, "통역 케이블\n프로젝터 W\n(선형층 또는 MLP)", ACCENT_SOFT, ACCENT, fs=10, lw=1.4)
    box(ax, 7.6, 2.6, 3.4, 1.9, "뇌\nLLM(2.8의 GPT)\n다음 토큰 맞히기", DATA_SOFT, DATA, fs=11, lw=1.4)
    arrow(ax, (1.6, 3.55), (2.1, 3.55))
    arrow(ax, (4.1, 3.55), (4.7, 3.55))
    ax.text(4.4, 3.75, "Z_v", ha="center", fontsize=9, color=INK_2)
    # 토큰 줄
    y = 1.25
    ax.text(0.3, y + 0.75, "뇌에 들어가는 한 줄", fontsize=10, color=INK_2)
    x = tokens(ax, 0.3, y, 8, ACCENT_SOFT, ACCENT, labels=["▦"] * 8)
    ax.text(0.3 + 4 * 0.26, y - 0.3, "그림 토큰 H_v = W·Z_v", ha="center", fontsize=9, color=ACCENT)
    x = tokens(ax, x + 0.15, y, 9, DATA_SOFT, DATA, labels=list("이숫자에2를더하") + ["…"], w=0.28)
    ax.text(x - 9 * 0.32 / 2 - 0.1, y - 0.3, "질문 토큰 E(x)", ha="center", fontsize=9, color=DATA)
    x2 = tokens(ax, x + 0.15, y, 4, "white", DATA, labels=list("9입니다")[:3] + ["…"], w=0.28)
    ax.text((x + x2) / 2 + 0.07, y - 0.3, "답 토큰(이것만 맞히게 학습)", ha="center", fontsize=9, color=INK)
    arrow(ax, (5.6, 3.0), (2.0, 1.65), color=ACCENT, lw=1.2, connectionstyle="arc3,rad=0.15")
    arrow(ax, (x2 + 0.2, y + 0.16), (8.8, 2.55), color=DATA, lw=1.2, connectionstyle="arc3,rad=-0.25")
    ax.text(0.3, 0.25, "그림은 '외국어 단어'처럼 뇌의 단어 임베딩과 같은 차원의 벡터 몇 개가 되어 글 사이에 끼어든다. 뇌는 그것을 단어처럼 읽는다.",
            fontsize=10, color=INK_2)
    save(fig, "fig01_llava.png")


def fig02_four_ways():
    """그림과 글을 잇는 네 가지 방식."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))
    for ax in axes:
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4.6)
        ax.axis("off")
    # ① 듀얼 인코더
    ax = axes[0]
    ax.text(2, 4.35, "① 듀얼 인코더", ha="center", fontsize=12, weight="bold")
    ax.text(2, 4.0, "CLIP(2021, 2.4)", ha="center", fontsize=9.5, color=INK_2)
    box(ax, 0.2, 2.2, 1.4, 0.8, "그림 인코더", ACCENT_SOFT, ACCENT, fs=9.5)
    box(ax, 2.4, 2.2, 1.4, 0.8, "글 인코더", DATA_SOFT, DATA, fs=9.5)
    box(ax, 1.1, 0.9, 1.8, 0.7, "같은 공간에서\n코사인 유사도", NEUTRAL_FILL, fs=9)
    arrow(ax, (0.9, 2.2), (1.6, 1.6), ms=9)
    arrow(ax, (3.1, 2.2), (2.4, 1.6), ms=9)
    ax.text(2, 0.35, "찾기·분류는 잘하지만 글을 쓰지는 못한다", ha="center", fontsize=9, color=ACCENT)
    # ② 크로스 어텐션
    ax = axes[1]
    ax.text(2, 4.35, "② 크로스 어텐션으로 끼워 넣기", ha="center", fontsize=12, weight="bold")
    ax.text(2, 4.0, "Flamingo(2022)", ha="center", fontsize=9.5, color=INK_2)
    box(ax, 0.15, 2.0, 1.2, 0.9, "그림 인코더\n+ 리샘플러", ACCENT_SOFT, ACCENT, fs=9)
    for i in range(3):
        box(ax, 2.0, 1.0 + i * 0.95, 1.8, 0.4, "LLM 층(얼림)", DATA_SOFT, DATA, fs=8.5)
        if i < 2:
            box(ax, 2.0, 1.45 + i * 0.95, 1.8, 0.4, "게이트 크로스 어텐션", "white", ACCENT, fs=8.5)
            arrow(ax, (1.35, 2.45), (2.0, 1.65 + i * 0.95), color=ACCENT, lw=1.0, ms=8)
    ax.text(2, 0.35, "LLM 층 사이에 새 층을 넣어 그림을 읽는다", ha="center", fontsize=9, color=INK_2)
    # ③ 프로젝터
    ax = axes[2]
    ax.text(2, 4.35, "③ 프로젝터로 잇기", ha="center", fontsize=12, weight="bold")
    ax.text(2, 4.0, "BLIP-2 · LLaVA(2023), 이 장의 실습", ha="center", fontsize=9.5, color=INK_2)
    box(ax, 0.15, 2.6, 1.3, 0.8, "그림 인코더", ACCENT_SOFT, ACCENT, fs=9.5)
    box(ax, 1.75, 2.7, 1.1, 0.6, "프로젝터", "white", ACCENT, fs=9.5, lw=1.4)
    arrow(ax, (1.45, 3.0), (1.75, 3.0), ms=9)
    box(ax, 0.6, 1.0, 2.8, 0.8, "LLM: [그림 토큰] + [글 토큰]", DATA_SOFT, DATA, fs=9.5)
    arrow(ax, (2.3, 2.7), (2.0, 1.8), ms=9, color=ACCENT)
    ax.text(2, 0.35, "가장 단순하고 오늘날 가장 널리 쓴다", ha="center", fontsize=9, color=GOOD)
    # ④ 네이티브
    ax = axes[3]
    ax.text(2, 4.35, "④ 네이티브 멀티모달", ha="center", fontsize=12, weight="bold")
    ax.text(2, 4.0, "Chameleon · Gemini · GPT-4o(2023~)", ha="center", fontsize=9.5, color=INK_2)
    tokens(ax, 0.3, 2.75, 4, ACCENT_SOFT, ACCENT, w=0.28, h=0.36)
    tokens(ax, 1.62, 2.75, 3, GOOD_SOFT, GOOD, w=0.28, h=0.36)
    tokens(ax, 2.66, 2.75, 4, DATA_SOFT, DATA, w=0.28, h=0.36)
    box(ax, 0.3, 1.1, 3.4, 0.9, "처음부터 함께 학습한 트랜스포머 하나\n그림·소리·글 토큰을 읽고 쓴다", NEUTRAL_FILL, fs=9.5)
    arrow(ax, (2.0, 2.7), (2.0, 2.0), ms=9)
    ax.text(2, 0.35, "그림·소리도 출력할 수 있다(2.7, 2.12)", ha="center", fontsize=9, color=INK_2)
    plt.tight_layout()
    save(fig, "fig02_four_ways.png")


def fig03_two_stages():
    """LLaVA의 두 단계 학습: 무엇을 얼리고 무엇을 학습하나."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, (title, sub, llm_train, data) in zip(axes, [
        ("1단계: 맞추기(특징 정렬)", "그림과 짧은 설명 글(LLaVA 약 60만 쌍) · 이 장 실습: '무슨 숫자인가요?'만", False,
         "그림 + '무슨 숫자인가요?' → '7입니다.'"),
        ("2단계: 시각 지시 학습", "그림에 관한 질문과 답(LLaVA 약 16만 개, GPT-4가 지음) · 이 장 실습: 질문 여섯 종류", True,
         "그림 + '이 숫자에 2를 더하면?' → '9입니다.'"),
    ]):
        ax.set_xlim(0, 6.4)
        ax.set_ylim(0, 3.8)
        ax.axis("off")
        ax.text(0.1, 3.5, title, fontsize=13, weight="bold")
        ax.text(0.1, 3.1, sub, fontsize=9, color=INK_2)
        box(ax, 0.1, 1.4, 1.6, 1.0, "그림 인코더\n얼림", NEUTRAL_FILL, FADED, fs=10, color=INK_2, ls="--")
        box(ax, 2.1, 1.55, 1.3, 0.7, "프로젝터\n학습", ACCENT_SOFT, ACCENT, fs=10, lw=1.6)
        if llm_train:
            box(ax, 3.8, 1.3, 2.4, 1.2, "LLM\n학습", DATA_SOFT, DATA, fs=11, lw=1.6)
        else:
            box(ax, 3.8, 1.3, 2.4, 1.2, "LLM\n얼림", NEUTRAL_FILL, FADED, fs=11, color=INK_2, ls="--")
        arrow(ax, (1.7, 1.9), (2.1, 1.9), ms=10)
        arrow(ax, (3.4, 1.9), (3.8, 1.9), ms=10)
        ax.text(0.1, 0.6, "예: " + data, fontsize=10, color=INK)
    fig.text(0.5, -0.02, "실선 = 학습하는 부분, 점선 = 얼려 두는 부분. 1단계는 그림 토큰을 LLM의 단어 공간에 맞추고, 2단계는 지시를 따르는 법을 가르친다.",
             ha="center", fontsize=9.5, color=INK_2)
    plt.tight_layout()
    save(fig, "fig03_two_stages.png")


def fig04_mini():
    """이 장의 미니 멀티모달 모델: 눈(2.4) + 귀(2.5) + 뇌(2.8)."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.text(0.2, 4.9, "이 장의 미니 멀티모달 모델: 2막의 부품을 이어 붙인다", fontsize=14, weight="bold")
    box(ax, 0.2, 3.3, 1.5, 0.9, "손글씨 7\n28 × 28", ACCENT_SOFT, ACCENT, fs=9.5)
    box(ax, 2.1, 3.3, 2.2, 0.9, "눈: 미니 CLIP의 ViT(2.4)\n토큰 17개 × 64차원 · 얼림", NEUTRAL_FILL, fs=9)
    box(ax, 4.7, 3.4, 1.5, 0.7, "프로젝터(그림)", "white", ACCENT, fs=9, lw=1.4)
    box(ax, 0.2, 1.9, 1.5, 0.9, "'seven' 소리\n1초", GOOD_SOFT, GOOD, fs=9.5)
    box(ax, 2.1, 1.9, 2.2, 0.9, "귀: 소리 트랜스포머(2.5)\n토큰 25개 × 64차원 · 얼림", NEUTRAL_FILL, fs=9)
    box(ax, 4.7, 2.0, 1.5, 0.7, "프로젝터(소리)", "white", GOOD, fs=9, lw=1.4)
    for yy in (3.75, 2.35):
        arrow(ax, (1.7, yy), (2.1, yy), ms=10)
        arrow(ax, (4.3, yy), (4.7, yy), ms=10)
    box(ax, 7.0, 1.8, 5.8, 2.6, "", DATA_SOFT, DATA, lw=1.4)
    ax.text(9.9, 4.1, "뇌: 글자 단위 미니 GPT(2.8) · 128차원, 4층", ha="center", fontsize=10.5, weight="bold", color=DATA)
    ax.text(9.9, 3.75, "글로만 미리 배운 것: '입력: 일곱 / 질문: 이 숫자에 2를 더하면? / 답: 9입니다.'", ha="center", fontsize=9, color=INK)
    y = 2.6
    x = tokens(ax, 7.2, y, 3, "white", DATA, labels=list("입력:"), w=0.26)
    x = tokens(ax, x + 0.05, y, 5, ACCENT_SOFT, ACCENT, w=0.2, labels=["▦"] * 4 + ["…"])
    ax.text(x + 0.05, y + 0.16, "또는", fontsize=8, color=INK_2, va="center")
    x = tokens(ax, x + 0.45, y, 4, GOOD_SOFT, GOOD, w=0.2, labels=["♪"] * 3 + ["…"])
    x = tokens(ax, x + 0.1, y, 6, "white", DATA, labels=list("질문:…답:"), w=0.26)
    ax.text(9.9, 2.1, "숫자 이름이 있던 자리에 그림이나 소리의 토큰이 들어간다", ha="center", fontsize=9, color=INK_2)
    arrow(ax, (6.2, 3.75), (7.0, 3.1), color=ACCENT)
    arrow(ax, (6.2, 2.35), (7.0, 2.7), color=GOOD)
    ax.text(0.2, 1.1, "1단계(맞추기): 프로젝터만, '무슨 숫자인가요?'만 학습  →  한 번도 가르치지 않은 '더하기', '짝수·홀수', '영어 이름'을 물어본다", fontsize=10)
    ax.text(0.2, 0.6, "2단계(지시 학습): 프로젝터와 뇌를 함께, 질문 여섯 종류(그림에는 획의 굵기와 기울기도) 학습  →  글 능력을 잊는지도 본다", fontsize=10)
    save(fig, "fig04_mini_vlm.png")


def fig05_course_map():
    """0막, 1막, 2막을 한 장에: 강의 전체 지도(저장소 첫 화면의 images/fig01_course_map.png와 같은 그림)."""
    fig, ax = plt.subplots(figsize=(15, 10.2))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    ax.text(0.2, 9.8, "강의 전체 지도: 0막에서 2막까지", fontsize=16, weight="bold")

    # 0막: 1·2막의 바탕이 되는 수학
    act0 = [("0.1", "벡터"), ("0.2", "내적"), ("0.3", "행렬"), ("0.4", "지수·로그"), ("0.5", "미분"), ("0.6", "확률"), ("0.7", "정보이론"),
            ("0.8", "파동·회전")]
    ax.text(0.2, 9.15, "0막. 그림으로 이해하는 수학", fontsize=12, weight="bold", color=INK_2)
    for i, (n, t) in enumerate(act0):
        box(ax, 0.2 + i * 1.83, 8.2, 1.68, 0.7, f"{n}\n{t}", "white", INK_2, fs=9.5, ls="--")
    ax.text(0.2, 7.85, "1·2막에 나오는 수학을 그림과 공간 감각으로 먼저 익힌다: 벡터는 화살표, 미분은 언덕의 경사, 확률은 넓이, 정보는 스무고개의 질문 수", fontsize=9.8,
            color=INK_2)
    arrow(ax, (7.5, 7.7), (7.5, 7.32), color=INK_2, lw=1.2, ms=10, ls="--")

    # 1막
    act1 = [("1.1", "n-gram"), ("1.2", "토큰화"), ("1.3", "신경망"), ("1.4", "임베딩"), ("1.5", "RNN"), ("1.6", "LSTM·GRU"),
            ("1.7", "Seq2Seq"), ("1.8", "어텐션"), ("1.9", "셀프 어텐션"), ("1.10", "트랜스포머"), ("1.11", "BERT·GPT")]
    ax.text(0.2, 7.0, "1막. 단어에서 트랜스포머까지", fontsize=12, weight="bold", color=DATA)
    for i, (n, t) in enumerate(act1):
        x = 0.2 + i * 1.33
        hi = n in ("1.10", "1.11")
        box(ax, x, 6.05, 1.2, 0.7, f"{n}\n{t}", DATA_SOFT if hi else NEUTRAL_FILL, DATA if hi else INK_2, fs=8.8)
        if i:
            arrow(ax, (x - 0.13, 6.4), (x, 6.4), ms=8, lw=1.0)
    ax.text(0.2, 5.68, "글을 숫자로 바꾸는 법(토큰·임베딩)에서 출발해, 순서를 기억하는 RNN과 어디를 볼지 고르는 어텐션을 거쳐 트랜스포머에 이른다.",
            fontsize=9.5, color=INK_2)
    ax.text(0.2, 5.36, "감성 분류·번역·글 생성은 장마다 새 도구로 다시 풀며 점수를 비교한다.", fontsize=9.5, color=INK_2)

    # 2막
    arrow(ax, (13.9, 6.05), (9.4, 4.72), color=DATA, lw=1.6, connectionstyle="arc3,rad=-0.15")
    box(ax, 5.6, 4.4, 3.8, 0.65, "2.0 프롤로그 — 모든 것은 토큰이다", DATA_SOFT, DATA, fs=10, weight="bold")
    ax.text(0.2, 4.9, "2막. 트랜스포머, 언어를 넘어서", fontsize=12, weight="bold", color=INK)
    parts = [
        ("1부 이미지", ACCENT_SOFT, ACCENT, [("2.1", "CNN"), ("2.2", "ViT"), ("2.3", "MAE·DINO"), ("2.4", "CLIP")], 0.2),
        ("2부 음성", GOOD_SOFT, GOOD, [("2.5", "스펙트로그램"), ("2.6", "음성 인식"), ("2.7", "음성 합성")], 5.2),
        ("3부 생성", DATA_SOFT, DATA, [("2.8", "GPT"), ("2.9", "현대 LLM"), ("2.10", "정렬"), ("2.11", "LoRA·RAG"), ("2.12", "확산·DiT")], 9.0),
    ]
    for title, fc, ec, chs, x0 in parts:
        ax.text(x0, 3.8, title, fontsize=11, weight="bold", color=ec)
        for i, (n, t) in enumerate(chs):
            box(ax, x0 + i * 1.18, 2.85, 1.08, 0.7, f"{n}\n{t}", fc, ec, fs=8.6)
        arrow(ax, (7.5, 4.4), (x0 + len(chs) * 0.59, 4.05), color=INK_2, lw=1.0, ms=9)
    box(ax, 5.2, 1.25, 4.6, 0.75, "2.13 에필로그 — 하나의 모델, 모든 감각", NEUTRAL_FILL, INK, fs=10.5, weight="bold", lw=1.6)
    for x0, n in [(0.2, 4), (5.2, 3), (9.0, 5)]:
        arrow(ax, (x0 + n * 0.59, 2.85), (7.5, 2.02), color=INK_2, lw=1.0, ms=9)
    ax.text(0.2, 0.55, "2막을 꿰는 세 가닥의 실: ① 토큰(무엇으로 잘라 넣을까) · ② 목표(무엇을 맞히게 할까) · ③ 만남(그림 7, 소리 seven, 글자 7이 같은 것임을 알까)",
            fontsize=10, color=INK)
    ax.text(0.2, 0.1, "33장 · 실습 노트북 72개 · 장마다 비유 그림, 풀어 쓴 수식, 직접 만들기와 가져다 쓰기", fontsize=10, color=INK_2)
    save(fig, "fig05_course_map.png")


if __name__ == "__main__":
    fig01_llava()
    fig02_four_ways()
    fig03_two_stages()
    fig04_mini()
    fig05_course_map()
