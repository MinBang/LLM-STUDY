"""저장소 첫 화면(README.md)의 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python images/make_figures.py
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"

plt.rcParams.update({"font.family": ["NanumGothic", "DejaVu Sans"], "figure.dpi": 100, "savefig.dpi": 200, "axes.unicode_minus": False})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def arrow(ax, start, end, color=INK_2, lw=1.4, ms=12, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, **kw))


def box(ax, x, y, w, h, text, fc, ec=INK_2, fs=10, color=INK, weight="normal", lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight)


def fig01_course_map():
    """0막, 1막, 2막을 한 장에: 강의 전체 지도."""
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
    save(fig, "fig01_course_map.png")


if __name__ == "__main__":
    fig01_course_map()
