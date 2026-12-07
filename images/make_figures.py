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


def fig02_act1_chain():
    """1막의 줄거리: 앞 모델이 남긴 문제를 다음 모델이 푼다.

    같은 크기의 상자 열 개를 다섯 개씩 두 줄로 놓는다. 화살표가 뜻하는 '앞 모델의 한계'는 화살표 바로 위,
    상자 사이 칸의 가운데에 적는다. 웹 페이지의 좁은 본문 폭에서도 읽히도록 그림 폭을 줄이고 글자를 키웠다.
    """
    nodes = [("1.1", "규칙 기반", "1950~1980년대"), ("1.1", "통계 n-gram", "1990년대~"),
             ("1.4", "신경망 언어 모델\nWord2Vec", "2003 · 2013"), ("1.5", "RNN", "1990 · 2010"),
             ("1.6", "LSTM · GRU", "1997 · 2014"), ("1.7", "Seq2Seq", "2014"), ("1.8", "어텐션", "2014"),
             ("1.9 · 1.10", "트랜스포머", "2017"), ("1.11", "사전학습\nELMo·GPT·BERT", "2018"),
             ("2.0~2.13", "2막: 이미지, 음성,\n생성, 멀티모달", "2020~")]
    problems = ["규칙을 다\n적을 수 없다", "처음 보는 조합에 약하다\n(희소성)", "단어 순서와\n문맥을 모른다",
                "긴 문장의 앞부분을 잊는다\n(기울기 소실)", "길이가 다른 문장으로 바꿀 수 없다",
                "문장 전체를 벡터 하나에\n담기 벅차다(병목)", "RNN이라 느리고\n병렬화가 어렵다",
                "과제마다 처음부터\n학습한다", ""]
    W, H, STEP, X0 = 1.85, 1.15, 2.4, 0.1          # 모든 상자는 같은 크기
    rows_y = [3.3, 0.75]                           # 두 줄의 상자 가운데 높이
    fig, ax = plt.subplots(figsize=(11.6, 4.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0.1, 4.6)
    ax.axis("off")
    centers = []
    for k, (ch, name, year) in enumerate(nodes):
        row, col = divmod(k, 5)
        x, cy = X0 + col * STEP, rows_y[row]
        if name.startswith("2막"):
            fc, ec, lw, fs = "white", INK, 1.8, 11.5
        elif name in ("트랜스포머",) or name.startswith("사전학습"):
            fc, ec, lw, fs = DATA_SOFT, DATA, 1.3, 13
        else:
            fc, ec, lw, fs = NEUTRAL_FILL, INK_2, 1.0, 13
        ax.add_patch(FancyBboxPatch((x, cy - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.07", fc=fc, ec=ec, lw=lw))
        ax.text(x + 0.08, cy + H / 2 - 0.07, ch, ha="left", va="top", fontsize=9, color=INK_2)
        ax.text(x + W / 2, cy + 0.04, name, ha="center", va="center", fontsize=fs, weight="bold", color=INK, linespacing=1.1)
        ax.text(x + W / 2, cy - 0.38, year, ha="center", va="center", fontsize=10.5, color=INK_2)
        centers.append((x, cy))
    for k, text in enumerate(problems):
        (x1, y1), (x2, y2) = centers[k], centers[k + 1]
        if y1 == y2:                               # 같은 줄: 옆 상자로. 한계는 화살표 위(상자 윗줄 높이)에 적는다
            ya = y1 + 0.2
            arrow(ax, (x1 + W + 0.05, ya), (x2 - 0.05, ya), color=INK_2, lw=1.6, ms=14)
            ax.text((x1 + W + x2) / 2, y1 + H / 2 + 0.08, text, ha="center", va="bottom", fontsize=11.5, color=INK,
                    linespacing=1.15)
        else:                                      # 첫 줄 끝 → 둘째 줄 처음
            xs, xe, ym = x1 + W / 2, x2 + W / 2, 2.05
            ax.plot([xs, xs, xe], [y1 - H / 2 - 0.04, ym, ym], color=INK_2, lw=1.6, solid_capstyle="round")
            arrow(ax, (xe, ym), (xe, y2 + H / 2 + 0.05), color=INK_2, lw=1.6, ms=14)
            ax.text((xs + xe) / 2, ym + 0.08, text, ha="center", va="bottom", fontsize=11.5, color=INK)
    save(fig, "fig02_act1_chain.png")

if __name__ == "__main__":
    fig01_course_map()
    fig02_act1_chain()
