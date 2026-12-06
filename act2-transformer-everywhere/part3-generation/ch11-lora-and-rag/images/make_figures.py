"""2.11 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig04)을 그립니다. 학습과 양자화 결과 그림은 노트북 01이 그립니다.
fig01의 숫자는 매개변수 70억 개, LLaMA 7B의 층 모양(32층, 4096차원, 피드포워드 11008)으로 계산한 값이고 활성값은 뺐습니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 3부(생성)의 주인공 색은 보라입니다.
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
GOOD, GOOD_SOFT = "#00b894", "#d4f3ec"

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


def box(ax, x, y, w, h, text, fc, ec=INK_2, fs=10, color=INK, weight="normal", lw=1.0, round_=True, ha="center", **kw):
    style = "round,pad=0,rounding_size=0.08" if round_ else "square,pad=0"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.12
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=color, weight=weight, **kw)


def lora_params_7b(r=8):
    """LLaMA 7B(32층, 4096차원, 피드포워드 11008)의 선형층 7종에 랭크 r의 LoRA를 붙일 때의 매개변수 수."""
    d, ff, L = 4096, 11008, 32
    attn = 4 * r * (d + d)
    mlp = 3 * r * (d + ff)
    return L * (attn + mlp)


def fig01_memory():
    """매개변수 70억 개 모델을 학습할 때의 메모리(활성값 제외): 전체 미세조정, LoRA, QLoRA."""
    N = 7e9
    n_lora = lora_params_7b(8)
    GB = 1e9
    rows = [("전체 미세조정\n(16비트 + Adam)", [("가중치 16비트", 2 * N), ("기울기 16비트", 2 * N), ("32비트 사본 + Adam 상태", 12 * N)]),
            ("LoRA\n(r = 8, 선형층 7종)", [("얼린 가중치 16비트", 2 * N), ("LoRA 학습(16바이트씩)", 16 * n_lora)]),
            ("QLoRA\n(4비트 + LoRA)", [("얼린 가중치 4비트", 0.5 * N), ("LoRA 학습(16바이트씩)", 16 * n_lora)])]
    colors = {"가중치 16비트": DATA, "기울기 16비트": DATA_SOFT, "32비트 사본 + Adam 상태": ACCENT,
              "얼린 가중치 16비트": FADED, "LoRA 학습(16바이트씩)": ACCENT, "얼린 가중치 4비트": INK_2}
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    for i, (name, parts) in enumerate(rows):
        left = 0
        for label, b in parts:
            w = b / GB
            ax.barh(i, w, left=left, color=colors[label], height=0.55, edgecolor="white")
            if w > 6:
                ax.text(left + w / 2, i, f"{label}\n{w:.0f}GB", ha="center", va="center", fontsize=8.5,
                        color="white" if colors[label] in (DATA, ACCENT, INK_2) else INK)
            left += w
        note = f"  (그 가운데 LoRA 학습 몫 {16 * n_lora / GB:.2f}GB)" if i > 0 else ""
        ax.text(left + 1.5, i, f"{left:.1f}GB{note}", va="center", fontsize=11, weight="bold", color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 130)
    ax.set_xlabel("메모리 (GB, 활성값 제외)")
    ax.set_title(f"매개변수 70억 개 모델을 학습할 때 (LoRA가 학습하는 매개변수는 약 {n_lora / 1e7:.0f},000만 개 = {n_lora / N:.1%})",
                 fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig01_memory.png")


def fig02_lora():
    """LoRA: h = W0 x + B A x. 큰 W0은 얼리고, 얇은 B(d×r)와 A(r×k)만 학습한다."""
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.add_patch(Rectangle((0.3, 0.6), 3.0, 3.0, fc=NEUTRAL_FILL, ec=INK_2, lw=1.2))
    ax.text(1.8, 2.1, "W₀\n4096 × 4096\n= 16,777,216개\n얼림", ha="center", va="center", fontsize=11, color=INK_2)
    ax.text(3.75, 2.1, "+", fontsize=24, ha="center", va="center", color=INK)
    ax.add_patch(Rectangle((4.3, 0.6), 0.28, 3.0, fc=ACCENT_SOFT, ec=ACCENT, lw=1.4))
    ax.text(4.44, 0.35, "B\n4096 × 8", ha="center", va="top", fontsize=9.5, color=ACCENT)
    ax.text(4.85, 2.1, "×", fontsize=18, ha="center", va="center", color=INK)
    ax.add_patch(Rectangle((5.15, 1.95), 3.0, 0.28, fc=ACCENT_SOFT, ec=ACCENT, lw=1.4))
    ax.text(6.65, 2.45, "A  8 × 4096", ha="center", fontsize=9.5, color=ACCENT)
    ax.text(6.65, 1.45, "B 32,768개 + A 32,768개\n= 65,536개만 학습 (256분의 1)", ha="center", va="top", fontsize=10, color=ACCENT)
    ax.text(8.6, 2.1, "=", fontsize=22, ha="center", va="center", color=INK)
    ax.add_patch(Rectangle((9.0, 0.6), 2.7, 3.0, fc="white", ec=DATA, lw=1.4))
    ax.text(10.35, 2.1, "W₀ + (α/r)·BA\n랭크 8인 변화만\n더한 새 가중치", ha="center", va="center", fontsize=10.5, color=DATA)
    ax.text(0.3, 4.25, "LoRA: 변화량 ΔW를 얇은 행렬 두 개의 곱으로", fontsize=12.5, weight="bold", color=INK)
    ax.text(9.0, 0.25, "B는 0에서 시작 → 처음에는 W₀ 그대로", fontsize=9, color=INK_2)
    save(fig, "fig02_lora.png")


def fig03_quantization():
    """absmax 4비트: 가장 큰 절댓값을 7에 맞춘 눈금 15개로 반올림. 큰 값 하나가 끼면 나머지가 뭉개진다."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.6))
    for ax, vals, title in [(axes[0], [0.12, -0.50, 0.03, 0.91, -0.27], "값 다섯 개: 가장 큰 절댓값 0.91을 7에 맞추면 눈금 간격 0.13"),
                            (axes[1], [0.12, -0.50, 0.03, 0.91, -0.27, 9.0], "큰 값 9.0이 하나 끼면: 눈금 간격 1.29, 작은 값 다섯 개가 0과 1로 뭉개진다")]:
        m = max(abs(v) for v in vals)
        step = m / 7
        levels = np.arange(-7, 8) * step
        ax.axhline(0, color=FADED, lw=1)
        for lv in levels:
            ax.plot([lv, lv], [-0.12, 0.12], color=INK_2, lw=1)
        for k, lv in zip(range(-7, 8), levels):
            ax.text(lv, -0.32, f"{k}", ha="center", fontsize=8, color=INK_2)
        for v in vals:
            q = round(v / step) * step
            ax.scatter([v], [0.45], color=DATA, s=30, zorder=3)
            ax.annotate("", (q, 0.12), (v, 0.42), arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1))
        ax.set_xlim(-m * 1.08, m * 1.08)
        ax.set_ylim(-0.5, 0.65)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(title, fontsize=11)
    axes[1].set_xlabel("값 (보라 점: 원래 값, 주황 화살표: 가장 가까운 눈금으로 반올림, 아래 숫자: 4비트 정수)")
    plt.tight_layout()
    save(fig, "fig03_quantization.png")


def fig04_rag():
    """RAG: 문서를 쪼개 임베딩해 두고, 질문과 가까운 청크를 찾아 질문과 함께 넣는다."""
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    ax.text(0.2, 4.9, "검색 증강 생성(RAG): 오픈북 시험처럼, 찾아보고 답한다", fontsize=12.5, weight="bold", color=INK)
    # 미리 해 두는 일
    ax.text(0.2, 4.35, "미리 해 두기", fontsize=10, color=INK_2)
    box(ax, 0.2, 3.2, 2.2, 0.9, "문서 22개\n(앞선 장의 README)", NEUTRAL_FILL, fs=9.5)
    box(ax, 3.0, 3.2, 2.2, 0.9, "청크로 쪼개기\n(600글자 안팎)", NEUTRAL_FILL, fs=9.5)
    box(ax, 5.8, 3.2, 2.2, 0.9, "문장 임베딩\n(e5, 384차원)", DATA_SOFT, DATA, fs=9.5)
    box(ax, 8.6, 3.2, 2.4, 0.9, "벡터 창고\n(청크마다 벡터 하나)", DATA_SOFT, DATA, fs=9.5)
    for x0, x1 in [(2.4, 3.0), (5.2, 5.8), (8.0, 8.6)]:
        arrow(ax, (x0, 3.65), (x1, 3.65))
    # 질문할 때
    ax.text(0.2, 2.45, "질문할 때", fontsize=10, color=INK_2)
    box(ax, 0.2, 1.2, 2.6, 1.0, "질문: 2.9장 LLaMA식\n미니 GPT의 퍼플렉서티는?", "white", INK_2, fs=9.5)
    box(ax, 3.3, 1.2, 1.9, 1.0, "질문도\n임베딩", DATA_SOFT, DATA, fs=9.5)
    box(ax, 5.7, 1.2, 2.3, 1.0, "코사인 유사도가\n가장 큰 청크 3개", ACCENT_SOFT, ACCENT, fs=9.5)
    box(ax, 8.5, 0.95, 2.5, 1.5, "프롬프트\n자료: [2.9 › 8절] …\n결과는 … 13.74 …\n질문: …", "white", ACCENT, fs=9)
    box(ax, 11.4, 1.2, 1.4, 1.0, "LLM\n→ 13.74", GOOD_SOFT, GOOD, fs=10)
    for x0, x1 in [(2.8, 3.3), (5.2, 5.7), (8.0, 8.5), (11.0, 11.4)]:
        arrow(ax, (x0, 1.7), (x1, 1.7))
    arrow(ax, (9.8, 3.2), (6.85, 2.2), color=DATA, ms=10)
    ax.text(0.2, 0.35, "모델의 가중치는 그대로. 모르는 것은 문맥에 넣어 준다 → 새 문서를 넣으면 바로 반영되고, 답의 출처를 보여 줄 수 있다.",
            fontsize=9.5, color=INK_2)
    save(fig, "fig04_rag.png")


if __name__ == "__main__":
    fig01_memory()
    fig02_lora()
    fig03_quantization()
    fig04_rag()
