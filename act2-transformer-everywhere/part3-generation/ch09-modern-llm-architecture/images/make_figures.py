"""2.9 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig06)을 그립니다. 학습과 측정 결과 그림은 노트북 01~03이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 3부(생성)의 주인공 색은 보라이고, 바뀐 부품은 주황으로 칠합니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, DATA_SOFT = "#6a4ce2", "#e4ddfb"
ACCENT, ACCENT_SOFT = "#f47230", "#fde3d6"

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


def fig01_blocks():
    """2017~2019년식(GPT-2) 블록과 오늘날(LLaMA식) 블록. 뼈대는 같고, 주황 부품만 바뀌었다."""
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    ax.text(6, 7.35, "뼈대는 그대로, 부품만 바뀌었다", ha="center", fontsize=13.5, weight="bold", color=INK)

    def column(x0, title, sub, parts):
        ax.text(x0 + 2.2, 6.85, title, ha="center", fontsize=12.5, weight="bold", color=INK)
        ax.text(x0 + 2.2, 6.5, sub, ha="center", fontsize=9.5, color=INK_2)
        # 아래에서 위로: 임베딩 → [정규화 → 어텐션] → [정규화 → 피드포워드] → 마지막 정규화 → 출력
        (emb, emb_new), (n1, n1_new), (att, att_new), (n2, n2_new), (ffn, ffn_new), (nf, nf_new) = parts
        fc = lambda new: ACCENT_SOFT if new else NEUTRAL_FILL
        ec = lambda new: ACCENT if new else INK_2
        box(ax, x0 + 0.4, 0.35, 3.6, 0.55, emb, fc(emb_new), ec(emb_new), fs=9.5)
        ax.add_patch(Rectangle((x0 + 0.15, 1.2), 4.1, 3.95, fc="none", ec=FADED, lw=1.0, ls="--"))
        ax.text(x0 + 4.35, 3.2, "× N층", fontsize=10, color=INK_2, va="center")
        box(ax, x0 + 0.4, 1.4, 3.6, 0.45, n1, fc(n1_new), ec(n1_new), fs=9.5)
        box(ax, x0 + 0.4, 2.0, 3.6, 0.75, att, fc(att_new), ec(att_new), fs=9.5)
        box(ax, x0 + 0.4, 3.1, 3.6, 0.45, n2, fc(n2_new), ec(n2_new), fs=9.5)
        box(ax, x0 + 0.4, 3.7, 3.6, 0.75, ffn, fc(ffn_new), ec(ffn_new), fs=9.5)
        ax.text(x0 + 0.35, 4.8, "Pre-LN + 잔차 연결", ha="left", va="center", fontsize=8.5, color=INK_2)
        box(ax, x0 + 0.4, 5.4, 3.6, 0.45, nf, fc(nf_new), ec(nf_new), fs=9.5)
        box(ax, x0 + 0.4, 6.0, 3.6, 0.35, "다음 토큰 점수(가중치 묶기)", NEUTRAL_FILL, fs=9.5)
        for y0, y1 in [(0.9, 1.4), (1.85, 2.0), (2.75, 3.1), (3.55, 3.7), (4.45, 5.4), (5.85, 6.0)]:
            arrow(ax, (x0 + 2.2, y0), (x0 + 2.2, y1), ms=9, lw=1.0)

    column(0.6, "2017~2019년식 (GPT-2)", "2.8의 미니 GPT",
           [("토큰 임베딩 + 위치 임베딩(더하기)", False), ("층 정규화", False),
            ("멀티헤드 어텐션\n쿼리 헤드 4개 · 키·값 헤드 4개", False), ("층 정규화", False),
            ("피드포워드: ReLU / GELU\n숨은 차원 4d", False), ("층 정규화", False)])
    column(6.6, "오늘날 (LLaMA식)", "LLaMA, Qwen2.5, Mistral …",
           [("토큰 임베딩만(위치는 어텐션 안에서)", True), ("RMSNorm", True),
            ("그룹쿼리 어텐션 + RoPE 회전\n쿼리 헤드 4개 · 키·값 헤드 2개", True), ("RMSNorm", True),
            ("피드포워드: SwiGLU\n행렬 3개, 숨은 차원 2/3 × 4d", True), ("RMSNorm", True)])
    ax.text(6, 0.05, "주황: 바뀐 부품.  생성할 때는 KV 캐시를 쓰고, 큰 모델은 피드포워드 자리에 전문가 혼합(MoE)을 넣기도 한다.",
            ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig01_blocks.png")


def fig02_rope():
    """RoPE: 자리 m의 벡터를 mθ만큼 돌린다. 두 벡터의 사이각은 자리의 차이만 남고, 차원 쌍마다 빠르기가 다르다."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    theta = 0.5
    base = np.array([1.0, 0.25])
    base = base / np.linalg.norm(base)

    def rot(v, a):
        c, s = np.cos(a), np.sin(a)
        return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

    ax = axes[0]
    for m in range(8):
        v = rot(base, m * theta)
        color = ACCENT if m == 7 else DATA
        arrow(ax, (0, 0), tuple(v), color=color, lw=1.6 if m in (0, 7) else 1.1, ms=10)
        ax.text(*(v * 1.16), str(m), ha="center", va="center", fontsize=10, color=color,
                weight="bold" if m in (0, 7) else "normal")
    ax.add_patch(Arc((0, 0), 0.5, 0.5, theta1=np.degrees(np.arctan2(base[1], base[0])),
                     theta2=np.degrees(np.arctan2(base[1], base[0]) + theta), color=INK_2, lw=1))
    ax.text(0.33, 0.2, "θ", fontsize=11, color=INK_2)
    ax.set_title("① 자리 m의 벡터를 m × θ만큼 돌린다\n(같은 벡터를 자리 0~7에 놓았을 때)", fontsize=11)

    ax = axes[1]
    q0, k0 = np.array([1.0, 0.0]), rot(np.array([0.85, 0.0]), 0.3)
    for (m, n), color in [((0, 3), DATA), ((6, 9), ACCENT)]:
        q, k = rot(q0, m * theta), rot(k0, n * theta)
        arrow(ax, (0, 0), tuple(q), color=color, lw=1.6, ms=10)
        arrow(ax, (0, 0), tuple(k), color=color, lw=1.6, ms=10, linestyle="--")
        for v, lab in [(q, f"q (자리 {m})"), (k, f"k (자리 {n})")]:
            ha = "left" if v[0] > 0.3 else ("right" if v[0] < -0.3 else "center")
            va = "bottom" if v[1] > 0.3 else ("top" if v[1] < -0.3 else "center")
            ax.text(*(v * 1.08), lab, ha=ha, va=va, fontsize=9.5, color=color)
    ax.text(0, -1.38, "두 쌍 모두 거리 3: 사이각 = 3θ + (원래 사이각)\n→ 내적 q·k가 같다. 절대 자리는 지워지고 거리만 남는다",
            ha="center", fontsize=9.5, color=INK_2)
    ax.set_title("② 쿼리는 자리 m, 키는 자리 n만큼 돌리면\n둘의 내적에는 n − m만 남는다", fontsize=11)

    for a in axes[:2]:
        a.set_xlim(-1.45, 1.45)
        a.set_ylim(-1.6, 1.45)
        a.set_aspect("equal")
        a.axhline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
        a.axvline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
        a.axis("off")

    ax = axes[2]
    d_head = 32
    i = np.arange(d_head // 2)
    th = 10000.0 ** (-2 * i / d_head)
    period = 2 * np.pi / th
    ax.set_xticks(range(0, 16, 3))
    ax.bar(i, period, color=[ACCENT if j in (0, len(i) - 1) else DATA_SOFT for j in i], width=0.75)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("차원 쌍 번호 i (헤드 차원 32 → 쌍 16개)")
    ax.set_ylabel("한 바퀴 도는 데 걸리는 자리 수")
    ax.text(0, period[0] * 1.6, f"{period[0]:.1f}", ha="center", fontsize=9, color=ACCENT)
    ax.text(len(i) - 1, period[-1] * 1.3, f"{period[-1]:,.0f}", ha="center", fontsize=9, color=ACCENT)
    ax.set_title("③ 쌍마다 빠르기가 다르다: θ_i = 10000^(−2i/32)\n앞쌍은 가까운 거리, 뒤쌍은 먼 거리를 구별", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig02_rope.png")


def fig03_swiglu():
    """활성화 함수 ReLU, GELU, SiLU와 두 피드포워드의 짜임."""
    fig = plt.figure(figsize=(13, 4.6))
    ax = fig.add_axes([0.05, 0.12, 0.3, 0.75])
    z = np.linspace(-4, 3, 400)
    gelu = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z ** 3)))
    silu = z / (1 + np.exp(-z))
    ax.plot(z, np.maximum(z, 0), color=INK_2, lw=1.6, label="ReLU (2017)")
    ax.plot(z, gelu, color=DATA, lw=1.6, ls="--", label="GELU (BERT, GPT-2)")
    ax.plot(z, silu, color=ACCENT, lw=2.2, label="SiLU = z·σ(z) (SwiGLU의 문)")
    ax.axhline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.axvline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.set_xlabel("z")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("활성화 함수: 0 근처에서 부드럽게", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = fig.add_axes([0.4, 0.02, 0.58, 0.92])
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.text(0.2, 4.3, "2017년식 피드포워드: 행렬 2개", fontsize=11.5, weight="bold", color=INK)
    box(ax, 0.2, 3.25, 0.8, 0.6, "x", NEUTRAL_FILL)
    box(ax, 1.5, 3.25, 1.6, 0.6, "× W1\n(d → 4d)", NEUTRAL_FILL, fs=9)
    box(ax, 3.6, 3.25, 1.2, 0.6, "ReLU", NEUTRAL_FILL, fs=9.5)
    box(ax, 5.3, 3.25, 1.6, 0.6, "× W2\n(4d → d)", NEUTRAL_FILL, fs=9)
    for x0, x1 in [(1.0, 1.5), (3.1, 3.6), (4.8, 5.3), (6.9, 7.4)]:
        arrow(ax, (x0, 3.55), (x1, 3.55), ms=9)
    ax.text(7.5, 3.55, "출력", va="center", fontsize=10)

    ax.text(0.2, 2.45, "SwiGLU: 행렬 3개, 한쪽이 다른 쪽의 문", fontsize=11.5, weight="bold", color=INK)
    box(ax, 0.2, 1.05, 0.8, 0.6, "x", NEUTRAL_FILL)
    box(ax, 1.5, 1.65, 1.9, 0.6, "× W_gate\n(d → 2/3·4d)", ACCENT_SOFT, ACCENT, fs=9)
    box(ax, 3.9, 1.68, 1.1, 0.55, "SiLU", ACCENT_SOFT, ACCENT, fs=9.5)
    box(ax, 1.5, 0.45, 1.9, 0.6, "× W_up\n(d → 2/3·4d)", ACCENT_SOFT, ACCENT, fs=9)
    box(ax, 5.5, 1.05, 0.6, 0.55, "⊙", "white", ACCENT, fs=13, color=ACCENT, lw=1.4)
    box(ax, 6.6, 1.0, 1.9, 0.65, "× W_down\n(2/3·4d → d)", ACCENT_SOFT, ACCENT, fs=9)
    arrow(ax, (1.0, 1.45), (1.5, 1.95), ms=9)
    arrow(ax, (1.0, 1.25), (1.5, 0.75), ms=9)
    arrow(ax, (3.4, 1.95), (3.9, 1.95), ms=9)
    arrow(ax, (5.0, 1.9), (5.5, 1.5), ms=9)
    arrow(ax, (3.4, 0.75), (5.5, 1.15), ms=9)
    arrow(ax, (6.1, 1.33), (6.6, 1.33), ms=9)
    arrow(ax, (8.5, 1.33), (9.0, 1.33), ms=9)
    ax.text(9.1, 1.33, "출력", va="center", fontsize=10)
    ax.text(0.2, 0.12, "⊙: 원소별 곱. 문 쪽 값이 0 근처면 그 칸을 닫고, 크면 연다(1.6 LSTM의 게이트와 닮았다).",
            fontsize=9.5, color=INK_2)
    save(fig, "fig03_swiglu.png")


def fig04_kv_cache():
    """KV 캐시: 캐시가 없으면 걸음마다 앞 토큰 전부의 키·값을 다시 계산하고, 있으면 새 토큰 하나만 계산한다."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    n = 6
    words = ["이", "영화", "진짜", "재밌", "어요", "!"]
    for ax, cached, title in [(axes[0], False, "캐시 없이: 걸음마다 처음부터 다시"),
                              (axes[1], True, "KV 캐시: 새 토큰 하나만 계산하고 쌓아 둔다")]:
        total = 0
        for step in range(1, n + 1):
            y = n - step
            for j in range(step):
                new = (j == step - 1) or not cached
                total += new
                ax.add_patch(Rectangle((j + 0.05, y + 0.08), 0.9, 0.84,
                                       fc=ACCENT_SOFT if new else DATA_SOFT, ec=ACCENT if new else DATA, lw=1.0))
                ax.text(j + 0.5, y + 0.5, "계산" if new else "저장", ha="center", va="center", fontsize=8.5,
                        color=INK if new else DATA)
            ax.text(-0.15, y + 0.5, f"{step}번째 걸음", ha="right", va="center", fontsize=9.5, color=INK_2)
        for j, w in enumerate(words):
            ax.text(j + 0.5, n + 0.2, w, ha="center", fontsize=10, color=INK)
        ax.set_xlim(-1.6, n + 0.2)
        ax.set_ylim(-1.0, n + 0.7)
        ax.axis("off")
        ax.set_title(title, fontsize=11.5)
        ax.text(n / 2, -0.6, f"키·값 계산 {total}번 (토큰 n개면 {'n' if cached else 'n(n+1)/2'}번)",
                ha="center", fontsize=10, color=ACCENT if not cached else DATA, weight="bold")
    plt.tight_layout()
    save(fig, "fig04_kv_cache.png")


def fig05_heads():
    """멀티헤드(MHA), 그룹쿼리(GQA), 멀티쿼리(MQA) 어텐션: 쿼리 헤드가 키·값 헤드를 나눠 쓰는 방식."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (name, n_kv, sub) in zip(axes, [("멀티헤드 (MHA)", 8, "2017 트랜스포머, GPT-2"),
                                            ("그룹쿼리 (GQA)", 2, "LLaMA 2 70B, Qwen2.5, Mistral"),
                                            ("멀티쿼리 (MQA)", 1, "PaLM, Falcon")]):
        n_q = 8
        group = n_q // n_kv
        for i in range(n_q):
            ax.add_patch(Rectangle((i * 1.0 + 0.1, 2.6), 0.8, 0.6, fc=DATA_SOFT, ec=DATA))
            kv = i // group
            kx = (kv + 0.5) * (n_q / n_kv) - 0.5
            ax.plot([i + 0.5, kx + 0.5], [2.6, 1.45], color=FADED, lw=1)
        for j in range(n_kv):
            kx = (j + 0.5) * (n_q / n_kv) - 0.5
            ax.add_patch(Rectangle((kx + 0.1, 0.85), 0.8, 0.6, fc=ACCENT_SOFT, ec=ACCENT))
        ax.text(-0.15, 2.9, "쿼리", ha="right", va="center", fontsize=9.5, color=DATA)
        ax.text(-0.15, 1.15, "키·값", ha="right", va="center", fontsize=9.5, color=ACCENT)
        ax.text(4, 3.75, name, ha="center", fontsize=12, weight="bold", color=INK)
        ax.text(4, 3.4, sub, ha="center", fontsize=9, color=INK_2)
        ax.text(4, 0.3, f"KV 캐시 {n_kv}벌 = MHA의 {n_kv / 8 * 100:g}%", ha="center", fontsize=10.5,
                color=ACCENT, weight="bold")
        ax.set_xlim(-1.3, 8.2)
        ax.set_ylim(0, 4.1)
        ax.axis("off")
    plt.tight_layout()
    save(fig, "fig05_heads.png")


def fig06_moe():
    """전문가 혼합: 라우터가 토큰마다 전문가 점수를 매기고, 높은 두 명만 불러 계산한 뒤 점수로 섞는다."""
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.text(0.2, 4.5, "전문가 혼합(MoE): 매개변수는 전문가 4명분, 계산은 토큰마다 2명분", fontsize=12.5, weight="bold",
            color=INK)
    box(ax, 0.2, 2.1, 1.2, 0.7, "토큰\n'화'", DATA_SOFT, DATA, fs=10)
    arrow(ax, (1.4, 2.45), (2.0, 2.45))
    box(ax, 2.0, 2.1, 1.4, 0.7, "라우터\n(행렬 하나)", NEUTRAL_FILL, fs=9.5)
    probs = [0.52, 0.08, 0.31, 0.09]
    for e, p in enumerate(probs):
        y = 3.6 - e * 0.95
        chosen = e in (0, 2)
        ax.add_patch(Rectangle((4.2, y + 0.05), p * 3.2, 0.35, fc=ACCENT if chosen else FADED, ec="none"))
        ax.text(4.1, y + 0.22, f"{p:.2f}", ha="right", va="center", fontsize=9.5, color=INK_2)
        box(ax, 6.3, y - 0.05, 1.9, 0.55, f"전문가 {e + 1}\n(SwiGLU)", ACCENT_SOFT if chosen else "white",
            ACCENT if chosen else FADED, fs=9, color=INK if chosen else FADED)
        if chosen:
            arrow(ax, (8.2, y + 0.22), (9.3, 2.45), color=ACCENT, ms=10)
    arrow(ax, (3.4, 2.45), (4.1, 2.45), ms=9)
    ax.text(5.0, 4.15, "전문가 점수(소프트맥스)", ha="center", fontsize=9.5, color=INK_2)
    ax.add_patch(plt.Circle((9.6, 2.45), 0.3, fc="white", ec=ACCENT, lw=1.4))
    ax.text(9.6, 2.45, "Σ", ha="center", va="center", fontsize=13, color=ACCENT)
    arrow(ax, (9.9, 2.45), (10.5, 2.45))
    ax.text(10.6, 2.45, "출력", va="center", fontsize=10.5)
    ax.text(9.6, 1.75, "0.52 : 0.31을\n합이 1이 되게\n0.63 : 0.37로 섞음", ha="center", va="top", fontsize=9, color=INK_2)
    ax.text(0.2, 0.25, "점수가 높은 두 전문가(1, 3)만 계산한다. 전문가 2, 4는 이 토큰에서는 쉰다. 토큰마다 고르는 전문가가 다르다.",
            fontsize=9.5, color=INK_2)
    save(fig, "fig06_moe.png")


if __name__ == "__main__":
    fig01_blocks()
    fig02_rope()
    fig03_swiglu()
    fig04_kv_cache()
    fig05_heads()
    fig06_moe()
