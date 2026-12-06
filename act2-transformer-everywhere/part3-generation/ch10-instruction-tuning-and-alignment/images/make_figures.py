"""2.10 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig06)을 그립니다. 학습 결과 그림은 노트북 01~02가 그립니다.
fig04 오른쪽의 곡선은 실측이 아니라 개념을 보이려고 그린 모양입니다(그림 안에도 적어 둠).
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


def fig01_three_stages():
    """사전학습 → SFT → 선호 학습. 같은 질문에 단계마다 어떻게 답하는가."""
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.text(0.2, 5.1, "책은 많이 읽었지만 일하는 법은 모르는 신입이, 조수가 되기까지", fontsize=13, weight="bold", color=INK)
    stages = [("① 사전학습", "웹 글 수조 토큰으로\n다음 토큰 맞히기", "책을 많이 읽은 신입", NEUTRAL_FILL, INK_2),
              ("② 지도 미세조정(SFT)", "지시와 모범 답변\n수만~수십만 쌍", "모범 답안으로 실무 교육", DATA_SOFT, DATA),
              ("③ 선호 학습(RLHF·DPO)", "두 답 가운데\n어느 쪽이 나은가", "선배의 피드백으로 감각 다듬기", ACCENT_SOFT, ACCENT)]
    answers = ["대한민국의 수도는? 일본의 수도는?\n중국의 수도는? 정답: ① 서울 ② 부산",
               "서울입니다.",
               "대한민국의 수도는 서울입니다. 서울은\n한강을 끼고 있는 가장 큰 도시예요."]
    for i, ((title, data, metaphor, fc, ec), ans) in enumerate(zip(stages, answers)):
        x = 0.25 + i * 4.3
        box(ax, x, 3.35, 3.7, 1.25, f"{title}\n{data}", fc, ec, fs=10.5, weight="normal")
        ax.text(x + 1.85, 3.12, metaphor, ha="center", fontsize=9.5, color=INK_2, style="italic")
        box(ax, x, 0.75, 3.7, 1.55, "", "white", ec, lw=1.2)
        ax.text(x + 0.15, 2.05, "질문: 대한민국의 수도는?", fontsize=9.5, color=INK_2, va="center")
        ax.text(x + 0.15, 1.35, ans, fontsize=9.5, color=INK, va="center")
        arrow(ax, (x + 1.85, 2.95), (x + 1.85, 2.3), color=ec, ms=10)
        if i < 2:
            arrow(ax, (x + 3.75, 3.97), (x + 4.25, 3.97), ms=12)
    ax.text(0.25, 0.35, "①은 질문을 '이어 쓸 글'로 보고 비슷한 시험 문제를 늘어놓는다. ②는 답하는 형식을 배우고, ③은 사람이 더 낫다고 고른 쪽(친절하고 정확한 답)으로 다듬는다.",
            fontsize=9.5, color=INK_2)
    save(fig, "fig01_three_stages.png")


def fig02_loss_mask():
    """채팅 템플릿과 손실 마스킹: 질문 자리는 손실에서 빼고, 답변과 끝 토큰만 맞힌다."""
    fig, ax = plt.subplots(figsize=(13, 3.0))
    toks = ["<|user|>", "긍", "정", " ", "리", "뷰", "를", " ", "써", " ", "줘", "<|assistant|>", "재", "밌", "어", "요", "!", "<|end|>"]
    widths = [1.15 if t.startswith("<") and len(t) > 3 else 0.55 for t in toks]
    widths[11] = 1.55
    x = 0.2
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    starts, ends = [], []
    for i, (t, w) in enumerate(zip(toks, widths)):
        is_answer = i >= 12
        label = "␣" if t == " " else t
        box(ax, x, 1.45, w, 0.6, label, DATA_SOFT if is_answer else NEUTRAL_FILL, DATA if is_answer else FADED,
            fs=9 if len(t) > 3 else 11, round_=False, color=INK if is_answer else INK_2)
        starts.append(x)
        ends.append(x + w)
        x += w + 0.06
    ax.text(0.2, 2.55, "채팅 템플릿: <|user|> 질문 <|assistant|> 답변 <|end|>", fontsize=12, weight="bold", color=INK)
    ax.plot([starts[0], ends[11]], [1.3, 1.3], color=FADED, lw=1.5)
    ax.text((starts[0] + ends[11]) / 2, 0.95, "질문 자리(<|assistant|>까지): 맞히지 않는다(마스크 0)", ha="center", fontsize=10, color=INK_2)
    ax.plot([starts[12], ends[17]], [1.3, 1.3], color=DATA, lw=1.5)
    ax.text((starts[12] + ends[17]) / 2, 0.95, "답변과 <|end|>: 이것만 맞히게 한다(마스크 1)", ha="center", fontsize=10, color=DATA)
    save(fig, "fig02_loss_mask.png")


def fig03_bradley_terry():
    """브래들리-테리: 두 답의 점수 차이를 시그모이드에 넣으면 '고른 답이 더 낫다'의 확률이 된다."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axes[0]
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    ax.text(0.1, 3.95, "질문: 긍정 리뷰를 써 줘", fontsize=11, color=INK)
    box(ax, 0.1, 2.6, 3.0, 0.75, "y_w: '연기가 정말 좋았어요'", GOOD_SOFT, GOOD, fs=10)
    box(ax, 0.1, 1.2, 3.0, 0.75, "y_l: '연기 좋음 ㅇㅇ'", NEUTRAL_FILL, FADED, fs=10)
    ax.text(0.1, 3.47, "사람이 고른 답", fontsize=9, color=GOOD)
    ax.text(0.1, 2.07, "버린 답", fontsize=9, color=INK_2)
    box(ax, 3.6, 1.6, 1.3, 1.35, "보상\n모델 r", ACCENT_SOFT, ACCENT, fs=10.5)
    arrow(ax, (3.1, 2.97), (3.6, 2.5), ms=9)
    arrow(ax, (3.1, 1.57), (3.6, 2.05), ms=9)
    ax.text(5.05, 2.75, "r(x, y_w) = +1.0", fontsize=10, color=GOOD)
    ax.text(5.05, 1.85, "r(x, y_l) = −0.5", fontsize=10, color=INK_2)
    ax.text(0.1, 0.45, "P(y_w가 낫다) = σ(1.0 − (−0.5)) = σ(1.5) = 0.82\n손실 = −log 0.82 = 0.20", fontsize=10.5, color=INK)

    ax = axes[1]
    d = np.linspace(-5, 5, 300)
    ax.plot(d, 1 / (1 + np.exp(-d)), color=DATA, lw=2.2, label="σ(차이) = 고른 답이 낫다고 볼 확률")
    ax.plot(d, -np.log(1 / (1 + np.exp(-d))), color=ACCENT, lw=1.8, ls="--", label="손실 −log σ(차이)")
    ax.scatter([1.5], [1 / (1 + np.exp(-1.5))], color=DATA, zorder=3)
    ax.annotate("차이 1.5 → 0.82", (1.5, 0.82), (2.2, 2.1), fontsize=9.5, color=DATA,
                arrowprops=dict(arrowstyle="-", color=DATA, lw=0.8))
    ax.axvline(0, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.set_xlabel("점수 차이 r(x, y_w) − r(x, y_l)")
    ax.set_ylim(-0.1, 3.2)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("차이가 클수록 확률은 1에, 손실은 0에 가까워진다", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig03_bradley_terry.png")


def fig04_kl_leash():
    """KL 벌점: 정책이 기준 모델에서 멀어진 정도. 오른쪽은 보상 과최적화의 개념 그림(실측 아님)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax = axes[0]
    words = ["좋아요", "좋았다", "최고", "별로", "ㅋㅋ"]
    ref = np.array([0.20, 0.30, 0.25, 0.10, 0.15])
    pol = np.array([0.62, 0.10, 0.18, 0.03, 0.07])
    kl = float((pol * np.log(pol / ref)).sum())
    x = np.arange(len(words))
    ax.bar(x - 0.2, ref, width=0.38, color=FADED, label="기준 모델 π_ref (SFT)")
    ax.bar(x + 0.2, pol, width=0.38, color=DATA, label="학습 중인 정책 π_θ")
    ax.set_xticks(x, words)
    ax.set_ylabel("다음 토큰의 확률")
    ax.set_title(f"정책이 기준 모델에서 멀어진 정도: KL(π_θ ‖ π_ref) = {kl:.2f}", fontsize=11)
    ax.legend(frameon=False, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    k = np.linspace(0, 10, 200)
    proxy = 3 * (1 - np.exp(-k / 2.5)) + 0.08 * k
    true = 2.6 * (1 - np.exp(-k / 2.0)) - 0.12 * k ** 1.3
    ax.plot(k, proxy, color=ACCENT, lw=2.2, label="보상 모델의 점수(대리 목표)")
    ax.plot(k, true, color=GOOD, lw=2.2, label="사람이 본 진짜 품질")
    best = k[true.argmax()]
    ax.axvline(best, color=FADED, ls=":", lw=1)
    ax.text(best + 0.2, 0.2, "여기서 멈춰야\n(KL 벌점의 고삐)", fontsize=9.5, color=INK_2)
    ax.text(7.0, 2.45, "← 이 틈이 보상 해킹", fontsize=10, color=ACCENT, weight="bold")
    ax.set_xlabel("기준 모델에서 멀어진 정도(KL)")
    ax.set_ylabel("점수")
    ax.set_yticks([])
    ax.set_title("너무 멀리 가면: 점수는 오르는데 품질은 떨어진다\n(개념 그림, 실측 아님)", fontsize=11)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig04_kl_leash.png")


def fig05_rlhf_vs_dpo():
    """RLHF(보상 모델 + PPO)와 DPO(선호 데이터에서 바로)의 짜임."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 6.2))
    for ax in axes:
        ax.set_xlim(0, 12.5)
        ax.set_ylim(0, 2.8)
        ax.axis("off")
    ax = axes[0]
    ax.text(0.1, 2.55, "RLHF (InstructGPT, 2022): 단계 셋, 모델 넷", fontsize=12, weight="bold", color=INK)
    box(ax, 0.1, 0.9, 2.1, 1.1, "선호 데이터\n(x, y_w ≻ y_l)", NEUTRAL_FILL, fs=10)
    box(ax, 2.8, 0.9, 2.2, 1.1, "① 보상 모델 학습\n−log σ(r_w − r_l)", ACCENT_SOFT, ACCENT, fs=10)
    box(ax, 5.7, 0.9, 3.6, 1.1, "② PPO 강화학습\n정책이 답을 쓰고 → 보상 모델이 채점\n→ 보상 − β·KL을 높이도록 갱신", DATA_SOFT, DATA, fs=9.5)
    box(ax, 10.0, 1.45, 2.3, 0.6, "기준 모델 π_ref(고정)", NEUTRAL_FILL, fs=9)
    box(ax, 10.0, 0.6, 2.3, 0.6, "가치 모델(PPO용)", NEUTRAL_FILL, fs=9)
    arrow(ax, (2.2, 1.45), (2.8, 1.45))
    arrow(ax, (5.0, 1.45), (5.7, 1.45))
    arrow(ax, (10.0, 1.75), (9.3, 1.6), ms=9)
    arrow(ax, (10.0, 0.9), (9.3, 1.2), ms=9)
    ax.text(5.7, 0.55, "글을 생성하며 학습하므로 느리고, 설정이 까다롭다", fontsize=9.5, color=INK_2)

    ax = axes[1]
    ax.text(0.1, 2.55, "DPO (2023): 단계 하나, 모델 둘", fontsize=12, weight="bold", color=INK)
    box(ax, 0.1, 0.9, 2.1, 1.1, "선호 데이터\n(x, y_w ≻ y_l)", NEUTRAL_FILL, fs=10)
    box(ax, 2.8, 0.75, 6.5, 1.4, "DPO 손실 하나로 정책을 바로 학습\n−log σ( β·log π_θ(y_w)/π_ref(y_w) − β·log π_θ(y_l)/π_ref(y_l) )\n고른 답의 확률은 기준보다 올리고, 버린 답의 확률은 내린다",
        DATA_SOFT, DATA, fs=9.5)
    box(ax, 10.0, 1.15, 2.3, 0.6, "기준 모델 π_ref(고정)", NEUTRAL_FILL, fs=9)
    arrow(ax, (2.2, 1.45), (2.8, 1.45))
    arrow(ax, (10.0, 1.45), (9.3, 1.45), ms=9)
    ax.text(2.8, 0.35, "보상 모델도, 생성도, 강화학습도 없다. 지도 학습처럼 고른 답·버린 답의 log 확률만 계산한다", fontsize=9.5, color=INK_2)
    plt.tight_layout()
    save(fig, "fig05_rlhf_vs_dpo.png")


def fig06_reasoning():
    """생각의 사슬과 검증 가능한 보상: 풀이를 여러 번 쓰게 하고, 정답이 맞은 풀이를 강화한다."""
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    ax.text(0.2, 4.5, "추론 모델: 생각의 사슬을 쓰게 하고, 정답을 맞힌 생각을 강화한다", fontsize=12.5, weight="bold", color=INK)
    box(ax, 0.2, 1.9, 2.6, 1.5, "문제\n사과 3개 중 2개를 먹고\n5개를 더 샀다.\n몇 개인가?", NEUTRAL_FILL, fs=9.5)
    sols = [("3 − 2 = 1, 1 + 5 = 6. 답: 6", True), ("3 + 5 = 8, 8 − 2 = 6. 답: 6", True), ("3 − 2 + 5 … 답: 4", False)]
    for i, (s, ok) in enumerate(sols):
        y = 3.45 - i * 1.05
        box(ax, 3.6, y, 4.2, 0.75, f"생각 {i + 1}: {s}", DATA_SOFT, DATA, fs=9.5, ha="left")
        arrow(ax, (2.8, 2.65), (3.6, y + 0.37), ms=9)
        box(ax, 8.4, y + 0.08, 1.4, 0.6, "정답 6과\n같은가", NEUTRAL_FILL, fs=8.5)
        arrow(ax, (7.8, y + 0.37), (8.4, y + 0.37), ms=9)
        ax.text(10.05, y + 0.37, "✓ 보상 1" if ok else "✗ 보상 0", fontsize=10.5, va="center", color=GOOD if ok else ACCENT, weight="bold")
    ax.text(3.6, 0.4, "모델이 같은 문제에 풀이를 여러 번 쓴다 → 답만 검사기로 채점한다(사람의 채점도 보상 모델도 필요 없다)\n"
            "→ 보상이 높은 풀이의 확률을 올리는 강화학습. 이를 되풀이하면 더 길고 꼼꼼하게 생각하는 버릇이 생긴다(DeepSeek-R1).",
            fontsize=9.5, color=INK_2)
    save(fig, "fig06_reasoning.png")


if __name__ == "__main__":
    fig01_three_stages()
    fig02_loss_mask()
    fig03_bradley_terry()
    fig04_kl_leash()
    fig05_rlhf_vs_dpo()
    fig06_reasoning()
