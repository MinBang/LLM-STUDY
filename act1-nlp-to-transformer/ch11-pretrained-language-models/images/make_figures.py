"""1.11 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act1-nlp-to-transformer/ch11-pretrained-language-models/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다.
실험 결과 그림은 노트북이 그립니다(fig06은 01 노트북, fig07과 fig08은 02 노트북).
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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


# ---------------------------------------------------------------------------
def fig01_two_stage():
    """1단계(교양 교육): 정답 없는 글로 몸통을 사전학습. 2단계(직무 교육): 같은 몸통에 작은 헤드를 얹어 과제마다 미세조정."""
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # 두 단계의 바탕
    box(ax, 0.1, 0.15, 5.6, 4.6, fc=SOFT, ec=SOFT, r=0.08)
    box(ax, 6.0, 0.15, 5.4, 4.6, fc=NEUTRAL_FILL, ec=NEUTRAL_FILL, r=0.08)
    ax.text(2.9, 4.95, "1단계  사전학습 — 교양 교육", ha="center", fontsize=13, color=DATA_COLOR, weight="bold")
    ax.text(8.7, 4.95, "2단계  미세조정 — 직무 교육", ha="center", fontsize=13, color=INK, weight="bold")

    # 정답 없는 글 더미
    for k in range(4):
        box(ax, 0.35 + 0.09 * k, 2.55 - 0.09 * k, 1.5, 1.75, fc="white", ec=INK_2, lw=1.0, r=0.03)
    for j, line in enumerate(["이 영화 정말 재밌다", "배우들 연기 최고", "시간 아까운 영화", "…"]):
        ax.text(0.7, 3.9 - 0.36 * j - 0.27, line, fontsize=8.5, color=INK_2)
    ax.text(1.2, 2.0, "정답(레이블) 없는 글\n아주 많이", ha="center", va="top", fontsize=10.5, color=INK)

    # 사전학습 목표
    box(ax, 2.45, 2.75, 1.65, 1.3, "스스로 문제 내고\n스스로 맞히기\n(빈칸 채우기,\n다음 토큰 맞히기)", fc="white",
        ec=DATA_COLOR, fs=9, lw=1.3)
    arrow(ax, (2.05, 3.4), (2.42, 3.4))
    arrow(ax, (4.12, 3.4), (4.45, 3.4))

    # 몸통
    box(ax, 4.5, 1.7, 1.05, 2.6, "몸통\n(트랜스포머)\n\n언어를\n아는\n벡터", fc=DATA_COLOR, ec=DATA_COLOR, color="white",
        fs=10, weight="bold")
    ax.text(2.9, 0.55, "비싸지만 한 번이면 된다\n(BERT-base: 책과 위키백과 33억 단어, TPU 4일)", ha="center", fontsize=9.5,
            color=INK_2)

    # 몸통 복사 → 과제별 헤드
    tasks = [("감성 분석", "긍정 / 부정", "리뷰 수천~수만 개"),
             ("개체명 인식", "토큰마다 사람·장소·…", "문장 수천 개"),
             ("질의응답", "답의 시작·끝 위치", "질문 수만 개")]
    for k, (name, out, data) in enumerate(tasks):
        y = 3.55 - 1.35 * k
        box(ax, 6.55, y, 0.9, 0.95, "몸통\n복사", fc=DATA_LIGHT, ec=DATA_COLOR, fs=9.5)
        box(ax, 7.55, y + 0.15, 0.95, 0.65, "헤드", fc=ACCENT_SOFT, ec=ACCENT, fs=10)
        arrow(ax, (7.45, y + 0.47), (7.55, y + 0.47), ms=8)
        ax.text(8.65, y + 0.68, name, fontsize=11, color=INK, weight="bold", va="center")
        ax.text(8.65, y + 0.3, f"{out}\n정답: {data}", fontsize=8.5, color=INK_2, va="center")
        arrow(ax, (5.58, 3.0), (6.52, y + 0.47), color=DATA_COLOR, lw=1.2,
              connectionstyle=f"arc3,rad={0.12 * (k - 1)}")
    ax.text(8.7, 0.45, "몸통은 조금만 고치고, 작은 헤드를 새로 배운다\n정답이 적어도 잘 배운다", ha="center", fontsize=9.5,
            color=INK_2)
    save(fig, "fig01_two_stage.png")


# ---------------------------------------------------------------------------
def fig02_context_direction():
    """'사과를'의 벡터를 만들 때 무엇을 볼 수 있는가: ELMo(두 방향을 따로), GPT(앞쪽만), BERT(모든 층에서 양쪽)."""
    tokens = ["철수는", "영희에게", "사과를", "했다"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    xs = [0.6, 1.9, 3.2, 4.5]
    w = 1.05
    target = 2

    def base(ax, title, sub):
        ax.set_xlim(0, 5.3)
        ax.set_ylim(-0.9, 4.1)
        ax.axis("off")
        ax.text(2.65, 3.85, title, ha="center", fontsize=13, weight="bold", color=INK)
        ax.text(2.65, -0.75, sub, ha="center", fontsize=9.5, color=INK_2)
        for k, (x, t) in enumerate(zip(xs, tokens)):
            box(ax, x - w / 2, 0, w, 0.55, t, fc=ACCENT_SOFT if k == target else "white",
                ec=ACCENT if k == target else INK_2, fs=10.5)

    # ELMo: 왼→오 LSTM, 오→왼 LSTM을 따로 돌려 마지막에 이어 붙임
    ax = axes[0]
    base(ax, "ELMo (2018)", "왼쪽→오른쪽 LSTM과 오른쪽→왼쪽 LSTM을 따로 학습하고\n마지막에 두 벡터를 이어 붙인다 (얕은 양방향)")
    for k, x in enumerate(xs):
        box(ax, x - 0.35, 1.0, 0.7, 0.45, "", fc=SOFT, ec=DATA_COLOR)
        box(ax, x - 0.35, 1.75, 0.7, 0.45, "", fc=NEUTRAL_FILL, ec=INK_2)
        arrow(ax, (x, 0.57), (x, 0.98), ms=8, lw=1.0)
        if k < 3:
            arrow(ax, (x + 0.37, 1.225), (xs[k + 1] - 0.37, 1.225), color=DATA_COLOR, ms=9)
            arrow(ax, (xs[k + 1] - 0.37, 1.975), (x + 0.37, 1.975), color=INK_2, ms=9)
    ax.text(0.12, 1.225, "→", fontsize=11, color=DATA_COLOR, va="center", ha="center")
    ax.text(0.12, 1.975, "←", fontsize=11, color=INK_2, va="center", ha="center")
    xt = xs[target]
    box(ax, xt - 0.6, 2.75, 1.2, 0.55, "[→ ; ←]", fc="white", ec=ACCENT, fs=10, lw=1.5)
    # 왼→오 칸의 출력은 오→왼 줄을 피해 왼쪽 틈으로 올라간다
    ax.plot([xt - 0.2, xt - 0.2, xt - 0.8, xt - 0.8], [1.47, 1.6, 1.6, 3.02], color=DATA_COLOR, lw=1.1)
    arrow(ax, (xt - 0.8, 3.02), (xt - 0.62, 3.02), color=DATA_COLOR, ms=8, lw=1.1)
    arrow(ax, (xt + 0.15, 2.22), (xt + 0.15, 2.73), color=INK_2, ms=9, lw=1.1)
    ax.text(xt + 0.68, 3.02, "'사과를'의 벡터", fontsize=9.5, color=ACCENT, va="center")

    # GPT: 앞쪽만
    ax = axes[1]
    base(ax, "GPT (2018)", "모든 층에서 앞쪽(왼쪽)만 본다 (한 방향)\n'사과를'의 벡터는 뒤에 오는 '했다'를 모른다")
    xt = xs[target]
    box(ax, xt - 0.6, 2.75, 1.2, 0.55, "", fc="white", ec=ACCENT, lw=1.5)
    ax.text(xt + 0.68, 3.02, "'사과를'의 벡터", fontsize=9.5, color=ACCENT, va="center")
    for k, x in enumerate(xs):
        if k <= target:
            arrow(ax, (x, 0.58), (xt + 0.25 * (k - 1), 2.72), color=DATA_COLOR, lw=1.5, ms=10)
        else:
            ax.plot([x, xt + 0.4], [0.58, 2.72], color=FADED, lw=1.2, ls=(0, (3, 3)))
            ax.text((x + xt + 0.4) / 2, 1.65, "×", fontsize=16, color=ACCENT, ha="center", va="center")
    ax.text(4.45, 1.3, "볼 수\n없음", fontsize=9, color=INK_2, ha="left", va="center")

    # BERT: 양쪽
    ax = axes[2]
    base(ax, "BERT (2018)", "모든 층에서 양쪽을 다 본다 (깊은 양방향)\n'사과를'의 벡터에 '했다'가 섞인다")
    box(ax, xt - 0.6, 2.75, 1.2, 0.55, "", fc="white", ec=ACCENT, lw=1.5)
    ax.text(xt + 0.68, 3.02, "'사과를'의 벡터", fontsize=9.5, color=ACCENT, va="center")
    for k, x in enumerate(xs):
        arrow(ax, (x, 0.58), (xt + 0.2 * (k - 1.5), 2.72), color=DATA_COLOR, lw=1.5, ms=10)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig02_context_direction.png")


# ---------------------------------------------------------------------------
def fig03_mlm_example():
    """마스크 언어 모델링: 토큰 15%를 골라 80%는 [MASK], 10%는 무작위 토큰, 10%는 그대로 두고, 고른 자리의 원래 토큰을 맞힌다."""
    original = ["[CLS]", "이", "영화", "정말", "재밌", "었다", "배우", "들의", "연기", "도", "최고", "였다"]
    model_in = ["[CLS]", "이", "영화", "정말", "[MASK]", "었다", "배우", "들의", "냉장고", "도", "최고", "였다"]
    chosen = {4: "[MASK]로 바꿈 (80%)", 8: "무작위 토큰으로 바꿈 (10%)", 10: "그대로 둠 (10%)"}
    fig, ax = plt.subplots(figsize=(13, 5.0))
    ax.set_xlim(-1.9, 12.2)
    ax.set_ylim(-0.4, 5.6)
    ax.axis("off")
    w, h = 0.9, 0.55
    rows = {"orig": 4.4, "in": 2.75, "out": 0.4}
    ax.text(-1.85, rows["orig"] + h / 2, "원래 문장", fontsize=11, color=INK, va="center", weight="bold")
    ax.text(-1.85, rows["in"] + h / 2, "모델에 넣는\n문장", fontsize=11, color=INK, va="center", weight="bold")
    ax.text(-1.85, rows["out"] + h / 2, "모델이\n맞힐 것", fontsize=11, color=INK, va="center", weight="bold")
    for k in range(len(original)):
        x = k * 1.0
        pick = k in chosen
        box(ax, x, rows["orig"], w, h, original[k], fc=ACCENT_SOFT if pick else "white", ec=ACCENT if pick else INK_2,
            fs=10)
        fc = {4: DATA_COLOR, 8: DATA_LIGHT, 10: SOFT}.get(k, "white")
        box(ax, x, rows["in"], w, h, model_in[k], fc=fc, ec=DATA_COLOR if pick else INK_2,
            color="white" if k == 4 else INK, fs=9.5 if k == 4 else 10, weight="bold" if pick else "normal")
        arrow(ax, (x + w / 2, rows["orig"] - 0.03), (x + w / 2, rows["in"] + h + 0.03), color=ACCENT if pick else FADED,
              lw=1.4 if pick else 0.8, ms=9)
        if pick:
            box(ax, x, rows["out"], w, h, original[k], fc="white", ec=ACCENT, fs=10, lw=1.5, weight="bold")
            arrow(ax, (x + w / 2, rows["in"] - 0.03), (x + w / 2, rows["out"] + h + 0.03), color=ACCENT, lw=1.4, ms=9)
            ax.text(x + w / 2, rows["in"] - 0.75, chosen[k], ha="center", va="center", fontsize=8.5, color=INK_2,
                    bbox=dict(fc="white", ec="none", pad=2), zorder=5)
        else:
            ax.text(x + w / 2, rows["out"] + h / 2, "·", ha="center", va="center", fontsize=14, color=FADED)
    ax.text(5.5, 5.35, "토큰의 15%를 고른다 (이 그림은 세 경우를 모두 보이려고 12개 가운데 3개를 골랐다)", ha="center",
            fontsize=10, color=INK_2)
    ax.text(5.5, -0.25, "손실은 고른 자리에서만 잰다. 양쪽 문맥('정말 ___ 었다')을 모두 보고 원래 토큰을 맞힌다", ha="center",
            fontsize=10, color=INK_2)
    save(fig, "fig03_mlm_example.png")


# ---------------------------------------------------------------------------
def fig04_family_tree():
    """트랜스포머의 세 갈래: 인코더 전용(이해), 디코더 전용(생성), 인코더-디코더(변환)."""
    fig, ax = plt.subplots(figsize=(13, 6.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    box(ax, 0.2, 2.2, 1.7, 1.2, "트랜스포머\n(2017, 1.10)", fc=INK, ec=INK, color="white", fs=11, weight="bold")
    branches = [
        (4.25, "인코더 전용", "양쪽을 다 본다", DATA_COLOR, ["BERT\n2018", "RoBERTa\n2019", "ELECTRA\n2020", "KLUE-BERT\n2021"],
         "이해: 문장 분류, 개체명 인식,\n질의응답, 문장 임베딩"),
        (2.45, "디코더 전용", "앞쪽만 본다", ACCENT, ["GPT\n2018", "GPT-2\n2019", "GPT-3\n2020", "대형 언어\n모델 (2막)"],
         "생성: 글쓰기, 대화,\n지시 따르기"),
        (0.65, "인코더-디코더", "읽고 나서 쓴다", INK_2, ["원래\n트랜스포머", "T5\n2019", "BART\n2019", "Whisper\n2022 (2막)"],
         "변환: 번역, 요약,\n음성 인식"),
    ]
    for y, name, sub, color, models, use in branches:
        arrow(ax, (1.92, 2.8), (2.48, y + 0.5), color=color, lw=1.6, connectionstyle="arc3,rad=0")
        box(ax, 2.5, y, 1.75, 1.0, "", fc="white", ec=color, lw=1.8)
        ax.text(3.375, y + 0.64, name, ha="center", va="center", fontsize=11.5, color=color, weight="bold")
        ax.text(3.375, y + 0.28, sub, ha="center", va="center", fontsize=9, color=INK_2)
        for k, m in enumerate(models):
            x = 4.65 + k * 1.38
            box(ax, x, y + 0.1, 1.2, 0.8, m, fc=SOFT if color == DATA_COLOR else (ACCENT_SOFT if color == ACCENT
                                                                                    else NEUTRAL_FILL),
                ec=color, fs=9.5)
            if k:
                arrow(ax, (x - 0.17, y + 0.5), (x - 0.01, y + 0.5), color=color, ms=8, lw=1.0)
        ax.text(10.35, y + 0.5, use, va="center", fontsize=10, color=INK)
    box(ax, 4.65, 5.55, 2.3, 0.5, "ELMo (2018, LSTM)", fc="white", ec=FADED, fs=9.5, ls="--")
    ax.text(7.1, 5.8, "← 트랜스포머는 아니지만, 문맥에 따라 달라지는 단어 벡터의 시작", fontsize=9, color=INK_2,
            va="center")
    save(fig, "fig04_family_tree.png")


# ---------------------------------------------------------------------------
def fig05_act1_genealogy():
    """1막 계보 한 장 요약: 앞 모델이 남긴 문제를 다음 모델이 푼다."""
    chain = [
        ("1.1", "n-gram\n언어 모델", "1948~", "희소성,\n짧은 문맥"),
        ("1.2", "토큰화·원-핫\nTF-IDF", "1972~", "뜻의 거리가\n없다"),
        ("1.3", "다층 신경망\n역전파", "1986", "뜻을 배울\n도구가 생겼다"),
        ("1.4", "Word2Vec", "2013", "순서를 모르고\n단어당 벡터 하나"),
        ("1.5", "RNN", "1990", "기울기 소실"),
        ("1.6", "LSTM·GRU", "1997·2014", "문장 → 문장\n변환은 못 한다"),
        ("1.7", "Seq2Seq", "2014", "벡터 하나의\n병목"),
        ("1.8", "어텐션", "2014", "차례로 읽어\n느리다"),
        ("1.9", "셀프 어텐션", "2017", "순서를 모르고\n깊이 쌓기 어렵다"),
        ("1.10", "트랜스포머", "2017", "과제마다\n처음부터 학습"),
        ("1.11", "ELMo·GPT\nBERT", "2018", "글자가 아니어도?\n끝까지 키우면?"),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    w, h = 1.55, 1.15
    pos = []
    for k in range(6):
        pos.append((0.35 + k * 2.2, 3.95))
    for k in range(5):
        pos.append((0.35 + (5 - k) * 2.2 - 1.1, 1.0))
    for k, ((ch, name, year, left), (x, y)) in enumerate(zip(chain, pos)):
        last = k == len(chain) - 1
        fc = DATA_COLOR if last else (SOFT if k >= 7 else "white")
        box(ax, x, y, w, h, "", fc=fc, ec=DATA_COLOR if k >= 7 else INK_2, lw=1.5 if k >= 7 else 1.1)
        ax.text(x + 0.1, y + h - 0.2, ch, fontsize=9, color="white" if last else INK_2, weight="bold")
        ax.text(x + w - 0.1, y + h - 0.2, year, fontsize=8.5, color="white" if last else INK_2, ha="right")
        ax.text(x + w / 2, y + 0.45, name, ha="center", va="center", fontsize=10.5, color="white" if last else INK,
                weight="bold")
        # 남긴 문제: 다음 상자로 가는 화살표 옆
        if k < len(chain) - 1:
            nx, ny = pos[k + 1]
            if k < 5:
                arrow(ax, (x + w + 0.03, y + h / 2), (nx - 0.03, ny + h / 2), color=ACCENT, lw=1.4)
                ax.text((x + w + nx) / 2, y - 0.12, left, ha="center", va="top", fontsize=8.5, color=ACCENT)
            elif k == 5:
                arrow(ax, (x + w / 2, y - 0.03), (nx + w / 2, ny + h + 0.03), color=ACCENT, lw=1.4,
                      connectionstyle="arc3,rad=-0.35")
                ax.text(x + w + 0.15, (y + ny + h) / 2 + 0.1, left, ha="left", va="center", fontsize=8.5, color=ACCENT)
            else:
                arrow(ax, (x - 0.03, y + h / 2), (nx + w + 0.03, ny + h / 2), color=ACCENT, lw=1.4)
                ax.text((nx + w + x) / 2, y - 0.12, left, ha="center", va="top", fontsize=8.5, color=ACCENT)
        else:
            ax.text(x + w / 2, y - 0.12, left, ha="center", va="top", fontsize=8.5, color=ACCENT)
            arrow(ax, (x - 0.03, y + h / 2), (x - 0.6, y + h / 2), color=ACCENT, lw=1.4)
            ax.text(x - 0.72, y + h / 2, "2막", ha="right", va="center", fontsize=11, color=ACCENT, weight="bold")
    ax.text(0.35, 5.75, "1막 한 장 요약 — 앞 모델이 남긴 문제(주황 글씨)를 다음 모델이 푼다", fontsize=13, color=INK,
            weight="bold")
    ax.text(13.2, 0.25, "상자 위의 연도는 그 장의 대표 논문(또는 방법)이 나온 해입니다", ha="right", fontsize=8.5,
            color=INK_2)
    save(fig, "fig05_act1_genealogy.png")


if __name__ == "__main__":
    fig01_two_stage()
    fig02_context_direction()
    fig03_mlm_example()
    fig04_family_tree()
    fig05_act1_genealogy()
