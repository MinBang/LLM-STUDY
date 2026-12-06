"""2.7 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig05)을 그립니다. fig01과 fig02는 2.0과 같은 'seven' 녹음(Speech Commands 시험 데이터에서
소리가 가장 큰 것)을 쓰므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
학습 결과 그림은 노트북 01~03이 그립니다.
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


def seven():
    from llmstudy.data import load_speech_commands
    waves, _, _ = load_speech_commands(("seven",), split="test")
    return waves[np.argmax(np.abs(waves.astype(np.float32)).mean(1))].astype(np.float32) / 32768


def log_mel(wave):
    import torch

    from llmstudy.audio import log_mel_spectrogram
    return log_mel_spectrogram(torch.tensor(wave[None]))[0].numpy()


def inset_mel(fig, rect, mel, title=None):
    ax = fig.add_axes(rect)
    ax.imshow(mel.T, origin="lower", aspect="auto", cmap="magma")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9, color=INK_2)
    return ax


def inset_wave(fig, rect, wave, color=SOUND_C, title=None):
    ax = fig.add_axes(rect)
    ax.plot(np.arange(len(wave)) / SR, wave, color=color, lw=0.5)
    ax.set_xlim(0, len(wave) / SR)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9, color=INK_2)
    return ax


def fig01_composer():
    """비유: 작곡가(글 → 악보 = 멜 스펙트로그램)와 연주자(악보 → 소리 = 보코더), 그리고 소리 토큰을 이어 쓰는 새 방식."""
    w = seven()[8000:16000]
    mel = log_mel(w)
    fig = plt.figure(figsize=(12, 6.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.text(0.2, 5.9, "① 전통적인 TTS: 작곡가와 연주자의 2인조", fontsize=12.5, weight="bold", color=INK)
    box(ax, 0.3, 4.2, 1.6, 0.9, "글\n'seven'", "white", fs=11)
    arrow(ax, (2.0, 4.65), (2.7, 4.65))
    box(ax, 2.8, 4.0, 2.3, 1.3, "작곡가\n= 음향 모델\n(Tacotron, FastSpeech)", DATA_SOFT, ec=DATA, fs=10, weight="bold")
    arrow(ax, (5.2, 4.65), (5.9, 4.65))
    inset_mel(fig, [6.0 / 12, 4.0 / 6.2, 1.6 / 12, 1.3 / 6.2], mel)
    ax.text(6.8, 3.75, "악보 = 멜 스펙트로그램", ha="center", fontsize=9.5, color=INK_2)
    arrow(ax, (7.7, 4.65), (8.4, 4.65))
    box(ax, 8.5, 4.0, 1.7, 1.3, "연주자\n= 보코더\n(WaveNet, HiFi-GAN)", ACCENT_SOFT, ec=ACCENT, fs=10, weight="bold")
    arrow(ax, (10.3, 4.65), (10.8, 4.65))
    inset_wave(fig, [10.85 / 12, 4.1 / 6.2, 1.05 / 12, 1.1 / 6.2], w)
    ax.text(11.37, 3.75, "소리", ha="center", fontsize=9.5, color=INK_2)

    ax.text(0.2, 2.95, "② 코덱 언어 모델: 소리를 토큰으로 바꿔, GPT처럼 다음 소리 토큰을 이어 쓴다", fontsize=12.5, weight="bold",
            color=INK)
    box(ax, 0.3, 1.2, 1.6, 0.9, "글\n'seven'", "white", fs=11)
    arrow(ax, (2.0, 1.65), (2.7, 1.65))
    rng = np.random.default_rng(7)
    toks = rng.integers(0, 1024, 7)
    for i, tk in enumerate(toks):
        fc = SOUND_SOFT if i < 5 else "white"
        box(ax, 2.8 + i * 0.72, 1.35, 0.64, 0.6, str(tk), fc, ec=SOUND_C if i < 5 else FADED, fs=9, round_=False)
    ax.text(2.8 + 5 * 0.72 + 0.32, 2.15, "다음은?", ha="center", fontsize=9.5, color=ACCENT)
    ax.text(4.9, 0.95, "소리 토큰(오디오 코덱의 코드북 번호, 숫자는 예시)을 하나씩 이어 쓴다", ha="center", fontsize=9.5, color=INK_2)
    arrow(ax, (7.9, 1.65), (8.4, 1.65))
    box(ax, 8.5, 1.0, 1.7, 1.3, "코덱 디코더\n토큰 → 소리\n(EnCodec)", SOUND_SOFT, ec=SOUND_C, fs=10, weight="bold")
    arrow(ax, (10.3, 1.65), (10.8, 1.65))
    inset_wave(fig, [10.85 / 12, 1.1 / 6.2, 1.05 / 12, 1.1 / 6.2], w)
    ax.text(11.37, 0.75, "소리", ha="center", fontsize=9.5, color=INK_2)
    save(fig, "fig01_composer.png")


def fig02_pipeline():
    """TTS 파이프라인: 글 → 텍스트 처리(정규화, 발음 변환) → 음향 모델 → 멜 → 보코더 → 파형."""
    w = seven()[8000:16000]
    mel = log_mel(w)
    fig = plt.figure(figsize=(13, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    stages = [(0.2, "글", "'7'", "white", INK_2),
              (2.2, "① 텍스트 처리", "정규화: '7' → 'seven'\n발음 변환: [s ɛ v ə n]", NEUTRAL_FILL, INK_2),
              (5.2, "② 음향 모델", "음소 5개 →\n멜 프레임 수십 개", DATA_SOFT, DATA),
              (9.1, "③ 보코더", "멜 → 파형\n(위상까지 채워 넣기)", ACCENT_SOFT, ACCENT)]
    widths = [1.5, 2.5, 2.3, 2.2]
    for (x, title, body, fc, ec), wd in zip(stages, widths):
        box(ax, x, 1.4, wd, 1.6, body, fc, ec=ec, fs=10)
        ax.text(x + wd / 2, 3.2, title, ha="center", fontsize=11, weight="bold", color=INK)
    for x0, x1 in [(1.75, 2.15), (4.75, 5.15), (7.55, 7.75), (8.85, 9.05), (11.35, 11.6)]:
        arrow(ax, (x0, 2.2), (x1, 2.2))
    inset_mel(fig, [7.8 / 13, 1.5 / 4.4, 1.0 / 13, 1.4 / 4.4], mel)
    ax.text(8.3, 1.15, "멜 스펙트로그램", ha="center", fontsize=9, color=INK_2)
    inset_wave(fig, [11.65 / 13, 1.6 / 4.4, 1.2 / 13, 1.2 / 4.4], w)
    ax.text(12.25, 1.15, "파형", ha="center", fontsize=9, color=INK_2)
    ax.add_patch(Rectangle((5.1, 0.35), 6.25, 0.55, fc="white", ec=SOUND_C, lw=1.2, ls="--"))
    ax.text(8.2, 0.62, "종단간 모델(VITS)은 ②와 ③을 하나로 합쳐 음소에서 파형을 바로 만든다", ha="center", fontsize=9.8,
            color=SOUND_C)
    ax.text(0.2, 4.1, "TTS 파이프라인: 2.6의 음성 인식을 거꾸로 거슬러 간다", fontsize=12.5, weight="bold", color=INK)
    save(fig, "fig02_pipeline.png")


def fig03_ar_nar():
    """자기회귀(프레임을 하나씩, 앞 프레임을 보고) vs 비자기회귀(길이를 먼저 정하고 한꺼번에)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    for ax in axes:
        ax.set_xlim(0, 6.2)
        ax.set_ylim(-0.9, 4.6)
        ax.axis("off")
    ax = axes[0]
    ax.text(0.1, 4.3, "자기회귀 (Tacotron 2, Transformer TTS)", fontsize=12, weight="bold", color=INK)
    box(ax, 0.2, 0.4, 5.8, 0.6, "인코더: 음소 [s ɛ v ə n]", DATA_SOFT, ec=DATA, fs=10)
    for i in range(6):
        x = 0.35 + i * 0.95
        box(ax, x, 2.6, 0.7, 0.7, f"프레임\n{i + 1}", SOUND_SOFT if i < 4 else "white", ec=SOUND_C if i < 4 else FADED,
            fs=8.5, round_=False)
        if i < 5:
            ax.add_patch(FancyArrowPatch((x + 0.62, 3.3), (x + 0.95 + 0.08, 3.3), connectionstyle="arc3,rad=-0.6",
                                         arrowstyle="-|>", mutation_scale=9, color=ACCENT, lw=1.1))
        arrow(ax, (x + 0.35, 1.05), (x + 0.35, 2.55), color=FADED, lw=0.8, ms=7)
    ax.text(3.1, 3.95, "앞에서 만든 프레임을 보고 다음 프레임을 하나씩", ha="center", fontsize=9.5, color=ACCENT)
    ax.text(3.1, -0.15, "어텐션이 어디를 읽을지 정한다\n(읽다가 건너뛰거나 되풀이하는 실수가 생길 수 있음)", ha="center", fontsize=9,
            color=INK_2, va="top")
    ax = axes[1]
    ax.text(0.1, 4.3, "비자기회귀 (FastSpeech 2, VITS)", fontsize=12, weight="bold", color=INK)
    box(ax, 0.2, 0.4, 5.8, 0.6, "인코더: 음소 [s ɛ v ə n] + 길이 예측 (3, 2, 4, 2, 5)", DATA_SOFT, ec=DATA, fs=10)
    for i in range(6):
        x = 0.35 + i * 0.95
        box(ax, x, 2.6, 0.7, 0.7, f"프레임\n{i + 1}", SOUND_SOFT, ec=SOUND_C, fs=8.5, round_=False)
        arrow(ax, (x + 0.35, 1.05), (x + 0.35, 2.55), color=SOUND_C, lw=1.0, ms=8)
    ax.text(3.1, 3.95, "길이를 먼저 정해 두고, 모든 프레임을 한꺼번에", ha="center", fontsize=9.5, color=SOUND_C)
    ax.text(3.1, -0.15, "빠르고, 건너뛰거나 되풀이하지 않는다\n(대신 길이 예측이 따로 필요하다)", ha="center", fontsize=9, color=INK_2,
            va="top")
    save(fig, "fig03_ar_nar.png")


def fig04_length_regulator():
    """길이 조절기: 음소 벡터를 예측한 길이만큼 복사해 프레임 줄을 만든다."""
    phones = ["s", "ɛ", "v", "ə", "n"]
    durs = [3, 2, 4, 2, 5]
    colors = [DATA_SOFT, SOUND_SOFT, ACCENT_SOFT, "#fff2b3", NEUTRAL_FILL]
    edges = [DATA, SOUND_C, ACCENT, "#c9a600", INK_2]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(-1.2, 17)
    ax.set_ylim(-0.6, 4.4)
    ax.axis("off")
    w = 0.9
    for i, (p, d) in enumerate(zip(phones, durs)):
        x = 1.2 + i * 2.4
        box(ax, x, 3.0, w * 1.4, 0.8, f"h{i + 1}\n[{p}]", colors[i], ec=edges[i], fs=10, round_=False)
        ax.text(x + 0.63, 2.62, f"d{i + 1} = {d}", ha="center", fontsize=10, color=edges[i], weight="bold")
    start = 0
    for i, d in enumerate(durs):
        for k in range(d):
            x = start + k
            box(ax, x * w + 0.0, 0.4, w * 0.92, 0.8, f"h{i + 1}", colors[i], ec=edges[i], fs=9, round_=False)
        src_x = 1.2 + i * 2.4 + 0.63
        mid = (start + d / 2) * w
        arrow(ax, (src_x, 2.45), (mid, 1.3), color=edges[i], lw=1.1, ms=9)
        start += d
    ax.text(-1.1, 3.4, "음소 벡터", fontsize=10, color=INK, va="center")
    ax.text(-1.1, 0.8, "프레임", fontsize=10, color=INK, va="center")
    ax.text(start * w / 2, -0.35, f"프레임 수 T = 3 + 2 + 4 + 2 + 5 = {sum(durs)}  (프레임 하나 = 10ms라면 0.16초)",
            ha="center", fontsize=10.5, color=INK)
    ax.text(-1.1, 4.25, "길이 조절기: 음소마다 '몇 프레임 동안 낼지'(d)를 예측해, 그만큼 복사해 늘인다", fontsize=12, weight="bold",
            color=INK)
    save(fig, "fig04_length_regulator.png")


def fig05_valle():
    """VALL-E: 글(음소) + 3초 목소리 견본의 코덱 토큰 → 자기회귀로 코드북 1, 비자기회귀로 코드북 2~8 → 디코더."""
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 14.3)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    ax.text(0.2, 5.5, "VALL-E: 3초 목소리 견본을 이어서, 그 목소리로 글을 읽는 소리 토큰을 쓴다", fontsize=12.5, weight="bold",
            color=INK)
    box(ax, 0.2, 3.9, 2.6, 0.7, "글(음소): 'seven …'", DATA_SOFT, ec=DATA, fs=10)
    box(ax, 0.2, 2.9, 2.6, 0.7, "3초 목소리 견본\n(코덱 토큰)", SOUND_SOFT, ec=SOUND_C, fs=9.5)
    box(ax, 3.4, 3.1, 2.6, 1.3, "① 자기회귀 트랜스포머\n코드북 1을 하나씩", ACCENT_SOFT, ec=ACCENT, fs=10, weight="bold")
    arrow(ax, (2.85, 4.25), (3.35, 3.95))
    arrow(ax, (2.85, 3.25), (3.35, 3.55))
    box(ax, 3.4, 1.0, 2.6, 1.3, "② 비자기회귀 트랜스포머\n코드북 2~8을\n(한 층씩) 한꺼번에", NEUTRAL_FILL, ec=INK_2, fs=9.5,
        weight="bold")
    arrow(ax, (4.7, 3.05), (4.7, 2.35))
    gx, gy, cw, ch = 6.6, 0.7, 0.4, 0.42
    for q in range(8):
        for t in range(10):
            if t < 3:
                fc, ec = SOUND_SOFT, SOUND_C
            elif q == 0:
                fc, ec = ACCENT_SOFT, ACCENT
            else:
                fc, ec = NEUTRAL_FILL, INK_2
            ax.add_patch(Rectangle((gx + t * cw, gy + (7 - q) * ch), cw * 0.9, ch * 0.85, fc=fc, ec=ec, lw=0.7))
        ax.text(gx + 10 * cw + 0.1, gy + (7 - q) * ch + ch * 0.42, f"코드북 {q + 1}", va="center", fontsize=8.3,
                color=ACCENT if q == 0 else INK_2)
    ax.text(gx + 1.5 * cw, gy + 8 * ch + 0.15, "견본", ha="center", fontsize=9, color=SOUND_C)
    ax.text(gx + 6.5 * cw, gy + 8 * ch + 0.15, "새로 만드는 부분 →", ha="center", fontsize=9, color=INK)
    arrow(ax, (6.05, 3.75), (gx - 0.05, gy + 7.4 * ch), color=ACCENT, lw=1.3)
    arrow(ax, (6.05, 1.65), (gx - 0.05, gy + 3.5 * ch), color=INK_2, lw=1.3)
    dx = gx + 10 * cw + 1.2
    arrow(ax, (dx, gy + 4 * ch), (dx + 0.45, gy + 4 * ch))
    box(ax, dx + 0.5, gy + 2.9 * ch, 1.5, 0.9, "EnCodec\n디코더", SOUND_SOFT, ec=SOUND_C, fs=10, weight="bold")
    arrow(ax, (dx + 2.05, gy + 4 * ch), (dx + 2.6, gy + 4 * ch))
    ax.text(dx + 2.7, gy + 4 * ch, "소리", va="center", fontsize=10, color=INK)
    ax.text(6.6, 0.25, "주황 = ①이 만드는 코드북 1, 회색 = ②가 만드는 코드북 2~8.  토큰은 1초에 75프레임 × 코드북 8개(6kbps)",
            fontsize=9.3, color=INK_2)
    save(fig, "fig05_valle.png")


if __name__ == "__main__":
    fig01_composer()
    fig02_pipeline()
    fig03_ar_nar()
    fig04_length_regulator()
    fig05_valle()
