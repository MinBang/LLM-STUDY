"""2.5 README의 개념 그림을 그리는 스크립트.

실행(저장소 최상위 폴더에서):
    pip install koreanize-matplotlib
    python act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/images/make_figures.py

이 스크립트는 개념 그림(fig01~fig06)을 그립니다. 2.0과 같은 'seven' 녹음(Speech Commands 시험 데이터에서
소리가 가장 큰 것)을 쓰므로 llmstudy 패키지가 필요합니다(처음이면 데이터를 내려받습니다).
학습 결과 그림은 노트북 01~03이 그립니다.
색은 STYLE_GUIDE.md 6절의 색표를 따릅니다. 2막 2부(소리)의 주인공 색은 청록입니다.
"""
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  한글 글꼴(나눔고딕) 설정
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parent

INK, INK_2 = "#191919", "#666666"
NEUTRAL_FILL = "#efefef"
FADED = "#b3b3b3"
DATA, ACCENT = "#6a4ce2", "#f47230"
SOUND_C, SOUND_SOFT = "#00b894", "#d4f3ec"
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


def seven():
    """2.0과 같은 'seven': Speech Commands 시험 데이터에서 소리가 가장 큰 녹음(-1~1)."""
    from llmstudy.data import load_speech_commands
    waves, _, _ = load_speech_commands(("seven",), split="test")
    return waves[np.argmax(np.abs(waves.astype(np.float32)).mean(1))].astype(np.float64) / 32768


def log_mel(wave, n_mels=40, win=400, hop=160, n_fft=512):
    import torch

    from llmstudy.audio import log_mel_spectrogram
    return log_mel_spectrogram(torch.tensor(wave[None], dtype=torch.float32), n_mels, win, hop, n_fft)[0].numpy()


def spec_db(wave, win=400, hop=160, n_fft=512):
    import torch

    from llmstudy.audio import power_spectrogram
    p = power_spectrogram(torch.tensor(wave[None], dtype=torch.float32), win, hop, n_fft)[0].numpy()
    return 10 * np.log10(p + 1e-10)


# ---------------------------------------------------------------------------
def fig01_score():
    """비유: 스펙트로그램은 소리의 악보. 가로 = 시간, 세로 = 음의 높이, 진하기 = 세기."""
    w = seven()
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 2.2], wspace=0.18, hspace=0.35)

    # 왼쪽: 악보(피아노 롤)
    ax = fig.add_subplot(gs[:, 0])
    notes = [(0.0, 0.5, 60), (0.5, 0.5, 64), (1.0, 0.5, 67), (1.5, 1.0, 72), (1.5, 1.0, 64), (1.5, 1.0, 67)]
    for t0, dur, pitch in notes:
        ax.add_patch(Rectangle((t0, pitch - 0.45), dur - 0.05, 0.9, fc=DATA, ec="white", lw=1))
    ax.set_xlim(-0.1, 2.6)
    ax.set_ylim(57, 75)
    ax.set_yticks([60, 64, 67, 72], ["도", "미", "솔", "높은 도"])
    ax.set_xticks([0, 1, 2], ["0박", "2박", "4박"])
    ax.set_xlabel("시간 →")
    ax.set_ylabel("음의 높이 ↑")
    ax.set_title("악보(피아노 롤): 언제, 어떤 높이의 음을", fontsize=11.5)
    ax.text(1.98, 73.2, "화음: 세 음을 한꺼번에", ha="center", fontsize=10, color=INK_2)
    ax.spines[["top", "right"]].set_visible(False)

    # 오른쪽 위: 파형
    t = np.arange(len(w)) / SR
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.plot(t, w, color=SOUND_C, lw=0.6)
    ax1.set_xlim(0, 1)
    ax1.set_yticks([])
    ax1.set_xticks([])
    ax1.set_title('"seven"의 파형: 1초 = 숫자 16,000개', fontsize=11.5)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)

    # 오른쪽 아래: 스펙트로그램
    ax2 = fig.add_subplot(gs[1, 1])
    S = spec_db(w)
    ax2.imshow(S.T, origin="lower", aspect="auto", cmap="magma", extent=(0, len(S) * 0.01, 0, SR / 2 / 1000),
               vmin=S.max() - 80, vmax=S.max())
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("시간(초) →")
    ax2.set_ylabel("주파수(kHz) ↑")
    ax2.set_title("스펙트로그램: 소리의 악보 (밝을수록 그 높이의 소리가 셈)", fontsize=11.5)
    save(fig, "fig01_score.png")


# ---------------------------------------------------------------------------
def fig02_sampling():
    """샘플링과 양자화, 그리고 나이퀴스트 주파수를 넘으면 생기는 겹침(에일리어싱)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7))
    # ① 샘플링
    ax = axes[0]
    tt = np.linspace(0, 2, 1000)
    ax.plot(tt, np.sin(2 * np.pi * tt), color=FADED, lw=1.5)
    ts = np.arange(0, 2.0001, 1 / 8)
    ax.vlines(ts, 0, np.sin(2 * np.pi * ts), color=SOUND_C, lw=1.2)
    ax.plot(ts, np.sin(2 * np.pi * ts), "o", color=SOUND_C, ms=6)
    ax.set_title("① 샘플링: 일정한 간격으로 재기", fontsize=11.5)
    ax.set_xlabel("시간 (주기 단위)")
    ax.set_yticks([-1, 0, 1])
    ax.text(1.0, -1.42, "한 주기에 8번 → 샘플링 레이트 = 주파수 × 8", ha="center", fontsize=9.5, color=INK_2)
    ax.set_ylim(-1.6, 1.3)
    # ② 양자화
    ax = axes[1]
    levels = 8                                  # 3비트
    q = np.round((np.sin(2 * np.pi * ts) + 1) / 2 * (levels - 1)) / (levels - 1) * 2 - 1
    ax.plot(tt, np.sin(2 * np.pi * tt), color=FADED, lw=1.5)
    for y in np.linspace(-1, 1, levels):
        ax.axhline(y, color=NEUTRAL_FILL, lw=1, zorder=0)
    ax.step(ts, q, where="mid", color=DATA, lw=1.2)
    ax.plot(ts, q, "o", color=DATA, ms=6)
    ax.set_title("② 양자화: 정해진 눈금에 맞추기", fontsize=11.5)
    ax.set_xlabel("시간 (주기 단위)")
    ax.set_yticks([-1, 0, 1])
    ax.text(1.0, -1.42, "3비트 = 눈금 8개 (CD와 Speech Commands는 16비트 = 65,536개)", ha="center", fontsize=9.5,
            color=INK_2)
    ax.set_ylim(-1.6, 1.3)
    # ③ 에일리어싱
    ax = axes[2]
    fs = 16.0                                   # kHz
    tt = np.linspace(0, 1.0, 2000)              # ms
    ax.plot(tt, np.sin(2 * np.pi * 9 * tt), color=FADED, lw=1.0, label="9kHz (실제 소리)")
    ax.plot(tt, -np.sin(2 * np.pi * 7 * tt), color=ACCENT, lw=1.6, label="7kHz (거꾸로 뒤집힌)")
    ts2 = np.arange(0, 1.0001, 1 / fs)
    ax.plot(ts2, np.sin(2 * np.pi * 9 * ts2), "o", color=SOUND_C, ms=6, zorder=5, label="16kHz로 잰 값")
    ax.set_title("③ 겹침: 8kHz를 넘는 소리는 다른 소리로 둔갑", fontsize=11.5)
    ax.set_xlabel("시간 (ms)")
    ax.set_yticks([-1, 0, 1])
    ax.set_ylim(-1.6, 1.6)
    ax.legend(fontsize=8.5, loc="lower left", ncol=3, frameon=False, handlelength=1.2, columnspacing=0.8,
              bbox_to_anchor=(-0.02, -0.02))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig02_sampling.png")


# ---------------------------------------------------------------------------
def fig03_fourier():
    """푸리에 변환: 복잡한 소리 = 여러 사인파의 합. 거꾸로, 섞인 소리에서 사인파들을 찾아낸다."""
    t = np.arange(0, 0.02, 1 / SR)                # 20ms
    parts = [(262, 1.0, "도 262Hz"), (330, 0.7, "미 330Hz"), (392, 0.5, "솔 392Hz")]
    fig = plt.figure(figsize=(13.5, 4.6))
    gs = fig.add_gridspec(3, 3, width_ratios=[1.1, 1.1, 1.2], wspace=0.35, hspace=0.25)
    total = np.zeros_like(t)
    for i, (f, a, name) in enumerate(parts):
        y = a * np.sin(2 * np.pi * f * t)
        total += y
        ax = fig.add_subplot(gs[i, 0])
        ax.plot(t * 1000, y, color=DATA, lw=1.4)
        ax.set_ylim(-1.1, 1.1)
        ax.set_yticks([])
        ax.set_xticks([] if i < 2 else [0, 10, 20])
        ax.text(20.5, 0, name, fontsize=10, color=INK, va="center")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_title("사인파 세 개", fontsize=11.5, loc="left")
        if i == 2:
            ax.set_xlabel("시간 (ms)")
    ax = fig.add_subplot(gs[:, 1])
    ax.plot(t * 1000, total, color=SOUND_C, lw=1.6)
    ax.set_title("더하면: 화음 '도미솔'의 파형", fontsize=11.5)
    ax.set_xlabel("시간 (ms)")
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.text(10, -2.55, "파형만 보면 어떤 음이 섞였는지 알기 어렵습니다", ha="center", fontsize=9.5, color=INK_2)
    ax.set_ylim(-2.7, 2.4)
    # 스펙트럼: 1초짜리로 계산
    t1 = np.arange(0, 1.0, 1 / SR)
    tot1 = sum(a * np.sin(2 * np.pi * f * t1) for f, a, _ in parts)
    spec = np.abs(np.fft.rfft(tot1)) / (len(t1) / 2)
    freqs = np.fft.rfftfreq(len(t1), 1 / SR)
    ax = fig.add_subplot(gs[:, 2])
    keep = freqs <= 600
    ax.plot(freqs[keep], spec[keep], color=ACCENT, lw=1.8)
    for f, a, name in parts:
        ax.text(f, a + 0.06, name.split()[0], ha="center", fontsize=10.5, color=INK)
    ax.set_xlim(150, 500)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("주파수 (Hz)")
    ax.set_ylabel("세기")
    ax.set_title("푸리에 변환: 어떤 높이가 얼마나 섞였나", fontsize=11.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig03_fourier.png")


# ---------------------------------------------------------------------------
def fig04_stft():
    """STFT: 창으로 짧게 잘라 푸리에 변환하고, 홉만큼 옮겨 가며 되풀이해 세로줄로 쌓는다."""
    w = seven()
    S = spec_db(w)
    fig = plt.figure(figsize=(13.5, 5.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.5, 0.75, 1.5], height_ratios=[1, 1.5], wspace=0.3, hspace=0.75)
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(len(w)) / SR
    ax.plot(t * 1000, w, color=SOUND_C, lw=0.5)
    starts = [560, 570, 580]                    # ms
    for k, s0 in enumerate(starts):
        ax.add_patch(Rectangle((s0, -1.0 + 0.08 * k), 25, 2.0 - 0.16 * k, fill=False, ec=ACCENT, lw=1.6 - 0.4 * k,
                               alpha=1.0 - 0.3 * k))
    ax.annotate("창 25ms (숫자 400개)", xy=(560, 0.7), xytext=(330, 0.75), fontsize=10, color=ACCENT, va="center",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.8))
    ax.annotate("10ms씩 옮김 (홉 160개)", xy=(570, -0.75), xytext=(330, -0.75), fontsize=10, color=ACCENT,
                va="center", arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.8))
    ax.set_xlim(0, 1000)
    ax.set_ylim(-1.1, 1.1)
    ax.set_yticks([])
    ax.set_xlabel("시간 (ms)")
    ax.set_title('① "seven"의 파형을 25ms 창으로 자르고, 10ms씩 옮기며 되풀이', fontsize=11.5, loc="left")
    ax.spines[["top", "right", "left"]].set_visible(False)
    # 한 창의 스펙트럼
    ax = fig.add_subplot(gs[1, 1])
    col = S[57]
    freqs = np.linspace(0, SR / 2, len(col)) / 1000
    ax.plot(col, freqs, color=ACCENT, lw=1.2)
    ax.set_ylim(0, 8)
    ax.set_xlabel("세기 (dB)")
    ax.set_ylabel("주파수 (kHz)")
    ax.set_title("② 창 하나를\n푸리에 변환", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    # 스펙트로그램
    ax = fig.add_subplot(gs[1, 2])
    ax.imshow(S.T, origin="lower", aspect="auto", cmap="magma", extent=(0, len(S) * 10, 0, 8), vmin=S.max() - 80,
              vmax=S.max())
    ax.axvline(575, color=ACCENT, lw=1.4)
    ax.set_xlabel("시간 (ms)")
    ax.set_ylabel("주파수 (kHz)")
    ax.set_title(f"③ 세로줄로 쌓으면 스펙트로그램 ({len(S)}줄 × {S.shape[1]}칸)", fontsize=11)
    # 왼쪽 아래: 설명
    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off")
    lines = ["창 하나 = 프레임 하나 = 세로줄 하나", "", "1초 → 프레임 98개 (2.0의 토큰 수)",
             "세로줄 한 칸 = 주파수 31.25Hz 너비", "(512칸 FFT → 0~8kHz를 257칸으로)"]
    for k, line in enumerate(lines):
        ax.text(0.02, 0.9 - k * 0.17, line, fontsize=10.5, color=INK if k == 0 else INK_2, transform=ax.transAxes)
    save(fig, "fig04_stft.png")


# ---------------------------------------------------------------------------
def fig05_window():
    """창 크기의 저울질: 짧은 창은 시간에, 긴 창은 주파수에 또렷하다."""
    t = np.arange(0, 1.0, 1 / SR)
    x = 0.5 * np.sin(2 * np.pi * 1000 * t) + 0.5 * np.sin(2 * np.pi * 1150 * t)    # 가까운 두 음
    for c in (0.3, 0.32, 0.6):                                                     # 짧은 딸깍 소리 세 번
        idx = int(c * SR)
        x[idx:idx + 16] += 2.0
    import torch

    from llmstudy.audio import power_spectrogram
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8))
    for ax, (win, nfft, title) in zip(axes, ((128, 512, "짧은 창 8ms: 딸깍 세 번이 또렷, 두 음은 한 띠로 뭉개짐"),
                                             (2048, 2048, "긴 창 128ms: 두 음(1,000·1,150Hz)이 또렷, 딸깍은 번짐"))):
        P = power_spectrogram(torch.tensor(x[None], dtype=torch.float32), win, 64, nfft)[0].numpy()
        D = 10 * np.log10(P + 1e-10)
        ax.imshow(D.T, origin="lower", aspect="auto", cmap="magma", extent=(0, 1000, 0, 8), vmin=D.max() - 60,
                  vmax=D.max())
        ax.set_ylim(0.6, 1.6)
        ax.set_xlabel("시간 (ms)")
        ax.set_ylabel("주파수 (kHz)")
        ax.set_title(title, fontsize=10.5)
    save(fig, "fig05_window.png")


# ---------------------------------------------------------------------------
def fig06_mel():
    """멜 눈금: 낮은 소리는 촘촘하게, 높은 소리는 성기게. 멜 필터뱅크는 멜 눈금에서 같은 간격의 세모꼴 필터."""
    from llmstudy.audio import hz_to_mel, mel_filterbank
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    f = np.linspace(0, 8000, 400)
    ax.plot(f, hz_to_mel(f), color=SOUND_C, lw=2)
    for f0, f1, col in ((100, 200, ACCENT), (7000, 7100, DATA)):
        m0, m1 = hz_to_mel(f0), hz_to_mel(f1)
        ax.hlines([m0, m1], 0, [f0, f1], color=col, lw=0.8, ls="--")
        ax.vlines([f0, f1], 0, [m0, m1], color=col, lw=0.8, ls="--")
        ax.text(f1 + 150, (m0 + m1) / 2, f"{f0:,}→{f1:,}Hz: 멜 {m1 - m0:.0f} 차이", fontsize=9.5, color=col,
                va="center")
    ax.set_xlabel("주파수 (Hz)")
    ax.set_ylabel("멜")
    ax.set_title("멜 눈금: 같은 100Hz 차이도 낮은 곳에서 크게 들린다", fontsize=11)
    ax.set_xlim(0, 8000)
    ax.set_ylim(0, 3000)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axes[1]
    fb = mel_filterbank(40, 512).numpy()
    freqs = np.linspace(0, SR / 2, fb.shape[0])
    for m in range(fb.shape[1]):
        ax.plot(freqs, fb[:, m], color=SOUND_C if m % 2 == 0 else DATA, lw=1.0)
    ax.set_xlabel("주파수 (Hz)")
    ax.set_ylabel("가중치")
    ax.set_title("멜 필터 40개: 낮은 곳은 좁고 촘촘하게, 높은 곳은 넓고 성기게", fontsize=11)
    ax.set_xlim(0, 8000)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    save(fig, "fig06_mel.png")


if __name__ == "__main__":
    fig01_score()
    fig02_sampling()
    fig03_fourier()
    fig04_stft()
    fig05_window()
    fig06_mel()
