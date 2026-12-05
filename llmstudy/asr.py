"""2.6 듣는 트랜스포머: 숫자를 이어 말한 소리 만들기, CTC, 트랜스포머 받아쓰기 모델, CER과 WER.

2.6 노트북(01_build_ctc_asr.ipynb, 02_lab_ctc_token_length.ipynb)에서 만든 코드를 정리한 모듈입니다.

    from llmstudy.asr import DigitSequences, CTCTransformer, train_ctc, transcribe, error_rate
    train = DigitSequences(*load_speech_commands(split="train"))   # 한 사람이 숫자 2~5개를 이어 말한 4초짜리 소리
    waves, texts, digits = train.sample(64, np.random.default_rng(0))
    model = CTCTransformer()                                       # 프레임 4개(40ms)를 토큰 하나로: 토큰 99개
    train_ctc(model, train, steps=3000)
    error_rate(texts, transcribe(model, waves))                    # CER(%)
"""
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.audio import SAMPLE_RATE, frames, log_mel_spectrogram, to_float
from llmstudy.data import DIGIT_WORDS
from llmstudy.transformer import EncoderBlock, sinusoidal_encoding

__all__ = ["VOCAB", "BLANK", "encode", "decode", "collapse", "greedy_decode", "min_ctc_length", "ctc_neg_log_likelihood",
           "edit_operations", "error_rate", "trim_silence", "DigitSequences", "CTCTransformer", "set_normalization",
           "train_ctc", "ctc_log_probs", "transcribe"]

VOCAB = "_ abcdefghijklmnopqrstuvwxyz"     # 0번 '_'는 빈칸(blank), 1번은 띄어쓰기, 그 뒤로 알파벳 26자
BLANK = 0
_CHAR2ID = {c: i for i, c in enumerate(VOCAB)}


def encode(text):
    """글 → 번호 목록. 'one two' → [16, 15, 6, 1, 21, 24, 16]"""
    return [_CHAR2ID[c] for c in text]


def decode(ids):
    return "".join(VOCAB[i] for i in ids)


def collapse(ids, blank=BLANK):
    """CTC 축약 규칙: 연속으로 반복된 것을 하나로 합친 뒤 빈칸을 지운다."""
    out, prev = [], None
    for i in ids:
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out


def greedy_decode(logits):
    """(B, T, V) 점수 → 토큰마다 가장 높은 것을 고르고(그리디) 축약한 글 B개."""
    return [decode(collapse(row.tolist())) for row in logits.argmax(-1)]


def min_ctc_length(target):
    """정답을 내려면 필요한 최소 토큰 수: 글자 수 + 바로 이웃해 반복되는 글자 쌍의 수(사이에 빈칸이 하나씩 필요)."""
    return len(target) + sum(a == b for a, b in zip(target, target[1:]))


def ctc_neg_log_likelihood(log_probs, target, blank=BLANK):
    """CTC 손실 -log P(y|x)를 동적 계획법(앞으로 가기, forward)으로 계산한다. 공부용으로 한 문장씩.

    log_probs: (T, V) 토큰마다의 로그 확률. target: 글자 번호 목록(빈칸 없음).
    정답 사이사이와 양 끝에 빈칸을 끼운 줄 ext(길이 2L+1)를 만들고, alpha[s] = '지금까지의 토큰으로
    ext의 s번째 칸에 와 있는 모든 경로의 확률 합'을 토큰 하나씩 옮기며 갱신한다(로그 공간에서).
    """
    ext = [blank]
    for c in target:
        ext += [c, blank]
    S = len(ext)
    neg_inf = torch.tensor(float("-inf"))
    alpha = torch.full((S,), float("-inf"))
    alpha[0] = log_probs[0, ext[0]]
    if S > 1:
        alpha[1] = log_probs[0, ext[1]]
    for t in range(1, log_probs.size(0)):
        stay = alpha
        step1 = torch.cat([neg_inf[None], alpha[:-1]])
        step2 = torch.cat([neg_inf[None].expand(2), alpha[:-2]])
        skip_ok = torch.tensor([s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] for s in range(S)])
        step2 = torch.where(skip_ok, step2, neg_inf)
        alpha = torch.logsumexp(torch.stack([stay, step1, step2]), 0) + log_probs[t, ext]
    return -torch.logsumexp(alpha[-2:], 0) if S > 1 else -alpha[-1]


def edit_operations(ref, hyp):
    """편집 거리(레벤슈타인 거리)와 그 내역: (바뀐 것 S, 빠진 것 D, 끼어든 것 I). ref, hyp는 글자열 또는 낱말 목록."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:                      # 표를 거꾸로 따라가며 어떤 고침이었는지 센다
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += int(ref[i - 1] != hyp[j - 1])
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D, i = D + 1, i - 1
        else:
            I, j = I + 1, j - 1
    return S, D, I


def error_rate(refs, hyps, unit="char"):
    """CER(unit="char") 또는 WER(unit="word"), %. 모든 문장의 (S + D + I)를 더해 정답 길이의 합으로 나눈다."""
    errors = total = 0
    for r, h in zip(refs, hyps):
        if unit == "word":
            r, h = r.split(), h.split()
        errors += sum(edit_operations(r, h))
        total += len(r)
    return 100 * errors / total


def trim_silence(wave, top_db=30, pad=0.05):
    """앞뒤의 조용한 부분을 잘라 낸다. 20ms 프레임의 세기(dB)가 가장 센 프레임보다 top_db 넘게 작으면 조용하다고 본다."""
    x = to_float(np.asarray(wave)[None])
    e = 10 * torch.log10((frames(x, 320, 160)[0] ** 2).mean(-1) + 1e-10)
    loud = np.flatnonzero((e > e.max() - top_db).numpy())
    start = max(0, loud[0] * 160 - int(pad * SAMPLE_RATE))
    end = min(len(wave), loud[-1] * 160 + 320 + int(pad * SAMPLE_RATE))
    return wave[start:end]


class DigitSequences:
    """Speech Commands의 숫자 낱말 녹음을 이어 붙여 '숫자 여러 개를 이어 말한 소리'를 만든다.

    녹음마다 앞뒤의 조용한 부분을 잘라 두고, 한 번에 한 사람을 골라 그 사람의 녹음 min_digits~max_digits개를
    0.05~0.3초 쉬며 이어 붙인다. seconds초(기본 4초)에 들어가지 않으면 쉼을 줄이고, 그래도 넘치면 뒤의 숫자를 뺀다.
    """

    def __init__(self, waves, labels, speakers, min_digits=2, max_digits=5, seconds=4.0, gap=(0.05, 0.3)):
        self.clips = [trim_silence(w) for w in waves]
        self.labels = np.asarray(labels)
        self.length = int(seconds * SAMPLE_RATE)
        self.min_digits, self.max_digits, self.gap = min_digits, max_digits, gap
        speakers = np.asarray(speakers)
        self.by_speaker = [np.flatnonzero(speakers == s) for s in np.unique(speakers)]
        p = np.array([len(i) for i in self.by_speaker], dtype=np.float64)
        self.speaker_p = p / p.sum()           # 녹음이 많은 사람일수록 자주 고른다(녹음 하나하나는 고르게 쓰임)

    def compose(self, clip_ids, gaps):
        """녹음 번호와 쉼(초)으로 소리 하나를 만든다. gaps는 맨 앞 쉼을 포함해 len(clip_ids)개."""
        wave = np.zeros(self.length, dtype=np.int16)
        pos = 0
        for i, g in zip(clip_ids, gaps):
            pos += int(g * SAMPLE_RATE)
            seg = self.clips[i][: max(0, self.length - pos)]
            wave[pos:pos + len(seg)] = seg
            pos += len(seg)
        digits = [int(self.labels[i]) for i in clip_ids]
        return wave, " ".join(DIGIT_WORDS[d] for d in digits), digits

    def sample(self, n, rng):
        """소리 n개: (n, 64000) int16 배열, 글 n개('seven one three'), 숫자 목록 n개([7, 1, 3])."""
        waves = np.zeros((n, self.length), dtype=np.int16)
        texts, digits = [], []
        for b in range(n):
            pool = self.by_speaker[rng.choice(len(self.by_speaker), p=self.speaker_p)]
            k = int(rng.integers(self.min_digits, self.max_digits + 1))
            ids = list(rng.choice(pool, size=k, replace=len(pool) < k))
            gaps = rng.uniform(*self.gap, size=k)
            gaps[0] = rng.uniform(0, self.gap[1])
            while sum(len(self.clips[i]) for i in ids) / SAMPLE_RATE + gaps.sum() > self.length / SAMPLE_RATE:
                if gaps.max() > self.gap[0]:
                    gaps = np.minimum(gaps, self.gap[0])
                elif len(ids) > 1:
                    ids, gaps = ids[:-1], gaps[:-1]
                else:
                    break
            waves[b], text, d = self.compose(ids, gaps)
            texts.append(text)
            digits.append(d)
        return waves, texts, digits


class CTCTransformer(nn.Module):
    """받아쓰기 트랜스포머: 로그 멜 (B, 프레임 수, n_in) → 토큰마다 글자 점수 (B, 토큰 수, len(VOCAB)).

    이웃한 프레임 stack개(기본 4개, 40ms)를 이어 붙여 선형 층으로 토큰을 만들고, 사인·코사인 위치 인코딩(1.10)을
    더해 인코더 블록(Pre-LN) × n_layers를 지난 뒤, 토큰마다 글자 28가지(빈칸, 띄어쓰기, 알파벳) 점수를 낸다.
    입력의 평균과 표준편차(mean, std)를 버퍼로 들고 있어, 로그 멜을 그대로 넣으면 된다.
    """

    def __init__(self, n_in=40, stack=4, vocab_size=len(VOCAB), d_model=96, n_heads=4, n_layers=4, d_ff=192,
                 dropout=0.1, max_tokens=1000):
        super().__init__()
        self.stack = stack
        self.inp = nn.Linear(n_in * stack, d_model)
        self.register_buffer("pe", sinusoidal_encoding(max_tokens, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))

    def tokens(self, x):
        """(B, T, n_in) → (B, T // stack, n_in × stack): 이웃한 프레임 stack개를 한 줄로 잇는다(남는 프레임은 버림)."""
        B, T, Fq = x.shape
        n = T // self.stack
        return x[:, :n * self.stack].reshape(B, n, self.stack * Fq)

    def forward(self, x):
        z = self.inp(self.tokens((x - self.mean) / self.std))
        z = self.drop(z + self.pe[:z.size(1)])
        for block in self.blocks:
            z = block(z, None)
        return self.head(self.norm(z))


def set_normalization(model, data, n=512, seed=12345):
    """학습 데이터에서 소리 n개를 만들어 로그 멜의 멜 채널별 평균과 표준편차를 모델에 적어 둔다."""
    x = log_mel_spectrogram(data.sample(n, np.random.default_rng(seed))[0])
    model.mean.copy_(x.mean((0, 1)))
    model.std.copy_(x.std((0, 1)))


def train_ctc(model, data, steps, batch_size=64, lr=2e-3, weight_decay=0.01, augment=None, seed=0, log_every=0):
    """CTC로 받아쓰기 학습. 걸음마다 data.sample로 새 소리 batch_size개를 만들어 쓴다(같은 조합이 거의 되풀이되지 않음).

    반환: [(걸음, 그동안의 평균 손실), ...]
    """
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    history, running = [], []
    for step in range(1, steps + 1):
        model.train()
        waves, texts, _ = data.sample(batch_size, rng)
        x = log_mel_spectrogram(waves)
        if augment is not None:
            x = augment(x, generator=gen)
        log_probs = model(x).log_softmax(-1)                            # (B, T, V)
        targets = [torch.tensor(encode(t)) for t in texts]
        loss = F.ctc_loss(log_probs.transpose(0, 1), torch.cat(targets),
                          input_lengths=torch.full((len(targets),), log_probs.size(1)),
                          target_lengths=torch.tensor([len(t) for t in targets]),
                          blank=BLANK, zero_infinity=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history


@torch.no_grad()
def ctc_log_probs(model, waves, batch_size=200):
    """소리 (N, L) → 토큰마다 글자의 로그 확률 (N, 토큰 수, len(VOCAB))."""
    model.eval()
    return torch.cat([model(log_mel_spectrogram(waves[i:i + batch_size])).log_softmax(-1)
                      for i in range(0, len(waves), batch_size)])


def transcribe(model, waves, batch_size=200):
    """소리 (N, L) → 받아쓴 글 N개(그리디 디코딩)."""
    return greedy_decode(ctc_log_probs(model, waves, batch_size))
