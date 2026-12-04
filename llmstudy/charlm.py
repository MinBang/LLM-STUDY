"""글자 단위 언어 모델 도우미 (1.5).

1.5의 실습 01에서 한 단계씩 만든 코드를 그대로 모아 둔 모듈입니다.
영화 리뷰(NSMC)를 글자 단위로 읽는 언어 모델들을 같은 데이터, 같은 잣대(글자당 퍼플렉서티)로
비교할 수 있게 해 줍니다. 비교 기준인 글자 n-gram(ngram_*)도 들어 있습니다.
1.6의 LSTM·GRU와 2.8의 미니 GPT가 이 모듈을 다시 씁니다. LSTM의 게이트 값을 한 걸음씩 꺼내 보는
lstm_states는 1.6의 실습 01에서 만든 LSTM 셀과 같은 계산입니다.

    from llmstudy.data import nsmc_splits
    from llmstudy.charlm import char_stream, build_char_vocab, encode, CharLM, perplexity

    train_rows, valid_rows, test_rows = nsmc_splits()
    train_text = char_stream(train_rows)
    vocab = build_char_vocab(train_text)          # 5번 이상 나온 글자 + <unk>
    train_ids = encode(train_text, vocab)
"""
import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["UNK", "char_stream", "build_char_vocab", "encode", "batchify", "CharLM",
           "detach_state", "train_epoch", "next_char_logprobs", "perplexity", "generate",
           "ngram_normalize", "ngram_counts", "ngram_order_probs", "fit_interpolation", "lstm_states"]

UNK = "<unk>"


def char_stream(rows):
    """(리뷰, 레이블) 목록을 리뷰마다 줄바꿈('\\n')을 붙여 이은 긴 글 하나로 만듭니다.

    줄바꿈은 '리뷰가 끝났다'는 표시이자, 모델이 맞혀야 할 글자이기도 합니다.
    """
    return "".join(text.strip() + "\n" for text, _ in rows)


def build_char_vocab(text, min_count=5):
    """min_count번 이상 나온 글자로 어휘집을 만듭니다. 0번 자리는 모르는 글자 <unk>입니다."""
    counts = Counter(text)
    return [UNK] + sorted(c for c, n in counts.items() if n >= min_count)


def encode(text, vocab):
    """글을 글자 번호의 1차원 텐서로 바꿉니다. 어휘집에 없는 글자는 0(<unk>)이 됩니다."""
    stoi = {c: i for i, c in enumerate(vocab)}
    return torch.tensor([stoi.get(c, 0) for c in text], dtype=torch.long)


def batchify(ids, batch_size):
    """긴 번호 열을 batch_size개의 줄로 나란히 자릅니다.

    입력 x와 정답 y는 한 글자씩 어긋나 있습니다(y는 x의 다음 글자). 모양은 둘 다 (batch_size, 줄 길이)입니다.
    각 줄은 원래 글의 이어진 한 토막이므로, 줄마다 은닉 상태를 다음 조각으로 넘겨줄 수 있습니다.
    """
    n = (len(ids) - 1) // batch_size
    x = ids[: n * batch_size].view(batch_size, n)
    y = ids[1 : n * batch_size + 1].view(batch_size, n)
    return x, y


class CharLM(nn.Module):
    """글자 임베딩 → 순환 층(RNN, LSTM, GRU 가운데 하나) → 다음 글자 점수(로짓)."""

    def __init__(self, vocab_size, emb_dim=64, hidden_size=256, cell="rnn"):
        super().__init__()
        self.cell = cell
        self.emb = nn.Embedding(vocab_size, emb_dim)
        rnn_class = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_class(emb_dim, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, h=None):
        y, h = self.rnn(self.emb(x), h)        # y: (B, T, H) 모든 시점의 은닉 상태
        return self.out(y), h                  # (B, T, V) 다음 글자 점수, 마지막 은닉 상태


def detach_state(h):
    """은닉 상태를 계산 그래프에서 떼어 냅니다(잘린 BPTT). LSTM의 (h, c) 묶음도 처리합니다."""
    if h is None:
        return None
    if isinstance(h, tuple):
        return tuple(t.detach() for t in h)
    return h.detach()


def train_epoch(model, x, y, optimizer, seq_len, clip=1.0, scheduler=None, device="cpu"):
    """batchify로 만든 (x, y)를 seq_len 글자씩 잘라 한 바퀴 학습하고, 조각마다의 손실 목록을 돌려줍니다."""
    model.train()
    h, losses = None, []
    for i in range(0, x.size(1), seq_len):
        xb, yb = x[:, i:i + seq_len].to(device), y[:, i:i + seq_len].to(device)
        h = detach_state(h)                    # 앞 조각의 상태는 이어 받되, 기울기는 여기서 끊습니다
        logits, h = model(xb, h)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def next_char_logprobs(model, ids, batch_size=64, seq_len=200, device="cpu"):
    """ids의 각 글자(첫 글자 제외)에 모델이 준 log 확률을 1차원 텐서로 돌려줍니다.

    batchify로 나란히 계산한 뒤 원래 순서로 펼치므로, 결과의 m번째 값은 ids[1 + m]의 log 확률입니다.
    batch_size로 나눠 떨어지지 않는 끝의 몇 글자는 빠집니다.
    """
    model.eval()
    x, y = batchify(ids, batch_size)
    h, out = None, []
    for i in range(0, x.size(1), seq_len):
        logits, h = model(x[:, i:i + seq_len].to(device), h)
        out.append(-F.cross_entropy(logits.transpose(1, 2), y[:, i:i + seq_len].to(device), reduction="none").cpu())
    return torch.cat(out, dim=1).reshape(-1)


def perplexity(model, ids, batch_size=64, seq_len=200, device="cpu"):
    """글자당 퍼플렉서티: 정답 글자에 준 확률의 -log를 평균해 exp를 씌운 값입니다."""
    return math.exp(-next_char_logprobs(model, ids, batch_size, seq_len, device).mean().item())


@torch.no_grad()
def generate(model, vocab, prompt, n_chars=100, temperature=1.0, generator=None, stop=None, device="cpu"):
    """prompt를 읽힌 뒤, 온도 temperature로 다음 글자를 하나씩 뽑아 이어 씁니다.

    stop 글자(예: 리뷰의 끝을 뜻하는 '\\n')가 뽑히면 거기서 멈춥니다.
    """
    model.eval()
    stoi = {c: i for i, c in enumerate(vocab)}
    ids = torch.tensor([[stoi.get(c, 0) for c in prompt]], device=device)
    logits, h = model(ids)
    out = []
    for _ in range(n_chars):
        probs = torch.softmax(logits[0, -1] / temperature, dim=-1)
        nxt = torch.multinomial(probs.cpu(), 1, generator=generator).item()
        if stop is not None and vocab[nxt] == stop:
            break
        out.append(vocab[nxt])
        logits, h = model(torch.tensor([[nxt]], device=device), h)
    return prompt + "".join(out)


# ---------------------------------------------------------------------------
# 비교 기준: 글자 n-gram (1.1의 방법을 글자에 적용)
# ---------------------------------------------------------------------------
UNK_CHAR = "\x00"


def ngram_normalize(text, vocab):
    """어휘집에 없는 글자를 모두 한 글자(UNK_CHAR)로 바꿉니다. 신경망 모델의 <unk>와 같은 처리입니다."""
    known = set(vocab[1:])
    return "".join(c if c in known else UNK_CHAR for c in text)


def ngram_counts(text, order=5):
    """1글자부터 order글자까지 모든 조각의 횟수를 셉니다. counts[k-1]이 k글자 조각의 횟수입니다."""
    return [Counter(text[i:i + k] for i in range(len(text) - k + 1)) for k in range(1, order + 1)]


def ngram_order_probs(text, counts):
    """text의 각 위치 t에서 차수 k = 1..order의 n-gram이 정답 글자 text[t]에 준 확률을 표로 돌려줍니다.

    반환: P (len(text), order) 배열과 seen (len(text),) 배열.
    seen[t]는 '앞 k-1글자 문맥을 학습 데이터에서 본 적 있는' 가장 큰 차수 k입니다.
    """
    import numpy as np

    order, total = len(counts), sum(counts[0].values())
    rows, seen = [], []
    for t, c in enumerate(text):
        row, s = [counts[0][c] / total] + [0.0] * (order - 1), 1
        for k in range(2, order + 1):
            if t - k + 1 < 0:
                break
            ctx = text[t - k + 1:t]
            d = counts[k - 2][ctx]
            if d == 0:                      # 이 문맥을 본 적이 없으면 더 긴 문맥도 본 적이 없습니다
                break
            row[k - 1], s = counts[k - 1][ctx + c] / d, k
        rows.append(row)
        seen.append(s)
    return np.array(rows), np.array(seen)


def fit_interpolation(P, iters=50):
    """차수별 확률 표 P를 섞을 가중치 λ를 EM으로 찾습니다(검증 데이터의 P를 넣으세요)."""
    import numpy as np

    lam = np.full(P.shape[1], 1 / P.shape[1])
    for _ in range(iters):
        r = P * lam
        r /= r.sum(1, keepdims=True)
        lam = r.mean(0)
    return lam


@torch.no_grad()
def lstm_states(lstm, x, state=None):
    """한 층짜리 nn.LSTM(batch_first=True)과 같은 계산을 한 걸음씩 하며, 모든 시점의 값을 돌려줍니다.

    nn.LSTM은 마지막 셀 상태만 돌려주므로, 시점마다의 셀 상태와 게이트 값을 보려면 직접 계산해야 합니다.
    x: (B, T, 입력 크기), state: nn.LSTM과 같은 (h0, c0) 묶음 또는 None.
    돌려주는 값: 'h', 'c', 'f'(망각), 'i'(입력), 'g'(후보), 'o'(출력)를 키로 하는 사전. 각 값은 (B, T, H).
    """
    H = lstm.hidden_size
    B, T, _ = x.shape
    if state is None:
        h, c = x.new_zeros(B, H), x.new_zeros(B, H)
    else:
        h, c = state[0][0], state[1][0]
    pre = x @ lstm.weight_ih_l0.T + lstm.bias_ih_l0 + lstm.bias_hh_l0       # (B, T, 4H) 입력 쪽은 한 번에
    out = {k: [] for k in "hcfigo"}
    for t in range(T):
        z = pre[:, t] + h @ lstm.weight_hh_l0.T
        i, f, g, o = z.chunk(4, dim=1)                                       # PyTorch의 순서: 입력, 망각, 후보, 출력
        i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        for k, v in zip("hcfigo", (h, c, f, i, g, o)):
            out[k].append(v)
    return {k: torch.stack(v, dim=1) for k, v in out.items()}
