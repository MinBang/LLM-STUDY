"""1.4 단어 임베딩: Skip-gram과 네거티브 샘플링.

1.4 노트북(01_build_word2vec.ipynb)에서 한 단계씩 만든 코드를 정리한 모듈입니다.
뒤 장에서 '단어 벡터로 시작하는 모델'을 만들 때 이 모듈과 학습한 벡터를 불러다 씁니다.

약속
- 어휘집은 빈도순이며, 최소 빈도(min_count)보다 적게 나온 단어는 버립니다.
- 자주 나오는 단어는 keep_probs()의 확률로만 남깁니다(서브샘플링, Mikolov 외 2013).
- 가짜 이웃은 빈도의 3/4제곱에 비례하는 분포(noise_distribution)에서 뽑습니다.
- 학습이 끝난 단어 벡터는 가운데 단어 쪽 임베딩(model.center.weight)을 씁니다.
"""
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["build_vocab", "keep_probs", "noise_distribution", "skipgram_pairs", "SkipGramNS",
           "train_skipgram", "most_similar", "analogy"]


def build_vocab(sentences, min_count=5):
    """빈도순 어휘집(단어 목록), 단어→번호 사전, 빈도 배열을 돌려줍니다."""
    counts = Counter(w for s in sentences for w in s)
    vocab = [w for w, c in counts.most_common() if c >= min_count]
    word2id = {w: i for i, w in enumerate(vocab)}
    freq = np.array([counts[w] for w in vocab], dtype=np.float64)
    return vocab, word2id, freq


def keep_probs(freq, t=1e-4):
    """서브샘플링: 단어마다 '남길 확률'. 자주 나오는 단어일수록 작습니다."""
    f = freq / freq.sum()
    return np.minimum(1.0, np.sqrt(t / f) + t / f)


def noise_distribution(freq, power=0.75):
    """가짜 이웃을 뽑는 분포: 빈도의 3/4제곱에 비례."""
    p = torch.tensor(freq, dtype=torch.float64) ** power
    return (p / p.sum()).float()


def skipgram_pairs(id_sentences, window, keep=None, rng=None):
    """(가운데 단어, 주변 단어) 번호 쌍을 만듭니다. keep을 주면 서브샘플링을 먼저 합니다."""
    rng = rng or np.random.default_rng()
    centers, contexts = [], []
    for s in id_sentences:
        if keep is not None:
            s = s[rng.random(len(s)) < keep[s]]
        n = len(s)
        for off in range(1, window + 1):
            if off >= n:
                break
            centers += [s[:-off], s[off:]]   # 오른쪽 이웃, 왼쪽 이웃
            contexts += [s[off:], s[:-off]]
    return np.concatenate(centers), np.concatenate(contexts)


class SkipGramNS(nn.Module):
    """Skip-gram + 네거티브 샘플링. 단어마다 벡터가 둘: 가운데일 때(center)와 주변일 때(context)."""

    def __init__(self, vocab_size, dim):
        super().__init__()
        self.center = nn.Embedding(vocab_size, dim)
        self.context = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.center.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.context.weight)

    def forward(self, center, context, negatives):
        v = self.center(center)                                   # (B, d)
        pos = (self.context(context) * v).sum(-1)                 # (B,)   진짜 이웃 점수
        neg = torch.bmm(self.context(negatives), v.unsqueeze(-1)).squeeze(-1)  # (B, K) 가짜 이웃 점수
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()


def train_skipgram(id_sentences, freq, dim=100, window=3, negatives=5, epochs=5, batch_size=8192,
                   lr=0.005, t=1e-4, seed=0, log=print):
    """Skip-gram 모델을 학습해 (모델, 에포크별 평균 손실)을 돌려줍니다."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = keep_probs(freq, t)
    noise = noise_distribution(freq)
    model = SkipGramNS(len(freq), dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        c, o = skipgram_pairs(id_sentences, window, keep, rng)
        perm = rng.permutation(len(c))
        c, o = torch.from_numpy(c[perm]), torch.from_numpy(o[perm])
        total, steps = 0.0, 0
        for i in range(0, len(c), batch_size):
            cb, ob = c[i:i + batch_size], o[i:i + batch_size]
            neg = torch.multinomial(noise, len(cb) * negatives, replacement=True).view(len(cb), negatives)
            loss = model(cb, ob, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        history.append(total / steps)
        if log:
            log(f"에포크 {epoch} | 쌍 {len(c):,}개 | 평균 손실 {history[-1]:.4f}")
    return model, history


def _unit(E):
    return E / E.norm(dim=1, keepdim=True).clamp_min(1e-8)


def most_similar(E, vocab, word2id, word, topn=10):
    """코사인 유사도가 가장 높은 단어 topn개를 (단어, 유사도) 목록으로 돌려줍니다."""
    U = _unit(E)
    sims = U @ U[word2id[word]]
    sims[word2id[word]] = -2.0
    idx = sims.topk(topn).indices.tolist()
    return [(vocab[i], round(sims[i].item(), 3)) for i in idx]


def analogy(E, vocab, word2id, a, b, c, topn=5):
    """a : b = c : ?  →  b - a + c 와 가장 가까운 단어(a, b, c는 뺍니다)."""
    U = _unit(E)
    q = U[word2id[b]] - U[word2id[a]] + U[word2id[c]]
    sims = U @ (q / q.norm())
    for w in (a, b, c):
        sims[word2id[w]] = -2.0
    idx = sims.topk(topn).indices.tolist()
    return [(vocab[i], round(sims[i].item(), 3)) for i in idx]
