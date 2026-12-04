"""1.11 미니 BERT와 미니 GPT.

1.11 노트북(01_build_mini_bert.ipynb)에서 만든 코드를 정리한 모듈입니다.
몸통은 1.10의 인코더 블록(llmstudy.transformer.EncoderBlock)을 그대로 쌓습니다.

  MiniBERT(vocab_size, ...)              양쪽 문맥을 모두 보는 몸통(BERT식)
  MiniBERT(vocab_size, ..., causal=True)  앞쪽 문맥만 보는 몸통(GPT식, 인과 마스크)
  model(X) → h                            토큰마다 문맥이 담긴 벡터 (B, S, d_model)
  model.lm_logits(h)                      벡터를 어휘 수만큼의 점수로 바꾸는 언어 모델 헤드
  mask_tokens(...)                        BERT의 마스킹 규칙(15%, 80/10/10)
  SentenceClassifier(body, n_classes)     [CLS] 자리의 벡터 위에 분류기 하나를 얹은 모델

    from llmstudy.bert import MiniBERT
    body = MiniBERT(vocab_size)
"""
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.attention import causal_mask
from llmstudy.transformer import EncoderBlock, PositionalEncoding

__all__ = ["MiniBERT", "SentenceClassifier", "mask_tokens", "length_batches", "linear_warmup_decay",
           "classify_accuracy"]

PAD = 0
IGNORE = -100            # F.cross_entropy가 손실 계산에서 건너뛰는 정답 값


class MiniBERT(nn.Module):
    """1.10의 인코더 블록을 쌓은 몸통. BERT처럼 위치 임베딩을 학습하고, 블록은 Pre-LN입니다.

    causal=False: 모든 토큰이 양쪽을 다 봅니다(BERT식, 마스크 언어 모델링에 씀).
    causal=True : 모든 토큰이 자기와 앞쪽만 봅니다(GPT식, 다음 토큰 예측에 씀).
    언어 모델 헤드의 출력층은 토큰 임베딩과 가중치를 공유합니다(1.10 5절).
    """

    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=4, d_ff=512, dropout=0.1, max_len=64,
                 causal=False):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                           dropout=dropout, max_len=max_len, causal=causal)
        self.causal = causal
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos = PositionalEncoding(d_model, max_len, "learned")
        self.emb_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        # 언어 모델 헤드: 선형 층 → GELU → 층 정규화 → 임베딩 행렬과 내적(가중치 공유)
        self.lm_dense = nn.Linear(d_model, d_model)
        self.lm_norm = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def attention_mask(self, X):
        mask = (X != PAD)[:, None, None, :]                       # (B, 1, 1, S): [PAD]는 보지 않음
        if self.causal:
            mask = mask & causal_mask(X.size(1), device=X.device)[None, None]   # (B, 1, S, S): 앞쪽만
        return mask

    def forward(self, X, return_all=False):
        mask = self.attention_mask(X)
        x = self.drop(self.emb_norm(self.pos(self.embed(X))))
        hidden = []
        for block in self.blocks:
            x = block(x, mask)
            hidden.append(x)
        h = self.norm(x)
        return (h, hidden) if return_all else h

    def lm_logits(self, h):
        return self.lm_norm(F.gelu(self.lm_dense(h))) @ self.embed.weight.T + self.lm_bias


class SentenceClassifier(nn.Module):
    """사전학습한 몸통 위에 분류기 하나를 얹습니다: softmax(W h_[CLS] + b)."""

    def __init__(self, body, n_classes=2, dropout=0.1):
        super().__init__()
        self.body = body
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(body.config["d_model"], n_classes)

    def forward(self, X):
        return self.head(self.drop(self.body(X)[:, 0]))        # 맨 앞 [CLS] 자리의 벡터만 씁니다


def mask_tokens(X, mask_id, n_special, vocab_size, generator=None, rate=0.15, skip_ids=()):
    """BERT의 마스킹 규칙. 맞힐 토큰을 rate만큼 고르고, 그중 80%는 [MASK], 10%는 무작위 토큰, 10%는 그대로 둡니다.

    n_special: 무작위 토큰을 고를 때 건너뛸 앞쪽 특수 토큰 수([PAD], [UNK], [BOS], [EOS])
    skip_ids : 고르지 않을 토큰 번호([CLS] 등). [PAD]는 언제나 건너뜁니다.
    돌려주는 값: (가린 입력, 정답). 정답은 고른 자리만 원래 토큰이고 나머지는 IGNORE(-100)입니다.
    """
    can = X != PAD
    for i in skip_ids:
        can &= X != i
    chosen = (torch.rand(X.shape, generator=generator) < rate) & can
    labels = torch.where(chosen, X, torch.full_like(X, IGNORE))
    r = torch.rand(X.shape, generator=generator)
    X_masked = X.clone()
    X_masked[chosen & (r < 0.8)] = mask_id
    to_random = chosen & (r >= 0.8) & (r < 0.9)
    X_masked[to_random] = torch.randint(n_special, vocab_size, (int(to_random.sum()),), generator=generator)
    return X_masked, labels


def length_batches(items, batch_size, rng=None, bucket=100):
    """길이가 비슷한 문장끼리 묶어 [PAD]를 줄인 배치를 만듭니다. (X, 원래 순번 목록)을 내놓습니다.

    rng를 주면 섞습니다: 배치 bucket개 분량씩 길이로 정렬해 배치를 만든 뒤, 배치의 순서를 섞습니다.
    """
    order = list(range(len(items)))
    if rng is not None:
        rng.shuffle(order)
    else:
        order.sort(key=lambda i: len(items[i]))
    chunks = []
    for s in range(0, len(order), batch_size * bucket):
        part = sorted(order[s:s + batch_size * bucket], key=lambda i: len(items[i]))
        chunks += [part[j:j + batch_size] for j in range(0, len(part), batch_size)]
    if rng is not None:
        rng.shuffle(chunks)
    for idx in chunks:
        X = torch.zeros(len(idx), max(len(items[i]) for i in idx), dtype=torch.long)
        for r, i in enumerate(idx):
            X[r, :len(items[i])] = torch.tensor(items[i])
        yield X, idx


def linear_warmup_decay(warmup, total):
    """학습률을 warmup 걸음 동안 0에서 직선으로 올리고, 그 뒤 total 걸음까지 직선으로 0까지 내립니다(BERT의 방식)."""
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(1, total - warmup))
    return f


@torch.no_grad()
def classify_accuracy(model, items, labels, batch_size=256):
    """문장 분류 정확도. items는 토큰 번호 목록들, labels는 정답 번호 목록."""
    model.eval()
    labels = torch.as_tensor(labels)
    correct = 0
    for X, idx in length_batches(items, batch_size):
        correct += (model(X).argmax(-1) == labels[idx]).sum().item()
    return correct / len(items)

