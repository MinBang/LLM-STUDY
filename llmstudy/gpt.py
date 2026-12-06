"""2.8 다음 토큰을 맞혀라: 미니 GPT, 다음 토큰 맞히기 학습, 글자당 퍼플렉서티, 디코딩 전략.

2.8 노트북(01_build_mini_gpt.ipynb, 02_lab_scaling_law.ipynb)에서 만든 코드를 정리한 모듈입니다.

    from llmstudy.gpt import MiniGPT, train_lm, perplexity, generate
    model = MiniGPT(vocab_size=len(vocab))          # 글자 임베딩 + 위치 임베딩 + 인코더 블록 × 4 (인과 마스크)
    train_lm(model, train_ids, steps=4000)
    perplexity(model, test_ids)                     # 앞 64~128글자를 보고 다음 글자를 맞힌 글자당 퍼플렉서티
    generate(model, prompt_ids, 100, top_p=0.9)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmstudy.attention import causal_mask
from llmstudy.transformer import EncoderBlock

__all__ = ["MiniGPT", "random_windows", "train_lm", "window_logprobs", "perplexity", "filter_logits", "generate"]


class MiniGPT(nn.Module):
    """디코더 전용 트랜스포머(GPT-2 모양): 토큰 임베딩 + 위치 임베딩 → 인코더 블록(Pre-LN) × n_layers, 인과 마스크
    → 층 정규화 → 다음 토큰 점수. 1.10의 디코더 블록에서 크로스 어텐션을 뺀 것은 인과 마스크를 씌운 인코더 블록과 같다.
    출력 층은 토큰 임베딩과 가중치를 함께 쓴다(가중치 묶기)."""

    def __init__(self, vocab_size, block_size=128, d_model=128, n_heads=4, n_layers=4, d_ff=None, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, block_size, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff or 4 * d_model, dropout, pre_ln=True)
                                     for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight                       # 가중치 묶기
        nn.init.normal_(self.tok.weight, std=0.02)
        self.register_buffer("mask", causal_mask(block_size))

    def forward(self, x):
        """x: (B, T) 토큰 번호, T ≤ block_size → (B, T, vocab_size): 자리마다 다음 토큰의 점수."""
        T = x.size(1)
        z = self.drop(self.tok(x) + self.pos[:, :T])
        for block in self.blocks:
            z = block(z, self.mask[:T, :T])
        return self.head(self.norm(z))

    def n_params(self, embedding=True):
        n = sum(p.numel() for p in self.parameters())
        return n if embedding else n - self.tok.weight.numel() - self.pos.numel()


def random_windows(ids, n, length, generator=None):
    """긴 번호 열 ids에서 길이 length + 1짜리 토막 n개를 무작위로 뽑아 (입력, 한 칸 밀린 정답)으로 돌려준다."""
    starts = torch.randint(len(ids) - length - 1, (n,), generator=generator)
    x = torch.stack([ids[s:s + length] for s in starts])
    y = torch.stack([ids[s + 1:s + length + 1] for s in starts])
    return x, y


def train_lm(model, ids, steps, batch_size=64, lr=3e-3, weight_decay=0.01, warmup=0.05, seed=0, log_every=0,
             eval_fn=None, eval_every=0, aux_weight=0.01):
    """다음 토큰 맞히기 학습. 걸음마다 무작위 토막 batch_size개(길이 block_size)를 뽑는다.

    학습률은 처음 warmup 비율 동안 올렸다가 끝까지 내린다(OneCycle). 반환: (손실 기록 [(걸음, 평균 손실)],
    평가 기록 [(걸음, eval_fn(model))]). eval_fn은 eval_every걸음마다 부른다.
    모델에 aux_loss(2.9의 전문가 혼합의 부하 균형 손실)가 있으면 aux_weight를 곱해 더한다. 기록하는 손실은 교차 엔트로피만이다.
    """
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=warmup)
    history, evals, running = [], [], []
    for step in range(1, steps + 1):
        model.train()
        x, y = random_windows(ids, batch_size, model.block_size, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        aux = getattr(model, "aux_loss", 0.0)
        opt.zero_grad()
        (loss + aux_weight * aux if torch.is_tensor(aux) else loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
        if eval_fn is not None and eval_every and (step % eval_every == 0 or step == steps):
            evals.append((step, eval_fn(model)))
    return history, evals


@torch.no_grad()
def window_logprobs(model, ids, context=None, stride=None, batch_size=64):
    """ids의 글자마다(첫 글자 제외) 모델이 준 log 확률. 길이 context인 창을 stride씩 밀며 계산하고,
    첫 창은 전부, 그 뒤 창은 마지막 stride글자만 쓴다. 그래서 (첫 창을 빼면) 글자마다 앞의 context - stride글자
    이상을 보고 맞힌 값이다. 끝에서 창에 들어가지 않는 몇 글자는 빠진다."""
    model.eval()
    context = context or model.block_size
    stride = stride or context // 2
    starts = list(range(0, len(ids) - context, stride))
    out = []
    for i in range(0, len(starts), batch_size):
        s = starts[i:i + batch_size]
        x = torch.stack([ids[a:a + context] for a in s])
        y = torch.stack([ids[a + 1:a + context + 1] for a in s])
        lp = -F.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
        if i == 0:
            out.append(lp[0])
            lp = lp[1:]
        out.append(lp[:, context - stride:].reshape(-1))
    return torch.cat(out)


def perplexity(model, ids, context=None, stride=None, batch_size=64):
    """글자당(토큰당) 퍼플렉서티: exp(정답 토큰의 -log 확률의 평균)."""
    return math.exp(-window_logprobs(model, ids, context, stride, batch_size).mean().item())


def filter_logits(logits, temperature=1.0, top_k=None, top_p=None):
    """다음 토큰 점수 (..., V)에 온도, top-k, top-p를 적용한다. 버린 후보의 점수는 -inf."""
    logits = logits / temperature
    if top_k:
        kth = logits.topk(top_k, -1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = logits.sort(-1, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) >= top_p          # 앞의 누적 합이 이미 p 이상이면 버린다(1등은 늘 남음)
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate(model, prompt_ids, n_tokens, greedy=False, temperature=1.0, top_k=None, top_p=None, stop_id=None,
             generator=None):
    """prompt_ids (1차원) 뒤에 토큰을 n_tokens개까지 하나씩 이어 쓴다. 앞의 block_size개만 보고 다음을 고른다.
    greedy=True면 늘 1등을, 아니면 온도·top-k·top-p를 적용한 분포에서 뽑는다. stop_id가 나오면 멈춘다."""
    model.eval()
    ids = list(prompt_ids)
    for _ in range(n_tokens):
        x = torch.tensor([ids[-model.block_size:]])
        logits = model(x)[0, -1]
        if greedy:
            nxt = int(logits.argmax())
        else:
            probs = filter_logits(logits, temperature, top_k, top_p).softmax(-1)
            nxt = int(torch.multinomial(probs, 1, generator=generator))
        if stop_id is not None and nxt == stop_id:
            break
        ids.append(nxt)
    return ids
