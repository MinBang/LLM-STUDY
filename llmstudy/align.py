"""2.10 사람의 뜻에 맞추기: 채팅 템플릿, 손실 마스킹 SFT, 보상 모델(브래들리-테리), DPO, 감정 판정기.

2.10 노트북(01_build_sft_and_dpo.ipynb)에서 만든 코드를 정리한 모듈입니다. 글자 단위 미니 GPT(2.9의 ModernGPT)에
특수 토큰 3개를 더해 대화 형식을 가르칩니다.

    from llmstudy.align import ChatFormat, train_sft, RewardModel, train_reward, train_dpo, chat
    fmt = ChatFormat(vocab)                                   # 글자 어휘집 + <|user|>, <|assistant|>, <|end|>
    ids, mask = fmt.batch([("긍정 리뷰를 써 줘", "정말 재밌어요")])   # mask: 답변 자리만 1
    train_sft(model, fmt, examples, steps=1000)
    train_dpo(policy, reference, fmt, pairs, steps=300, beta=0.1)
"""
import copy
import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llmstudy.gpt import filter_logits

__all__ = ["SPECIAL", "ChatFormat", "masked_logprobs", "sequence_logprob", "train_sft", "RewardModel", "train_reward", "reward_scores",
           "dpo_loss", "train_dpo", "chat", "is_polite", "Judge", "train_judge", "distinct_n"]

SPECIAL = ["<|user|>", "<|assistant|>", "<|end|>"]


class ChatFormat:
    """채팅 템플릿: <|user|> 질문 <|assistant|> 답변 <|end|>. 글자 하나가 토큰 하나이고, 특수 토큰 셋은 어휘집 끝에 붙인다."""

    def __init__(self, vocab, max_len=128):
        self.vocab = list(vocab) + SPECIAL
        self.stoi = {c: i for i, c in enumerate(self.vocab)}
        self.user, self.assistant, self.end = (self.stoi[s] for s in SPECIAL)
        self.unk = self.stoi.get("<unk>", 0)
        self.max_len = max_len

    def encode_text(self, text):
        return [self.stoi.get(c, self.unk) for c in text]

    def prompt(self, user):
        """답변을 쓰게 할 때 넣는 앞부분: <|user|> 질문 <|assistant|>"""
        return [self.user] + self.encode_text(user) + [self.assistant]

    def example(self, user, answer):
        """(토큰 번호, 손실 마스크). 마스크는 '다음 토큰'이 답변이나 <|end|>인 자리에서 1이다."""
        p = self.prompt(user)
        a = self.encode_text(answer) + [self.end]
        ids = (p + a)[: self.max_len + 1]
        target_is_answer = [0] * (len(p) - 1) + [1] * len(a)
        return ids, target_is_answer[: len(ids) - 1]

    def batch(self, pairs, mask_prompt=True):
        """[(질문, 답변)] → 입력 (B, T), 정답 (B, T), 손실 마스크 (B, T). 짧은 것은 <|end|>로 채우고 마스크 0."""
        items = [self.example(u, a) for u, a in pairs]
        T = max(len(ids) for ids, _ in items) - 1
        x = torch.full((len(items), T), self.end, dtype=torch.long)
        y = torch.full((len(items), T), self.end, dtype=torch.long)
        m = torch.zeros(len(items), T)
        for i, (ids, tm) in enumerate(items):
            n = len(ids) - 1
            x[i, :n] = torch.tensor(ids[:-1])
            y[i, :n] = torch.tensor(ids[1:])
            m[i, :n] = torch.tensor(tm, dtype=torch.float) if mask_prompt else 1.0
        return x, y, m

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids if i < len(self.vocab) - len(SPECIAL))


def masked_logprobs(model, x, y, m):
    """자리마다 정답 토큰의 log 확률에 마스크를 곱한 것 (B, T)."""
    lp = torch.log_softmax(model(x), dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
    return lp * m


def sequence_logprob(model, x, y, m):
    """답변 토큰들의 log 확률의 합 (B,). DPO와 비교에 쓴다."""
    return masked_logprobs(model, x, y, m).sum(-1)


def train_sft(model, fmt, examples, steps, batch_size=32, lr=1e-3, seed=0, mask_prompt=True, log_every=100):
    """지도 미세조정: 답변 토큰(마스크 1)만 맞히도록 교차 엔트로피를 낮춘다. 반환: [(걸음, 평균 손실)]."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    history, running = [], []
    model.train()
    for step in range(1, steps + 1):
        idx = rng.choice(len(examples), batch_size, replace=False)
        x, y, m = fmt.batch([examples[i] for i in idx], mask_prompt=mask_prompt)
        loss = -masked_logprobs(model, x, y, m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    model.eval()
    return history


class RewardModel(nn.Module):
    """보상 모델: 언어 모델의 몸통을 그대로 쓰고, 마지막 토큰(<|end|>) 자리의 벡터를 점수 하나로 바꾼다."""

    def __init__(self, lm):
        super().__init__()
        self.lm = copy.deepcopy(lm)
        d = self.lm.tok.weight.shape[1]
        self.score = nn.Linear(d, 1)

    def hidden(self, x):
        z = self.lm.tok(x)
        cos = sin = None
        if self.lm.pos is not None:
            z = z + self.lm.pos[:, : x.size(1)]
        else:
            from llmstudy.modern import rope_angles
            cos, sin = rope_angles(x.size(1), self.lm.d_head, self.lm.rope_base)
        for block in self.lm.blocks:
            z = block(z, cos, sin)
        return self.lm.norm(z)

    def forward(self, x, last):
        """x: (B, T), last: (B,) 마지막 토큰(<|end|>)의 자리 → (B,) 점수."""
        h = self.hidden(x)
        return self.score(h[torch.arange(len(x)), last]).squeeze(-1)


def _full_ids(fmt, user, answer):
    ids, _ = fmt.example(user, answer)
    return ids


def _pad(seqs, pad):
    T = max(len(s) for s in seqs)
    x = torch.full((len(seqs), T), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(s)
    return x, torch.tensor([len(s) - 1 for s in seqs])


def train_reward(rm, fmt, pairs, steps, batch_size=32, lr=5e-4, seed=0, log_every=50):
    """브래들리-테리 손실 -log σ(r(고른 답) − r(버린 답))로 보상 모델을 학습한다.
    pairs: [(질문, 고른 답, 버린 답)]. 반환: [(걸음, 평균 손실, 평균 정확도)]."""
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(rm.parameters(), lr=lr, weight_decay=0.0)
    history, run_l, run_a = [], [], []
    rm.train()
    for step in range(1, steps + 1):
        idx = rng.choice(len(pairs), batch_size, replace=False)
        xw, lw = _pad([_full_ids(fmt, pairs[i][0], pairs[i][1]) for i in idx], fmt.end)
        xl, ll = _pad([_full_ids(fmt, pairs[i][0], pairs[i][2]) for i in idx], fmt.end)
        margin = rm(xw, lw) - rm(xl, ll)
        loss = -F.logsigmoid(margin).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rm.parameters(), 1.0)
        opt.step()
        run_l.append(loss.item())
        run_a.append((margin > 0).float().mean().item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(run_l)), float(np.mean(run_a))))
            run_l, run_a = [], []
    rm.eval()
    return history


@torch.no_grad()
def reward_scores(rm, fmt, user, answers, batch_size=64):
    out = []
    for i in range(0, len(answers), batch_size):
        x, last = _pad([_full_ids(fmt, user, a) for a in answers[i:i + batch_size]], fmt.end)
        out.append(rm(x, last))
    return torch.cat(out)


def dpo_loss(pi_w, pi_l, ref_w, ref_l, beta):
    """DPO 손실 −log σ(β[(log π(y_w) − log π_ref(y_w)) − (log π(y_l) − log π_ref(y_l))]) 와 암묵적 보상 차이."""
    margin = beta * ((pi_w - ref_w) - (pi_l - ref_l))
    return -F.logsigmoid(margin).mean(), margin


def train_dpo(policy, reference, fmt, pairs, steps, beta=0.1, batch_size=32, lr=5e-4, seed=0, log_every=50):
    """DPO: 기준 모델(reference, 고정)에 견줘 고른 답의 확률은 올리고 버린 답의 확률은 내린다.
    pairs: [(질문, 고른 답, 버린 답)]. 반환: [(걸음, 평균 손실, 고른 답 쪽으로 기운 비율, 평균 보상 차이)]."""
    rng = np.random.default_rng(seed)
    reference.eval()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    history, run = [], []
    policy.train()
    for step in range(1, steps + 1):
        idx = rng.choice(len(pairs), batch_size, replace=False)
        xw, yw, mw = fmt.batch([(pairs[i][0], pairs[i][1]) for i in idx])
        xl, yl, ml = fmt.batch([(pairs[i][0], pairs[i][2]) for i in idx])
        with torch.no_grad():
            ref_w, ref_l = sequence_logprob(reference, xw, yw, mw), sequence_logprob(reference, xl, yl, ml)
        loss, margin = dpo_loss(sequence_logprob(policy, xw, yw, mw), sequence_logprob(policy, xl, yl, ml),
                                ref_w, ref_l, beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        run.append((loss.item(), (margin > 0).float().mean().item(), margin.mean().item()))
        if log_every and step % log_every == 0:
            a = np.array(run)
            history.append((step, *a.mean(0).tolist()))
            run = []
    policy.eval()
    return history


@torch.no_grad()
def chat(model, fmt, user, n=1, max_new=100, greedy=False, temperature=1.0, top_k=None, top_p=None, generator=None):
    """질문에 답하게 한다. <|end|>가 나오면 멈춘다. KV 캐시를 쓴다(2.9). 반환: 답변 글 n개."""
    model.eval()
    outs = []
    for _ in range(n):
        ids = fmt.prompt(user)
        caches = [dict() for _ in model.blocks]
        logits = model(torch.tensor([ids]), caches, start=0)[0, -1]
        answer = []
        for _ in range(max_new):
            if greedy:
                nxt = int(logits.argmax())
            else:
                probs = filter_logits(logits, temperature, top_k, top_p).softmax(-1)
                nxt = int(torch.multinomial(probs, 1, generator=generator))
            if nxt == fmt.end or len(ids) >= model.block_size:
                break
            ids.append(nxt)
            answer.append(nxt)
            logits = model(torch.tensor([[nxt]]), caches, start=len(ids) - 1)[0, -1]
        outs.append(fmt.decode(answer))
    return outs


_TAIL = re.compile(r"[^가-힣]+$")


def is_polite(text):
    """존댓말로 끝나는가: 끝의 문장부호·이모티콘·자모를 떼고 '요' 또는 '니다'로 끝나면 True."""
    core = _TAIL.sub("", text.strip())
    return core.endswith("요") or core.endswith("니다")


def distinct_n(texts, n=3):
    grams = [t[i:i + n] for t in texts for i in range(len(t) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


class Judge(nn.Module):
    """감정 판정기(fastText 방식): 글자 1~3-gram을 해시해 임베딩을 평균 내고 선형층으로 긍정 확률을 낸다."""

    def __init__(self, n_buckets=200_003, dim=32):
        super().__init__()
        self.n_buckets = n_buckets
        self.emb = nn.EmbeddingBag(n_buckets, dim, mode="mean")
        self.out = nn.Linear(dim, 1)

    def features(self, text):
        t = f"<{text}>"
        grams = [t[i:i + n] for n in (1, 2, 3) for i in range(len(t) - n + 1)]
        return [hash_gram(g) % self.n_buckets for g in grams]

    def forward(self, texts):
        feats = [self.features(t) for t in texts]
        offsets = torch.tensor([0] + [len(f) for f in feats[:-1]]).cumsum(0)
        flat = torch.tensor([i for f in feats for i in f])
        return self.out(self.emb(flat, offsets)).squeeze(-1)

    @torch.no_grad()
    def positive_prob(self, texts):
        self.eval()
        return torch.sigmoid(self(texts))


def hash_gram(g):
    """파이썬의 hash()는 실행마다 달라지므로, 늘 같은 값을 내는 간단한 해시(FNV-1a)를 쓴다."""
    h = 2166136261
    for b in g.encode("utf-8"):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def train_judge(rows, epochs=2, batch_size=256, lr=0.05, seed=0):
    """NSMC 리뷰 [(글, 정답)]로 감정 판정기를 학습한다."""
    torch.manual_seed(seed)
    judge = Judge()
    opt = torch.optim.Adam(judge.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(len(rows))
        for i in range(0, len(order), batch_size):
            batch = [rows[j] for j in order[i:i + batch_size]]
            logits = judge([t for t, _ in batch])
            loss = F.binary_cross_entropy_with_logits(logits, torch.tensor([float(y) for _, y in batch]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    judge.eval()
    return judge
