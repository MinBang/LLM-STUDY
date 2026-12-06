"""2.13 미니 멀티모달 모델: 눈(2.4 미니 CLIP의 ViT)과 귀(2.5 소리 트랜스포머)를 프로젝터로 뇌(2.8 미니 GPT)에 잇기.

2.13 노트북(01_build_mini_vlm.ipynb)에서 만든 코드를 정리한 모듈입니다. LLaVA처럼
그림·소리 인코더의 출력 토큰을 프로젝터(작은 MLP)로 글자 임베딩과 같은 차원으로 바꾼 뒤,
'입력: ' 뒤에 끼워 넣어 미니 GPT가 글과 함께 읽게 합니다.

    from llmstudy.vlm import MiniVLM, text_corpus, CharTokenizer
    vlm = MiniVLM(brain, tokenizer, {"image": eye, "audio": ear})
    train_vlm(vlm, 800, {"image": image_source, "audio": audio_source}, vlm.projectors.parameters())
"""
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from llmstudy.clip import NAMES

__all__ = ["ENGLISH", "QUESTION_TYPES", "qa", "text_example", "text_corpus", "all_texts", "CharTokenizer", "Projector",
           "MiniVLM", "Source", "train_vlm", "evaluate", "text_accuracy", "clone"]

ENGLISH = {d: NAMES[d][3] for d in range(10)}
JOSA = {1: "을", 2: "를", 3: "을", 4: "를", 5: "를", 6: "을", 7: "을", 8: "을", 9: "를"}   # 일을, 이를, 삼을, …
THICK_ANSWER = {0: "가늘게 썼습니다.", 1: "보통 굵기입니다.", 2: "굵게 썼습니다."}
SLANT_ANSWER = {0: "왼쪽으로 기울었습니다.", 1: "거의 똑바릅니다.", 2: "오른쪽으로 기울었습니다."}
QUESTION_TYPES = ["what", "parity", "add", "english", "thick", "slant"]
TEXT_QUESTIONS = ["what", "parity", "add", "english"]           # 글 세상에서 배울 수 있는 질문(굵기·기울기는 그림에만)
PREFIX = "입력: "


def qa(digit, qtype, k=1, thick=None, slant=None):
    """질문 종류 하나에 대한 (질문, 답) 한 쌍. add는 k를 더하고, thick·slant는 그림의 획 정보(0, 1, 2)를 쓴다."""
    if qtype == "what":
        return "무슨 숫자인가요?", f"{digit}입니다."
    if qtype == "parity":
        return "짝수인가요, 홀수인가요?", "짝수입니다." if digit % 2 == 0 else "홀수입니다."
    if qtype == "add":
        return f"이 숫자에 {k}{JOSA[k]} 더하면?", f"{digit + k}입니다."
    if qtype == "english":
        return "영어로 읽으면?", f"{ENGLISH[digit]}입니다."
    if qtype == "thick":
        return "획의 굵기는 어떤가요?", THICK_ANSWER[thick]
    if qtype == "slant":
        return "어느 쪽으로 기울었나요?", SLANT_ANSWER[slant]
    raise ValueError(qtype)


def text_example(digit, form, qtype, k=1):
    """글만으로 된 예: '입력: 일곱\\n질문: 이 숫자에 2를 더하면?\\n답: 9입니다.\\n'. form은 숫자 이름의 꼴(0~3)."""
    q, a = qa(digit, qtype, k)
    return f"{PREFIX}{NAMES[digit][form]}\n질문: {q}\n답: {a}\n"


def text_corpus(n, seed=0):
    """뇌(미니 GPT)가 미리 읽을 글 세상: 숫자 이름(네 꼴)과 그에 관한 질문·답 n개를 빈 줄로 이어 붙인 글."""
    rng = random.Random(seed)
    return "\n".join(text_example(rng.randrange(10), rng.randrange(4), rng.choice(TEXT_QUESTIONS), rng.randint(1, 9))
                     for _ in range(n)) + "\n"


class CharTokenizer:
    """글자 하나가 토큰 하나인 토크나이저."""

    def __init__(self, texts):
        self.itos = sorted(set("".join(texts)))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


def all_texts():
    """나올 수 있는 모든 글자를 모으기 위한 글: 모든 질문과 답, 숫자 이름."""
    out = [PREFIX, "\n질문: \n답: "] + [n for names in NAMES.values() for n in names]
    for d in range(10):
        for qt in QUESTION_TYPES:
            for k in range(1, 10):
                out.extend(qa(d, qt, k, 0, 0) + qa(d, qt, k, 1, 1) + qa(d, qt, k, 2, 2))
    return out


class Projector(nn.Module):
    """인코더 토큰(d_in차원)을 뇌의 글자 임베딩(d_out차원)으로: 선형 → GELU → 선형(LLaVA-1.5의 MLP 프로젝터)."""

    def __init__(self, d_in=64, d_out=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.GELU(), nn.Linear(d_out, d_out))

    def forward(self, z):
        return self.net(z)


class MiniVLM(nn.Module):
    """얼린 인코더들 + 프로젝터 + 뇌(MiniGPT). 입력 줄: ['입력: '의 글자] + [인코더 토큰 → 프로젝터] + [질문과 답의 글자]."""

    def __init__(self, brain, tokenizer, encoders, d_enc=64):
        super().__init__()
        self.brain = brain
        self.tok = tokenizer
        self.encoders = encoders                                  # 얼려 두므로 학습할 매개변수로 등록하지 않는다
        self.projectors = nn.ModuleDict({m: Projector(d_enc, brain.tok.embedding_dim) for m in encoders})
        self.prefix = torch.tensor(tokenizer.encode(PREFIX))

    @torch.no_grad()
    def encode(self, mod, x):
        enc = self.encoders[mod]
        enc.eval()
        return enc.features(x)                                    # (B, 토큰 수, d_enc)

    def embed(self, mod, x, text_ids):
        """(B, T) 글자 번호 앞에 '입력: '과 인코더 토큰을 붙인 임베딩 (B, len(prefix) + n + T, d)와 n."""
        m = self.projectors[mod](self.encode(mod, x))
        B, n, _ = m.shape
        pre = self.brain.tok(self.prefix).unsqueeze(0).expand(B, -1, -1)
        return torch.cat([pre, m, self.brain.tok(text_ids)], 1), n

    def run(self, emb):
        """임베딩 줄을 뇌에 통과시켜 (다음 글자 점수, 마지막 층의 은닉 상태)."""
        brain = self.brain
        T = emb.size(1)
        z = brain.drop(emb + brain.pos[:, :T])
        for block in brain.blocks:
            z = block(z, brain.mask[:T, :T])
        z = brain.norm(z)
        return brain.head(z), z

    def pad(self, texts):
        ids = [self.tok.encode(t) for t in texts]
        out = torch.zeros(len(ids), max(map(len, ids)), dtype=torch.long)
        for i, t in enumerate(ids):
            out[i, :len(t)] = torch.tensor(t)
        return out, [len(t) for t in ids]

    def loss(self, mod, x, texts, answer_starts):
        """답(과 끝의 줄바꿈) 글자만 맞히게 하는 교차 엔트로피(2.10의 SFT 손실 마스킹과 같다)."""
        ids, lengths = self.pad(texts)
        emb, n = self.embed(mod, x, ids)
        logits, _ = self.run(emb)
        off = len(self.prefix) + n
        pred = logits[:, off - 1: off - 1 + ids.size(1)]          # 자리 off − 1 + j에서 글자 j를 맞힌다
        mask = torch.zeros_like(ids, dtype=torch.bool)
        for i, (a, L) in enumerate(zip(answer_starts, lengths)):
            mask[i, a:L] = True
        return F.cross_entropy(pred[mask], ids[mask])

    @torch.no_grad()
    def answer(self, mod, x, question, max_new=16):
        """그림(또는 소리) 묶음 x에 같은 질문을 하고, 줄바꿈이 나올 때까지 1등 글자를 이어 쓴 답들."""
        self.brain.eval()
        ids, _ = self.pad([f"\n질문: {question}\n답: "] * len(x))
        emb, _ = self.embed(mod, x, ids)
        return self._greedy(emb, max_new)

    @torch.no_grad()
    def answer_text(self, contexts, question, max_new=16):
        """글로 된 입력(숫자 이름)에 질문하기: 인코더 없이 뇌만 쓴다."""
        self.brain.eval()
        ids, lengths = self.pad([f"{PREFIX}{c}\n질문: {question}\n답: " for c in contexts])
        outs = []
        for i, L in enumerate(lengths):                           # 길이가 달라 하나씩
            outs.extend(self._greedy(self.brain.tok(ids[i:i + 1, :L]), max_new))
        return outs

    def _greedy(self, emb, max_new):
        nl = self.tok.stoi["\n"]
        outs = [[] for _ in range(len(emb))]
        done = torch.zeros(len(emb), dtype=torch.bool)
        for _ in range(max_new):
            logits, _ = self.run(emb)
            nxt = logits[:, -1].argmax(-1)
            for i in range(len(emb)):
                if not done[i]:
                    if int(nxt[i]) == nl:
                        done[i] = True
                    else:
                        outs[i].append(int(nxt[i]))
            if done.all():
                break
            emb = torch.cat([emb, self.brain.tok(nxt).unsqueeze(1)], 1)
        return [self.tok.decode(o).strip() for o in outs]

    @torch.no_grad()
    def hidden(self, mod, x, question):
        """답을 쓰기 직전 자리의 마지막 층 은닉 상태 (B, d). mod="text"이면 x는 숫자 이름 목록."""
        self.brain.eval()
        if mod == "text":
            return torch.stack([self.run(self.brain.tok(torch.tensor([self.tok.encode(f"{PREFIX}{c}\n질문: {question}\n답: ")])))[1][0, -1]
                                for c in x])
        ids, _ = self.pad([f"\n질문: {question}\n답: "] * len(x))
        emb, _ = self.embed(mod, x, ids)
        return self.run(emb)[1][:, -1]


class Source:
    """한 감각의 학습 데이터: 입력 X, 숫자 Y, (그림이면) 획의 굵기·기울기, 쓸 질문 종류."""

    def __init__(self, X, Y, qtypes, thick=None, slant=None):
        self.X, self.Y, self.qtypes, self.thick, self.slant = X, Y, qtypes, thick, slant

    def batch(self, n, rng, gen):
        idx = torch.randint(len(self.X), (n,), generator=gen)
        texts, starts = [], []
        for i in idx.tolist():
            qt = rng.choice(self.qtypes)
            q, a = qa(int(self.Y[i]), qt, rng.randint(1, 9),
                      None if self.thick is None else int(self.thick[i]), None if self.slant is None else int(self.slant[i]))
            head = f"\n질문: {q}\n답: "
            texts.append(head + a + "\n")
            starts.append(len(head))
        return self.X[idx], texts, starts


def train_vlm(vlm, steps, sources, params, lr=2e-3, batch_size=64, text_ids=None, seed=0, log_every=0):
    """걸음마다 감각마다 batch_size개씩 뽑아 손실을 더한다. text_ids(글 세상의 글자 번호)를 주면
    같은 수의 글 토막으로 다음 글자 맞히기 손실도 더해, 글만 다루던 능력을 잊지 않게 한다."""
    params = list(params)
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    history, running = [], []
    for step in range(1, steps + 1):
        vlm.brain.train()
        loss = sum(vlm.loss(mod, *src.batch(batch_size, rng, gen)) for mod, src in sources.items())
        if text_ids is not None:
            L = 64
            starts = torch.randint(len(text_ids) - L - 1, (batch_size,), generator=gen)
            x = torch.stack([text_ids[s:s + L] for s in starts])
            y = torch.stack([text_ids[s + 1:s + L + 1] for s in starts])
            logits = vlm.brain(x)
            loss = loss + F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if log_every and step % log_every == 0:
            history.append((step, float(np.mean(running))))
            running = []
    return history


def evaluate(vlm, mod, X, Y, qtypes, n=300, thick=None, slant=None, seed=123):
    """시험 데이터 n개에 질문 종류마다 묻고, 답이 정답과 글자 하나 다르지 않게 같은 비율."""
    rng = random.Random(seed)
    idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    result = {}
    for qt in qtypes:
        pairs = [qa(int(Y[i]), qt, rng.randint(1, 9), None if thick is None else int(thick[i]),
                    None if slant is None else int(slant[i])) for i in idx]
        by_question = {}
        for j, (q, _) in enumerate(pairs):
            by_question.setdefault(q, []).append(j)
        correct = 0
        for q, js in by_question.items():
            outs = vlm.answer(mod, X[[idx[j] for j in js]], q)
            correct += sum(o == pairs[j][1] for o, j in zip(outs, js))
        result[qt] = correct / n
    return result


def text_accuracy(vlm, qtypes=TEXT_QUESTIONS, n=200, seed=7):
    """글로 된 입력(네 꼴의 숫자 이름)에 대한 질문·답 정확도: 뇌가 글 세상의 지식을 지니고 있는지."""
    rng = random.Random(seed)
    result = {}
    for qt in qtypes:
        correct = 0
        for _ in range(n):
            d, form, k = rng.randrange(10), rng.randrange(4), rng.randint(1, 9)
            q, a = qa(d, qt, k)
            correct += vlm.answer_text([NAMES[d][form]], q)[0] == a
        result[qt] = correct / n
    return result


def clone(vlm):
    """뇌와 프로젝터만 깊이 복사한 새 MiniVLM(인코더는 함께 쓴다). 같은 출발점에서 두 가지로 학습해 견줄 때."""
    new = MiniVLM(copy.deepcopy(vlm.brain), vlm.tok, vlm.encoders)
    new.projectors.load_state_dict(vlm.projectors.state_dict())
    return new
