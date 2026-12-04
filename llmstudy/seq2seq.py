"""Seq2Seq 번역 모델 도우미 (1.7).

1.7의 실습 01에서 한 단계씩 만든 코드를 그대로 모아 둔 모듈입니다.
연습용 한영 말뭉치(llmstudy.minikoen)를 토큰 번호로 바꾸고, GRU 인코더-디코더를 학습하고,
그리디 디코딩·빔 서치로 번역하고, BLEU로 채점합니다.
1.8(어텐션)과 1.10(트랜스포머)은 이 모듈의 데이터 준비, 학습 루프, 디코딩, BLEU를 그대로 다시 씁니다.
그래서 디코딩 함수들은 모델이 아래 세 메서드만 갖추면 어떤 모델이든 다룰 수 있게 만들었습니다.

    model.encode(X, lengths)        → enc (인코더가 디코더에게 넘기는 것을 담은 dict)
    model.init_state(enc)           → 디코더의 첫 상태
    model.decode(Y_in, state, enc)  → (로짓 (B, T, 어휘 수), 마지막 상태)

    from llmstudy.minikoen import make_splits
    from llmstudy.seq2seq import build_tokenizers, encode_pairs, Seq2Seq, train_epoch, translate

    train, valid, test = make_splits()
    ko_tok, en_tok = build_tokenizers(train)
    train_items = encode_pairs(train, ko_tok, en_tok)
    model = Seq2Seq(len(ko_tok), len(en_tok))
"""
import math
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import BPETokenizer, clean_text

__all__ = ["PAD", "UNK", "BOS", "EOS", "build_tokenizers", "encode_pairs", "make_batches", "Encoder", "Decoder",
           "Seq2Seq", "train_epoch", "evaluate_loss", "greedy_decode", "beam_search", "translate",
           "translate_items", "ngram_counts", "corpus_bleu", "save_model", "load_model"]

PAD, UNK, BOS, EOS = 0, 1, 2, 3      # llmstudy.tokenizer의 특수 토큰 번호와 같습니다


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def build_tokenizers(train_pairs, num_merges=1000):
    """학습 데이터의 한국어와 영어로 BPE 토크나이저를 하나씩 학습합니다(1.2의 BPE)."""
    ko = BPETokenizer.train([clean_text(k) for k, _ in train_pairs], num_merges)
    en = BPETokenizer.train([clean_text(e) for _, e in train_pairs], num_merges)
    return ko, en


def encode_pairs(pairs, src_tok, tgt_tok):
    """(원문, 번역문) 목록을 (원문 번호 목록, 번역문 번호 목록) 목록으로 바꿉니다. 특수 토큰은 붙이지 않습니다."""
    return [(src_tok.encode(s), tgt_tok.encode(t)) for s, t in pairs]


def make_batches(items, batch_size, shuffle=False, rng=None):
    """번호 목록 쌍을 배치 텐서로 묶습니다.

    길이가 비슷한 문장끼리 묶어 패딩을 줄입니다(50배치 분량씩 길이순으로 정렬).
    돌려주는 것: (X, X_len, Y_in, Y_out, idx)
      X      (B, S)    원문 번호, 짧은 문장은 [PAD]=0으로 채움
      X_len  (B,)      원문 길이
      Y_in   (B, T+1)  디코더 입력: [BOS] y1 ... yT
      Y_out  (B, T+1)  디코더 정답:  y1 ... yT [EOS]   (입력보다 한 칸 앞선 토큰)
      idx              이 배치에 든 문장들의 원래 순서 번호
    """
    order = list(range(len(items)))
    if shuffle:
        (rng or random).shuffle(order)
    batches = []
    for start in range(0, len(order), batch_size * 50):
        chunk = sorted(order[start:start + batch_size * 50], key=lambda i: len(items[i][0]))
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    if shuffle:
        (rng or random).shuffle(batches)
    for idx in batches:
        src = [items[i][0] for i in idx]
        tgt = [items[i][1] for i in idx]
        X = torch.full((len(idx), max(map(len, src))), PAD)
        for j, s in enumerate(src):
            X[j, :len(s)] = torch.tensor(s)
        Y_in = torch.full((len(idx), max(map(len, tgt)) + 1), PAD)
        Y_out = Y_in.clone()
        for j, t in enumerate(tgt):
            Y_in[j, :len(t) + 1] = torch.tensor([BOS] + t)
            Y_out[j, :len(t) + 1] = torch.tensor(t + [EOS])
        yield X, torch.tensor([len(s) for s in src]), Y_in, Y_out, idx


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    """원문을 차례로 읽는 GRU. 마지막 은닉 상태 h_T가 문맥 벡터 c입니다."""

    def __init__(self, vocab_size, emb_dim=128, hidden=256, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = nn.GRU(emb_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, X, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.embed(X)), lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=X.size(1))
        return out, h[0]            # 모든 시점의 은닉 상태 (B, S, H), 문맥 벡터 c = h_T (B, H)


class Decoder(nn.Module):
    """번역문을 한 토큰씩 쓰는 GRU. 매 시점 [앞 토큰의 임베딩; 문맥 벡터 c]를 입력으로 받습니다(Cho 등, 2014)."""

    def __init__(self, vocab_size, emb_dim=128, hidden=256, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.rnn = nn.GRU(emb_dim + hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, Y_in, state, c):
        e = self.drop(self.embed(Y_in))                          # (B, T, E)
        c_rep = c.unsqueeze(1).expand(-1, Y_in.size(1), -1)      # 모든 시점에 같은 c
        s, h = self.rnn(torch.cat([e, c_rep], dim=-1), state.unsqueeze(0))
        return self.out(self.drop(s)), h[0]                      # 로짓 (B, T, V), 마지막 상태 (B, H)


class Seq2Seq(nn.Module):
    """GRU 인코더-디코더. 디코더의 첫 상태 s_0도 문맥 벡터 c로 둡니다."""

    def __init__(self, src_vocab, tgt_vocab, emb_dim=128, hidden=256, dropout=0.1):
        super().__init__()
        self.encoder = Encoder(src_vocab, emb_dim, hidden, dropout)
        self.decoder = Decoder(tgt_vocab, emb_dim, hidden, dropout)
        self.config = dict(src_vocab=src_vocab, tgt_vocab=tgt_vocab, emb_dim=emb_dim, hidden=hidden, dropout=dropout)

    def encode(self, X, lengths):
        out, c = self.encoder(X, lengths)
        return {"c": c}                      # 디코더가 받는 것은 c 하나뿐입니다(병목)

    def init_state(self, enc):
        return enc["c"]

    def decode(self, Y_in, state, enc):
        return self.decoder(Y_in, state, enc["c"])

    def forward(self, X, lengths, Y_in):
        enc = self.encode(X, lengths)
        logits, _ = self.decode(Y_in, self.init_state(enc), enc)
        return logits


def _select(enc, index):
    """enc(dict)의 텐서를 배치 차원에서 골라냅니다(빔 서치에서 후보를 늘리거나 고를 때)."""
    return {k: v.index_select(0, index) for k, v in enc.items()}


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def train_epoch(model, items, optimizer, batch_size=64, clip=1.0, rng=None, device="cpu"):
    """티처 포싱으로 한 epoch 학습하고 토큰당 평균 손실을 돌려줍니다."""
    model.train()
    total, count = 0.0, 0
    for X, L, Y_in, Y_out, _ in make_batches(items, batch_size, shuffle=True, rng=rng):
        X, Y_in, Y_out = X.to(device), Y_in.to(device), Y_out.to(device)
        logits = model(X, L, Y_in)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y_out.reshape(-1), ignore_index=PAD)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        n = (Y_out != PAD).sum().item()
        total, count = total + loss.item() * n, count + n
    return total / count


@torch.no_grad()
def evaluate_loss(model, items, batch_size=128, device="cpu"):
    """티처 포싱으로 잰 토큰당 평균 손실과 토큰 정확도."""
    model.eval()
    total, correct, count = 0.0, 0, 0
    for X, L, Y_in, Y_out, _ in make_batches(items, batch_size):
        X, Y_in, Y_out = X.to(device), Y_in.to(device), Y_out.to(device)
        logits = model(X, L, Y_in)
        mask = Y_out != PAD
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), Y_out.reshape(-1),
                                 ignore_index=PAD, reduction="sum").item()
        correct += ((logits.argmax(-1) == Y_out) & mask).sum().item()
        count += mask.sum().item()
    return total / count, correct / count


# ---------------------------------------------------------------------------
# 번역(디코딩)
# ---------------------------------------------------------------------------
@torch.no_grad()
def greedy_decode(model, X, lengths, max_len=60):
    """매 시점 확률이 가장 높은 토큰 하나를 고릅니다. 배치 단위로 한꺼번에 번역합니다.

    반환: 문장마다 번호 목록([EOS] 앞까지)
    """
    model.eval()
    enc = model.encode(X, lengths)
    state = model.init_state(enc)
    y = torch.full((X.size(0), 1), BOS, device=X.device)
    outputs, done = [], torch.zeros(X.size(0), dtype=torch.bool, device=X.device)
    for _ in range(max_len):
        logits, state = model.decode(y, state, enc)
        y = logits[:, -1].argmax(-1, keepdim=True)
        outputs.append(y)
        done |= y[:, 0] == EOS
        if done.all():
            break
    result = []
    for row in torch.cat(outputs, dim=1).tolist():
        result.append(row[:row.index(EOS)] if EOS in row else row)
    return result


@torch.no_grad()
def beam_search(model, src_ids, beam_size=5, alpha=1.0, max_len=60, return_all=False):
    """문장 하나를 빔 서치로 번역합니다.

    점수 = 로그 확률의 합 / (길이 ** alpha). alpha=0이면 길이 보정이 없습니다.
    길이는 [EOS]까지 센 토큰 수입니다. 매 시점 점수(로그 확률의 합)가 높은 후보 beam_size개를 남기고,
    [EOS]로 끝난 후보가 beam_size개 모이면 그 가운데 보정 점수가 가장 높은 것을 고릅니다.
    return_all=True면 끝난 후보 전부를 (점수, 번호 목록, 로그 확률 합) 목록으로 돌려줍니다.
    """
    model.eval()
    device = next(model.parameters()).device
    X = torch.tensor([src_ids], device=device)
    enc = model.encode(X, torch.tensor([len(src_ids)]))
    state = model.init_state(enc)
    beams = [(0.0, [])]                      # (로그 확률 합, 지금까지 쓴 토큰)
    finished = []
    for t in range(max_len):
        k = len(beams)
        prev = torch.tensor([[b[1][-1] if b[1] else BOS] for b in beams], device=device)
        enc_k = _select(enc, torch.zeros(k, dtype=torch.long, device=device))
        logits, new_state = model.decode(prev, state, enc_k)
        logp = F.log_softmax(logits[:, -1], dim=-1)                       # (k, V)
        total = torch.tensor([b[0] for b in beams], device=device).unsqueeze(1) + logp
        top = total.view(-1).topk(min(beam_size * 2, total.numel()))
        candidates = []
        for score, flat in zip(top.values.tolist(), top.indices.tolist()):
            b, tok = divmod(flat, logp.size(1))
            if tok == EOS:
                length = len(beams[b][1]) + 1
                finished.append((score / length ** alpha, beams[b][1], score))
            else:
                candidates.append((score, beams[b][1] + [tok], b))
            if len(candidates) == beam_size:
                break
        if len(finished) >= beam_size or not candidates:   # 끝난 후보가 beam_size개 모이면 멈춥니다
            break
        beams = [(c[0], c[1]) for c in candidates]
        state = new_state.index_select(0, torch.tensor([c[2] for c in candidates], device=device))
    if not finished:
        finished = [(b[0] / max(len(b[1]), 1) ** alpha, b[1], b[0]) for b in beams]
    finished.sort(key=lambda f: -f[0])
    return finished if return_all else finished[0][1]


def translate(model, sentence, src_tok, tgt_tok, beam_size=1, alpha=1.0):
    """문장(문자열) 하나를 번역해 문자열로 돌려줍니다. beam_size=1이면 그리디 디코딩입니다."""
    ids = src_tok.encode(sentence)
    if beam_size == 1:
        out = greedy_decode(model, torch.tensor([ids], device=next(model.parameters()).device),
                            torch.tensor([len(ids)]))[0]
    else:
        out = beam_search(model, ids, beam_size, alpha)
    return tgt_tok.decode(out)


def translate_items(model, items, tgt_tok, batch_size=128, beam_size=1, alpha=1.0, device="cpu"):
    """번호 목록 쌍 전체를 번역해 (번역 문자열 목록, 정답 문자열 목록)을 원래 순서대로 돌려줍니다."""
    hyps, refs = [None] * len(items), [None] * len(items)
    for X, L, _, _, idx in make_batches(items, batch_size):
        if beam_size == 1:
            outs = greedy_decode(model, X.to(device), L)
        else:
            outs = [beam_search(model, items[i][0], beam_size, alpha) for i in idx]
        for i, o in zip(idx, outs):
            hyps[i] = tgt_tok.decode(o)
            refs[i] = tgt_tok.decode(items[i][1])
    return hyps, refs


# ---------------------------------------------------------------------------
# BLEU
# ---------------------------------------------------------------------------
def ngram_counts(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(hyps, refs, max_n=4, details=False):
    """말뭉치 BLEU(정답 번역 하나). 띄어쓰기로 자른 단어를 셉니다. 0~100 점.

    p_n = (모든 문장에서 겹친 n-gram 수의 합, 정답에 나온 횟수까지만 인정) / (번역문의 n-gram 수의 합)
    BP  = min(1, exp(1 - r / c))   r: 정답 단어 수의 합, c: 번역문 단어 수의 합
    BLEU = BP * exp(평균 log p_n)
    """
    match, total = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        hyp_len, ref_len = hyp_len + len(h), ref_len + len(r)
        for n in range(1, max_n + 1):
            hc, rc = ngram_counts(h, n), ngram_counts(r, n)
            match[n - 1] += sum(min(c, rc[g]) for g, c in hc.items())
            total[n - 1] += max(len(h) - n + 1, 0)
    precisions = [m / t if t else 0.0 for m, t in zip(match, total)]
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    score = bp * math.exp(sum(math.log(p) for p in precisions) / max_n) if min(precisions) > 0 else 0.0
    if details:
        return dict(bleu=100 * score, precisions=precisions, bp=bp, hyp_len=hyp_len, ref_len=ref_len)
    return 100 * score


# ---------------------------------------------------------------------------
# 저장과 불러오기
# ---------------------------------------------------------------------------
def save_model(model, path, **extra):
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_model(path, cls=Seq2Seq):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = cls(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
