"""1.10 트랜스포머.

1.10 노트북(01_build_transformer.ipynb)에서 한 부품씩 만든 코드를 정리한 모듈입니다.
1.9의 멀티헤드 어텐션(llmstudy.attention)을 그대로 불러다 씁니다.

번역기의 겉모양은 1.7, 1.8의 번역기와 같아서 llmstudy.seq2seq의 학습·번역·BLEU 함수를 그대로 쓸 수 있습니다.
  encode(X, lengths) → dict      원문을 읽어 인코더 출력(메모리)과 [PAD] 마스크를 만듭니다
  init_state(enc)                 지금까지 쓴 번역문 토큰(처음에는 빈 텐서)
  decode(Y_in, state, enc)        새 토큰을 이어 붙이고, 마지막 자리의 로짓을 냅니다
  forward(X, lengths, Y_in)       티처 포싱으로 모든 시점의 로짓을 한꺼번에 냅니다(학습용)

    from llmstudy.transformer import Transformer
    model = Transformer(len(ko_tok), len(en_tok))
"""
import math

import torch
from torch import nn

from llmstudy.attention import MultiHeadAttention, causal_mask

__all__ = [
    "sinusoidal_encoding",
    "PositionalEncoding",
    "FeedForward",
    "Residual",
    "EncoderBlock",
    "DecoderBlock",
    "Transformer",
    "noam_lambda",
]

PAD = 0


def sinusoidal_encoding(max_len, d_model):
    """사인·코사인 위치 인코딩 (max_len, d_model).

    PE[pos, 2i] = sin(pos / 10000^(2i/d)),  PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
    """
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)          # (max_len, 1)
    i2 = torch.arange(0, d_model, 2, dtype=torch.float32)                  # 2i = 0, 2, 4, ...
    angle = pos / 10000 ** (i2 / d_model)                                  # (max_len, d_model/2)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class PositionalEncoding(nn.Module):
    """토큰 임베딩에 위치 정보를 더합니다.

    kind="sinusoidal": 사인·코사인으로 정해진 값(학습하지 않음, 원 논문)
    kind="learned"   : 자리마다 학습하는 벡터(위치 임베딩, BERT·GPT·ViT)
    kind="none"      : 위치 정보를 더하지 않음(실험용)
    """

    def __init__(self, d_model, max_len=256, kind="sinusoidal"):
        super().__init__()
        self.kind = kind
        if kind == "sinusoidal":
            self.register_buffer("pe", sinusoidal_encoding(max_len, d_model))
        elif kind == "learned":
            self.pe = nn.Parameter(torch.randn(max_len, d_model) * 0.02)
        elif kind != "none":
            raise ValueError(f"알 수 없는 위치 인코딩: {kind}")

    def forward(self, x):                      # x: (B, n, d_model)
        if self.kind == "none":
            return x
        return x + self.pe[: x.size(1)]


class FeedForward(nn.Module):
    """위치별 피드포워드 신경망: FFN(x) = max(0, x W1 + b1) W2 + b2. 토큰마다 따로, 같은 가중치로."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.w2(self.drop(torch.relu(self.w1(x))))


class Residual(nn.Module):
    """부품 하나를 잔차 연결과 층 정규화로 감쌉니다.

    Post-LN(원 논문): x ← LN(x + Dropout(Sublayer(x)))
    Pre-LN          : x ← x + Dropout(Sublayer(LN(x)))
    """

    def __init__(self, d_model, dropout, pre_ln):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.pre_ln = pre_ln

    def forward(self, x, sublayer):
        if self.pre_ln:
            return x + self.drop(sublayer(self.norm(x)))
        return self.norm(x + self.drop(sublayer(x)))


class EncoderBlock(nn.Module):
    """인코더 블록: 멀티헤드 셀프 어텐션 → 피드포워드, 둘 다 잔차 연결과 층 정규화로 감쌈."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, pre_ln=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.res1 = Residual(d_model, dropout, pre_ln)
        self.res2 = Residual(d_model, dropout, pre_ln)
        self.attn = None                       # 마지막으로 계산한 어텐션 가중치 (B, h, S, S)

    def forward(self, x, src_mask):
        def sa(z):
            out, self.attn = self.self_attn(z, mask=src_mask)
            return out
        x = self.res1(x, sa)
        return self.res2(x, self.ffn)


class DecoderBlock(nn.Module):
    """디코더 블록: 마스크드 셀프 어텐션 → 크로스 어텐션 → 피드포워드."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1, pre_ln=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.res1 = Residual(d_model, dropout, pre_ln)
        self.res2 = Residual(d_model, dropout, pre_ln)
        self.res3 = Residual(d_model, dropout, pre_ln)
        self.self_weights = self.cross_weights = None

    def forward(self, y, memory, tgt_mask, mem_mask):
        def sa(z):
            out, self.self_weights = self.self_attn(z, mask=tgt_mask)
            return out

        def ca(z):
            out, self.cross_weights = self.cross_attn(z, memory, mask=mem_mask)   # 쿼리는 디코더, 키·값은 인코더
            return out
        y = self.res1(y, sa)
        y = self.res2(y, ca)
        return self.res3(y, self.ffn)


class Transformer(nn.Module):
    """인코더-디코더 트랜스포머 번역기(Vaswani 등, 2017).

    pos: 위치 인코딩 종류("sinusoidal", "learned", "none")
    pre_ln: False면 원 논문의 Post-LN, True면 Pre-LN
    출력층은 번역문 임베딩과 가중치를 공유합니다.
    """

    def __init__(self, src_vocab, tgt_vocab, d_model=128, n_heads=4, n_layers=2, d_ff=512, dropout=0.1,
                 pos="sinusoidal", pre_ln=False, max_len=256):
        super().__init__()
        self.config = dict(src_vocab=src_vocab, tgt_vocab=tgt_vocab, d_model=d_model, n_heads=n_heads,
                           n_layers=n_layers, d_ff=d_ff, dropout=dropout, pos=pos, pre_ln=pre_ln, max_len=max_len)
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD)
        self.pos = PositionalEncoding(d_model, max_len, pos)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([EncoderBlock(d_model, n_heads, d_ff, dropout, pre_ln) for _ in range(n_layers)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, n_heads, d_ff, dropout, pre_ln) for _ in range(n_layers)])
        self.enc_norm = nn.LayerNorm(d_model) if pre_ln else nn.Identity()   # Pre-LN은 맨 끝에 한 번 더 정규화
        self.dec_norm = nn.LayerNorm(d_model) if pre_ln else nn.Identity()
        self.out = nn.Linear(d_model, tgt_vocab)
        self.out.weight = self.tgt_embed.weight                              # 임베딩과 출력층의 가중치 공유
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() > 1 and name != "pos.pe":
                nn.init.xavier_uniform_(p)
        with torch.no_grad():                                            # [PAD]의 임베딩은 0으로 둡니다
            self.src_embed.weight[PAD].zero_()
            self.tgt_embed.weight[PAD].zero_()

    def _embed(self, embed, ids):
        return self.drop(self.pos(embed(ids) * math.sqrt(self.d_model)))

    def encode(self, X, lengths=None):
        src_mask = (X != PAD)[:, None, None, :]                   # (B, 1, 1, S): 진짜 토큰만 True
        x = self._embed(self.src_embed, X)
        for block in self.encoder:
            x = block(x, src_mask)
        return {"memory": self.enc_norm(x), "mask": X != PAD}

    def _decode_all(self, Y_in, enc):
        n = Y_in.size(1)
        tgt_mask = causal_mask(n, device=Y_in.device)[None, None] & (Y_in != PAD)[:, None, None, :]
        mem_mask = enc["mask"][:, None, None, :]
        y = self._embed(self.tgt_embed, Y_in)
        for block in self.decoder:
            y = block(y, enc["memory"], tgt_mask, mem_mask)
        return self.out(self.dec_norm(y))                         # (B, n, V)

    def forward(self, X, lengths, Y_in):
        return self._decode_all(Y_in, self.encode(X, lengths))

    def init_state(self, enc):
        return torch.zeros(enc["memory"].size(0), 0, dtype=torch.long, device=enc["memory"].device)

    def decode(self, Y_in, state, enc):
        """state(지금까지 쓴 토큰)에 Y_in을 이어 붙여 디코더를 다시 돌리고, 마지막 자리의 로짓을 냅니다.

        RNN과 달리 디코더에는 넘겨줄 은닉 상태가 없으므로, 지금까지 쓴 토큰 전체를 상태로 들고 다닙니다.
        (실제 서비스에서는 앞 토큰들의 키·값을 저장해 두는 KV 캐시로 이 반복 계산을 줄입니다. 2.9 참고)
        """
        prefix = torch.cat([state, Y_in], dim=1)
        logits = self._decode_all(prefix, enc)
        return logits[:, -Y_in.size(1):], prefix


def noam_lambda(d_model, warmup):
    """워밍업 학습률 배율: d_model^-0.5 · min(step^-0.5, step · warmup^-1.5).

    torch.optim.lr_scheduler.LambdaLR(optimizer, noam_lambda(d, w))와 함께 쓰고, 옵티마이저의 lr은 1로 둡니다.
    """
    def f(step):
        step = max(step, 1)
        return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
    return f
