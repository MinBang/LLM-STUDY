"""1.9 셀프 어텐션과 멀티헤드 어텐션.

1.9 노트북(01_build_self_attention.ipynb)에서 한 단계씩 만든 코드를 정리한 모듈입니다.
1.10 트랜스포머, 2.2 ViT, 2.8 미니 GPT에서 이 모듈을 불러다 씁니다.

마스크 약속: 이 모듈의 mask는 bool 텐서이고, True는 '볼 수 있는 자리', False는 '가릴 자리'입니다.
PyTorch의 F.scaled_dot_product_attention과 같은 약속이고, nn.MultiheadAttention과는 반대입니다.
"""
import math

import torch
from torch import nn

__all__ = [
    "scaled_dot_product_attention",
    "causal_mask",
    "padding_mask",
    "MultiHeadAttention",
]


def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """softmax(QKᵀ / √d_k) V를 계산합니다.

    q: (..., n_q, d_k)   k: (..., n_k, d_k)   v: (..., n_k, d_v)
    mask: (..., n_q, n_k)로 브로드캐스트되는 bool 텐서. True = 볼 수 있음.
    반환: 출력 (..., n_q, d_v), 어텐션 가중치 (..., n_q, n_k)

    주의: dropout을 주면 반환하는 가중치도 dropout을 거친 값이라 행의 합이 1이 아닐 수 있습니다
    (PyTorch와 같은 동작). 가중치를 그려 볼 때는 model.eval()로 dropout을 끄세요.
    한 행이 전부 False인 마스크는 소프트맥스 결과가 NaN이 되므로 쓰지 않습니다.
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., n_q, n_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)  # 행마다 합이 1 (dropout 전)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


def causal_mask(n, device=None):
    """i번째 토큰이 0..i번째 토큰만 보게 하는 (n, n) 아래 삼각 마스크. True = 볼 수 있음."""
    return torch.ones(n, n, dtype=torch.bool, device=device).tril()


def padding_mask(lengths, max_len=None):
    """문장 길이 목록으로 패딩 마스크를 만듭니다.

    lengths: (batch,) 각 문장의 실제 토큰 수
    반환: (batch, 1, 1, max_len) bool 텐서. 실제 토큰 자리는 True, 패딩 자리는 False.
    헤드와 쿼리 축으로 브로드캐스트되도록 가운데에 1인 축 두 개를 둡니다.
    """
    lengths = torch.as_tensor(lengths)
    max_len = int(lengths.max()) if max_len is None else max_len
    positions = torch.arange(max_len, device=lengths.device)  # (max_len,)
    return (positions[None, :] < lengths[:, None])[:, None, None, :]


class MultiHeadAttention(nn.Module):
    """멀티헤드 어텐션: 나누기 → 헤드마다 어텐션 → 합치기 → 섞기.

    x_kv를 주지 않으면 셀프 어텐션, 주면 크로스 어텐션(1.10 디코더)입니다.
    """

    def __init__(self, d_model, n_heads, dropout=0.0, bias=True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model({d_model})은 n_heads({n_heads})로 나누어떨어져야 합니다.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def _split(self, x):
        # (batch, n, d_model) → (batch, n_heads, n, d_k)
        batch, n, _ = x.shape
        return x.view(batch, n, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, x_q, x_kv=None, mask=None):
        """x_q: (batch, n_q, d_model), x_kv: (batch, n_k, d_model) 또는 None.

        반환: 출력 (batch, n_q, d_model), 헤드별 어텐션 가중치 (batch, n_heads, n_q, n_k)
        """
        if x_kv is None:
            x_kv = x_q
        q = self._split(self.w_q(x_q))  # (batch, h, n_q, d_k)
        k = self._split(self.w_k(x_kv))  # (batch, h, n_k, d_k)
        v = self._split(self.w_v(x_kv))  # (batch, h, n_k, d_k)
        out, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
        batch, _, n_q, _ = out.shape
        out = out.transpose(1, 2).reshape(batch, n_q, self.d_model)  # 헤드 이어 붙이기
        return self.w_o(out), weights
