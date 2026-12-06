"""2.9 오늘날의 LLM은 어떻게 생겼나: RMSNorm, RoPE, SwiGLU, 그룹쿼리 어텐션(GQA)과 KV 캐시, 전문가 혼합(MoE).

2.9 노트북(01_build_modern_llm.ipynb, 02_lab_parts_ablation.ipynb)에서 만든 코드를 정리한 모듈입니다.
2.8의 미니 GPT(GPT-2 모양)에서 부품을 하나씩 바꿔 끼울 수 있게 만들었습니다.

    from llmstudy.modern import ModernGPT, generate_cached
    gpt2 = ModernGPT(V, norm="ln", pos="learned", ffn="relu")          # 2.8의 미니 GPT와 같은 모양
    llama = ModernGPT(V, norm="rms", pos="rope", ffn="swiglu", n_kv_heads=2)   # LLaMA 모양
    generate_cached(llama, prompt_ids, 100, top_p=0.9)                 # KV 캐시로 한 토큰씩 이어 쓰기
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from llmstudy.gpt import filter_logits

__all__ = ["RMSNorm", "rope_angles", "apply_rope", "Attention", "MLP", "SwiGLU", "MoE", "ModernBlock", "ModernGPT",
           "swiglu_hidden", "generate_cached", "kv_cache_bytes"]


class RMSNorm(nn.Module):
    """RMSNorm(x) = x / sqrt(mean(x²) + eps) ⊙ g. 층 정규화에서 평균 빼기와 치우침(β)을 뺀 것."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_angles(n_pos, d_head, base=10000.0, start=0):
    """자리 start, ..., start + n_pos - 1의 회전 각도 m·θ_i의 (cos, sin). 모양 (n_pos, d_head / 2).
    θ_i = base^(-2i / d_head): 앞쪽 차원 쌍은 빨리, 뒤쪽 쌍은 느리게 돈다."""
    theta = base ** (-torch.arange(0, d_head, 2, dtype=torch.float32) / d_head)
    angle = torch.outer(torch.arange(start, start + n_pos, dtype=torch.float32), theta)
    return angle.cos(), angle.sin()


def apply_rope(x, cos, sin):
    """x (..., T, d_head)의 차원 쌍 (0, 1), (2, 3), ...을 자리마다 각도만큼 돌린다(RoFormer 논문의 짝짓기).
    (x1, x2) → (x1 cos − x2 sin, x1 sin + x2 cos)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class Attention(nn.Module):
    """인과 셀프 어텐션. n_kv_heads < n_heads면 그룹쿼리 어텐션(GQA), 1이면 멀티쿼리 어텐션(MQA).
    rope=True면 쿼리와 키를 자리만큼 돌린다. cache(dict)를 주면 키·값을 쌓아 두고 다음 호출에서 다시 쓴다(KV 캐시)."""

    def __init__(self, d_model, n_heads, n_kv_heads=None, rope=True, bias=False):
        super().__init__()
        self.n_heads, self.n_kv = n_heads, n_kv_heads or n_heads
        if n_heads % self.n_kv:
            raise ValueError("n_heads는 n_kv_heads로 나누어떨어져야 합니다.")
        self.d_head = d_model // n_heads
        self.rope = rope
        self.w_q = nn.Linear(d_model, n_heads * self.d_head, bias=bias)
        self.w_k = nn.Linear(d_model, self.n_kv * self.d_head, bias=bias)
        self.w_v = nn.Linear(d_model, self.n_kv * self.d_head, bias=bias)
        self.w_o = nn.Linear(n_heads * self.d_head, d_model, bias=bias)

    def forward(self, x, cos=None, sin=None, cache=None):
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)      # (B, h, T, d_head)
        k = self.w_k(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)         # (B, h_kv, T, d_head)
        v = self.w_v(x).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        if self.rope:
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:                                                      # KV 캐시: 앞 토큰들의 키·값에 이어 붙인다
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        if self.n_kv < self.n_heads:                                               # 키·값 헤드 하나를 쿼리 헤드 여럿이 나눠 씀
            k = k.repeat_interleave(self.n_heads // self.n_kv, dim=1)
            v = v.repeat_interleave(self.n_heads // self.n_kv, dim=1)
        S = k.size(2)
        if S == T:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:                                                                      # 새 토큰 T개가 앞의 S - T개와 자기 앞까지를 본다
            mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(diagonal=S - T)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.w_o(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    """2017년식 피드포워드: act(x W1 + b1) W2 + b2 (act는 ReLU 또는 GELU)."""

    def __init__(self, d_model, d_ff, act="relu", bias=True):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)
        self.act = F.relu if act == "relu" else F.gelu

    def forward(self, x):
        return self.down(self.act(self.up(x)))


class SwiGLU(nn.Module):
    """SwiGLU 피드포워드: (SiLU(x W_gate) ⊙ x W_up) W_down. 한쪽 경로가 다른 쪽의 문(gate)이 된다."""

    def __init__(self, d_model, d_ff, bias=False):
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=bias)
        self.up = nn.Linear(d_model, d_ff, bias=bias)
        self.down = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def swiglu_hidden(d_model, multiple=8):
    """행렬이 3개인 SwiGLU의 매개변수가 4d짜리 MLP(행렬 2개)와 비슷하도록 숨은 차원을 2/3 × 4d로 줄이고,
    multiple의 배수로 올린다(LLaMA의 방식). d_model = 128이면 344."""
    h = int(2 * 4 * d_model / 3)
    return multiple * math.ceil(h / multiple)


class MoE(nn.Module):
    """전문가 혼합: 라우터가 토큰마다 전문가(SwiGLU) n_experts개 가운데 점수가 높은 top_k개를 골라 계산하고,
    고른 전문가들의 확률(합이 1이 되도록 다시 나눔)로 출력을 섞는다.
    aux_loss는 전문가에게 토큰이 고루 가도록 하는 부하 균형 손실(Switch Transformer): n_experts × Σ f_e P_e."""

    def __init__(self, d_model, d_ff, n_experts=4, top_k=2):
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(n_experts)])
        self.aux_loss = torch.tensor(0.0)
        self.choice = None                                   # 마지막으로 고른 전문가 번호 (B, T, top_k)

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        probs = self.router(flat).softmax(-1)                # (N, E)
        top_p, top_i = probs.topk(self.top_k, dim=-1)        # (N, k)
        top_p = top_p / top_p.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            if rows.numel():
                out.index_add_(0, rows, top_p[rows, slot, None] * expert(flat[rows]))
        frac = F.one_hot(top_i, self.n_experts).sum(1).float().mean(0) / self.top_k   # 전문가마다 받은 토큰 비율 f_e
        self.aux_loss = self.n_experts * (frac * probs.mean(0)).sum()
        self.choice = top_i.view(B, T, self.top_k)
        return out.view(B, T, D)


class ModernBlock(nn.Module):
    """Pre-LN 블록: x + Attn(Norm(x)), 그다음 x + FFN(Norm(x))."""

    def __init__(self, d_model, n_heads, d_ff, norm="rms", ffn="swiglu", n_kv_heads=None, rope=True,
                 n_experts=0, top_k=2):
        super().__init__()
        bias = norm == "ln"                                  # GPT-2식은 치우침이 있고, LLaMA식은 없다
        make_norm = (lambda: nn.LayerNorm(d_model)) if norm == "ln" else (lambda: RMSNorm(d_model))
        self.norm1, self.norm2 = make_norm(), make_norm()
        self.attn = Attention(d_model, n_heads, n_kv_heads, rope=rope, bias=bias)
        if n_experts:
            self.ffn = MoE(d_model, d_ff, n_experts, top_k)
        elif ffn == "swiglu":
            self.ffn = SwiGLU(d_model, d_ff, bias=bias)
        else:
            self.ffn = MLP(d_model, d_ff, ffn, bias=bias)

    def forward(self, x, cos=None, sin=None, cache=None):
        x = x + self.attn(self.norm1(x), cos, sin, cache)
        return x + self.ffn(self.norm2(x))


class ModernGPT(nn.Module):
    """부품을 골라 끼우는 미니 GPT.

    norm: "ln"(층 정규화, 치우침 있음) 또는 "rms"(RMSNorm, 치우침 없음)
    pos: "learned"(학습하는 위치 임베딩을 더함) 또는 "rope"(쿼리·키를 회전)
    ffn: "relu", "gelu"(4d짜리 MLP) 또는 "swiglu"(2/3 × 4d짜리 SwiGLU)
    n_kv_heads: 키·값 헤드 수(None이면 n_heads와 같음 = 보통의 멀티헤드 어텐션)
    n_experts: 0보다 크면 피드포워드를 전문가 혼합(전문가마다 숨은 차원 d_ff / top_k)으로
    norm="ln", pos="learned", ffn="relu"이면 2.8의 MiniGPT와 모양과 매개변수 수가 같다.
    """

    def __init__(self, vocab_size, block_size=128, d_model=128, n_heads=4, n_layers=4, d_ff=None, norm="rms",
                 pos="rope", ffn="swiglu", n_kv_heads=None, n_experts=0, top_k=2, rope_base=10000.0):
        super().__init__()
        self.block_size, self.pos_kind = block_size, pos
        self.d_head, self.rope_base = d_model // n_heads, rope_base
        if d_ff is None:
            d_ff = swiglu_hidden(d_model) if (ffn == "swiglu" or n_experts) else 4 * d_model
        if n_experts:
            d_ff = d_ff // top_k                             # 토큰 하나가 거치는 계산은 같게
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, block_size, d_model) * 0.02) if pos == "learned" else None
        self.blocks = nn.ModuleList([ModernBlock(d_model, n_heads, d_ff, norm, ffn, n_kv_heads, pos == "rope",
                                                 n_experts, top_k) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model) if norm == "ln" else RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight                   # 가중치 묶기(2.8)
        nn.init.normal_(self.tok.weight, std=0.02)

    def forward(self, x, caches=None, start=0):
        """x: (B, T) 토큰 번호 → (B, T, vocab_size). caches(층마다 dict 하나)를 주면 KV 캐시를 쓰고,
        start는 x의 첫 토큰이 전체에서 몇 번째 자리인지다."""
        T = x.size(1)
        z = self.tok(x)
        cos = sin = None
        if self.pos is not None:
            z = z + self.pos[:, start:start + T]
        else:
            cos, sin = rope_angles(T, self.d_head, self.rope_base, start)
        for i, block in enumerate(self.blocks):
            z = block(z, cos, sin, None if caches is None else caches[i])
        return self.head(self.norm(z))

    @property
    def aux_loss(self):
        losses = [b.ffn.aux_loss for b in self.blocks if isinstance(b.ffn, MoE)]
        return sum(losses) / len(losses) if losses else 0.0

    def n_params(self, embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if embedding:
            return n
        return n - self.tok.weight.numel() - (self.pos.numel() if self.pos is not None else 0)

    def n_active_params(self):
        """토큰 하나가 실제로 거치는 매개변수 수(MoE면 고른 전문가 top_k개만 센다)."""
        n = self.n_params()
        for b in self.blocks:
            if isinstance(b.ffn, MoE):
                per = sum(p.numel() for p in b.ffn.experts[0].parameters())
                n -= per * (b.ffn.n_experts - b.ffn.top_k)
        return n


@torch.no_grad()
def generate_cached(model, prompt_ids, n_tokens, greedy=False, temperature=1.0, top_k=None, top_p=None,
                    stop_id=None, generator=None):
    """KV 캐시로 이어 쓰기: 앞부분은 한 번에 읽고(프리필), 그 뒤로는 새 토큰 하나만 넣는다.
    learned 위치 임베딩이면 전체 길이가 block_size를 넘을 수 없다."""
    model.eval()
    ids = list(prompt_ids)
    caches = [dict() for _ in model.blocks]
    logits = model(torch.tensor([ids]), caches, start=0)[0, -1]
    for _ in range(n_tokens):
        if greedy:
            nxt = int(logits.argmax())
        else:
            probs = filter_logits(logits, temperature, top_k, top_p).softmax(-1)
            nxt = int(torch.multinomial(probs, 1, generator=generator))
        if stop_id is not None and nxt == stop_id:
            break
        ids.append(nxt)
        logits = model(torch.tensor([[nxt]]), caches, start=len(ids) - 1)[0, -1]
    return ids


def kv_cache_bytes(n_layers, n_kv_heads, d_head, seq_len, batch=1, bytes_per=2):
    """KV 캐시 메모리 = 2(키와 값) × 층 수 × 키·값 헤드 수 × 헤드 차원 × 토큰 수 × 배치 × 수 하나의 바이트."""
    return 2 * n_layers * n_kv_heads * d_head * seq_len * batch * bytes_per
