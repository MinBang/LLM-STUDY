"""2.11 적은 자원으로 고쳐 쓰기: LoRA 층, 학습 메모리 계산, absmax 양자화, RAG용 문서 쪼개기와 검색.

2.11 노트북(01_build_lora.ipynb, 02_use_peft_and_rag.ipynb)에서 만든 코드를 정리한 모듈입니다.

    from llmstudy.lora import add_lora, lora_parameters, merge_lora, fake_quantize_model
    add_lora(model, r=4, alpha=8)                 # 모든 선형층에 LoRA를 붙이고 원래 가중치는 얼린다
    fake_quantize_model(model, bits=4, per="row")  # 가중치를 4비트로 바꿨다가 되돌려 오차를 본다
"""
import math
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["training_memory", "LoRALinear", "add_lora", "lora_parameters", "merge_lora", "absmax_quantize",
           "dequantize", "fake_quantize_model", "chunk_markdown", "E5Embedder", "search"]


def training_memory(n_params, mixed_precision=True):
    """Adam으로 학습할 때 활성값을 뺀 메모리(바이트). 혼합 정밀도면 가중치·기울기 16비트(2+2)에
    32비트 사본과 Adam의 두 상태(4+4+4)로 매개변수마다 16바이트, float32만 쓰면 4+4+8 = 16바이트."""
    return 16 * n_params


class LoRALinear(nn.Module):
    """h = W0 x + (α/r) B A x. W0(원래 선형층)은 얼리고 A(r×k), B(d×r)만 학습한다.
    A는 작은 무작위 값, B는 0에서 시작하므로 처음에는 원래 층과 똑같이 계산한다."""

    def __init__(self, base, r=4, alpha=8):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        d, k = base.out_features, base.in_features
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.randn(r, k) / math.sqrt(k))
        self.B = nn.Parameter(torch.zeros(d, r))

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

    def delta(self):
        """ΔW = (α/r) B A, 모양 (d, k)."""
        return self.scale * self.B @ self.A


def add_lora(model, r=4, alpha=8, targets=None):
    """model 안의 nn.Linear를 LoRALinear로 바꾼다(가중치를 묶은 출력층 head는 빼고). 나머지 매개변수는 모두 얼린다.
    targets가 있으면 이름에 그 문자열이 들어간 층만 바꾼다. 반환: 바꾼 층의 이름 목록."""
    for p in model.parameters():
        p.requires_grad = False
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and full != "head" and (targets is None or any(t in full for t in targets)):
                setattr(module, child_name, LoRALinear(child, r, alpha))
                replaced.append(full)
    return replaced


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]


@torch.no_grad()
def merge_lora(model):
    """LoRA의 변화량을 원래 가중치에 더해 넣고 LoRALinear를 보통의 nn.Linear로 되돌린다(추론 때 추가 계산 0)."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight += child.delta()
                setattr(module, child_name, child.base)
    return model


def absmax_quantize(w, bits=8, per="row", group=None):
    """absmax 양자화: 가장 큰 절댓값을 최대 정수(2^(bits−1) − 1, 8비트면 127, 4비트면 7)에 맞추는 눈금으로 반올림한다.
    per="tensor"면 행렬 전체에 눈금 하나, "row"면 행(출력 차원)마다 하나, group이 있으면 행을 group개씩 잘라 묶음마다 하나.
    반환: (정수 텐서, 눈금)."""
    qmax = 2 ** (bits - 1) - 1
    if group:                                            # 행마다 group개씩 잘라 묶음을 만든다(끝은 0으로 채움)
        d, k = w.shape
        g = F.pad(w, (0, (-k) % group)).reshape(d, -1, group)
        scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        return torch.round(g / scale).clamp(-qmax, qmax), (scale, (d, k), group)
    if per == "tensor":
        scale = w.abs().max().clamp(min=1e-12) / qmax
    else:
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / qmax
    return torch.round(w / scale).clamp(-qmax, qmax), scale


def dequantize(q, scale):
    if isinstance(scale, tuple):
        s, (d, k), group = scale
        return (q * s).reshape(d, -1)[:, :k]
    return q * scale


@torch.no_grad()
def fake_quantize_model(model, bits=8, per="row", group=None, skip=("embed", "tok", "head", "lm_head")):
    """모델의 선형층 가중치를 양자화했다가 바로 되돌려(가짜 양자화) 양자화 오차만 남긴다. 임베딩과 출력층은 건드리지 않는다.
    반환: 바꾼 층 수."""
    n = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and not any(s in name for s in skip):
            q, scale = absmax_quantize(module.weight.data, bits, per, group)
            module.weight.data = dequantize(q, scale).to(module.weight.dtype)
            n += 1
    return n


def chunk_markdown(path, max_chars=600):
    """마크다운 문서를 절(## 제목) 단위로 나누고, 긴 절은 문단을 모아 max_chars 안팎의 조각(청크)으로 자른다.
    그림 줄과 코드 블록은 뺀다. 반환: [{"source", "section", "text"}]."""
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    title = text.splitlines()[0].lstrip("# ").strip() if text else ""
    chunks, section, buf = [], title, []

    def flush():
        body = " ".join(buf).strip()
        if len(body) > 40:
            chunks.append({"source": str(path), "section": section, "text": f"[{title} › {section}] {body}"})
        buf.clear()

    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para or para.startswith("![") or para.startswith("|---") or para.startswith("<"):
            continue
        if para.startswith("## ") or para.startswith("### "):
            flush()
            section = para.splitlines()[0].lstrip("# ").strip()
            continue
        if sum(len(b) for b in buf) + len(para) > max_chars:
            flush()
        buf.append(re.sub(r"\s+", " ", para))
    flush()
    return chunks


class E5Embedder:
    """multilingual-e5로 문장 임베딩: 마지막 층 벡터를 평균 내고 길이를 1로 맞춘다. 질문에는 'query: ',
    문서에는 'passage: '를 앞에 붙이는 것이 이 모델의 약속이다."""

    def __init__(self, name="intfloat/multilingual-e5-small"):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()

    @torch.no_grad()
    def __call__(self, texts, kind="passage", batch_size=32, max_length=512):
        out = []
        for i in range(0, len(texts), batch_size):
            x = self.tok([f"{kind}: {t}" for t in texts[i:i + batch_size]], return_tensors="pt", padding=True,
                         truncation=True, max_length=max_length)
            h = self.model(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1).float()
            out.append(F.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(out)


def search(query_vec, doc_vecs, k=3):
    """코사인 유사도(길이 1 벡터의 내적)가 가장 큰 문서 k개의 (번호, 점수)."""
    scores = doc_vecs @ query_vec
    top = scores.topk(k)
    return list(zip(top.indices.tolist(), top.values.tolist()))
