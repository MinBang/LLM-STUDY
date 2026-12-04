# 2.9 오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [3부 생성](../README.md) › 2.9  
> 이전: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../ch08-gpt/README.md) · 다음: [2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](../ch10-instruction-tuning-and-alignment/README.md)

**한 줄 요약** — 2017년의 트랜스포머와 오늘날의 LLM(LLaMA 계열 등)은 무엇이 다를까요? RMSNorm, RoPE, SwiGLU, GQA, KV 캐시, MoE를 하나씩 미니 GPT에 끼워 넣으며 그 이유를 이해합니다.

**비유로 먼저 보기** — 1886년의 첫 자동차와 오늘의 자동차는 둘 다 '엔진과 바퀴'로 움직이지만 부품은 많이 다릅니다. 현대 LLM도 뼈대는 1.10의 트랜스포머 그대로이고, 부품 하나하나가 더 빠르고 안정적인 것으로 바뀌었습니다.

**1막과의 연결** — 트랜스포머 부품 전체(1.9, 1.10), 미니 GPT(2.8)

## 이 장에서 던지는 질문

- 위치 정보를 '더하는' 대신 '회전'으로 넣으면 무엇이 좋을까요?
- 글을 한 토큰씩 생성할 때, 매번 앞 문장 전체를 다시 계산해야 할까요?
- 파라미터는 많지만 계산은 적게 하는 방법이 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- Pre-LN과 RMSNorm을 쓰는 이유를 설명할 수 있습니다.
- RoPE가 회전으로 상대 위치를 표현하는 원리를 설명하고 구현할 수 있습니다.
- SwiGLU 피드포워드를 구현할 수 있습니다.
- KV 캐시를 구현하고, MQA·GQA가 메모리를 줄이는 원리를 설명할 수 있습니다.
- FlashAttention과 MoE의 핵심 아이디어를 설명할 수 있습니다.
- 공개 모델의 설정 파일을 읽고 파라미터 수와 KV 캐시 메모리를 계산할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../ch08-gpt/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 회전 행렬, 복소수와 오일러 공식, 행렬과 행렬 곱, 원소별 곱(아다마르 곱)

## 이야기 흐름

1. 2017년과 오늘: 부품 비교표
2. 정규화: Post-LN → Pre-LN → RMSNorm
3. 위치: 사인파 → 학습 위치 임베딩 → RoPE
4. 피드포워드: ReLU → GELU → SwiGLU
5. 추론 효율: KV 캐시, 멀티쿼리·그룹쿼리 어텐션
6. 긴 문맥과 FlashAttention: 병목은 계산이 아니라 메모리 이동
7. 전문가 혼합(MoE): 토큰마다 필요한 전문가만 부르기
8. 실전: 미니 GPT를 부품 하나씩 업그레이드하며 비교
9. 공개 모델의 설정 파일(config.json) 읽는 법

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① RMSNorm**

```math
\mathrm{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}
```

층 정규화에서 평균 빼기를 생략하고 크기만 맞춥니다. 계산이 줄고 성능은 비슷합니다.

**② RoPE: 위치만큼 회전하기**

```math
\begin{pmatrix} x'_1 \\ x'_2 \end{pmatrix} = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}, \qquad \langle R_m\mathbf{q},\, R_n\mathbf{k} \rangle = \langle \mathbf{q},\, R_{n-m}\mathbf{k} \rangle
```

m번째 위치의 쿼리·키를 m에 비례한 각도만큼 돌립니다. 그러면 내적에는 두 위치의 차이(n - m)만 남아, 상대 위치가 자연스럽게 반영됩니다.

**③ SwiGLU 피드포워드**

```math
\mathrm{FFN}_{\text{SwiGLU}}(\mathbf{x}) = \left(\mathrm{SiLU}(\mathbf{x}W_1) \odot \mathbf{x}V\right)W_2, \qquad \mathrm{SiLU}(z) = z\,\sigma(z)
```

한쪽 경로가 다른 경로의 '문(gate)' 역할을 합니다. LSTM의 게이트(1.6)와 닮은 아이디어입니다.

**④ KV 캐시 메모리**

```math
\text{memory} = 2 \times n_{\text{layers}} \times n_{\text{kv}} \times d_{\text{head}} \times L_{\text{seq}} \times \text{bytes}
```

키와 값(2) 모두를 층마다, 토큰마다 저장합니다. GQA는 키·값 헤드 수(n_kv)를 줄여 이 메모리를 아낍니다.

**⑤ 전문가 혼합(MoE)**

```math
\mathbf{y} = \sum_{i \in \mathrm{TopK}(g(\mathbf{x}))} g_i(\mathbf{x})\, E_i(\mathbf{x})
```

라우터 g가 토큰마다 점수가 높은 전문가 K개만 골라 계산합니다. 전체 파라미터는 크지만 토큰당 계산량은 작습니다.

## 핵심 논문과 자료

- **Hendrycks & Gimpel (2016)**. [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415). *arXiv*. — GELU 활성화 함수
- **Shazeer et al. (2017)**. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538). *ICLR 2017*. — 희소 전문가 혼합(MoE) 층
- **Shazeer (2019)**. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150). *arXiv*. — 멀티쿼리 어텐션(MQA)으로 KV 캐시 축소
- **Zhang & Sennrich (2019)**. [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). *NeurIPS 2019*. — RMSNorm. 평균 빼기를 생략한 가벼운 정규화
- **Shazeer (2020)**. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). *arXiv*. — SwiGLU 피드포워드
- **Xiong et al. (2020)**. [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). *ICML 2020*. — Pre-LN이 학습을 안정시키는 이유 분석
- **Fedus, Zoph & Shazeer (2021)**. [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961). *JMLR 2022*. — 토큰마다 전문가 하나만 고르는 단순한 MoE
- **Su et al. (2021)**. [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). *Neurocomputing 2024*. — RoPE. 회전으로 상대 위치를 표현
- **Dao, Fu, Ermon, Rudra & Ré (2022)**. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). *NeurIPS 2022*. — 메모리 이동을 줄여 어텐션을 빠르게
- **Ainslie et al. (2023)**. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). *EMNLP 2023*. — 그룹쿼리 어텐션(GQA)
- **Touvron et al. (2023)**. [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971). *arXiv*. — 현대 공개 LLM 구조의 표준이 된 LLaMA
- **Jiang et al. (2024)**. [Mixtral of Experts](https://arxiv.org/abs/2401.04088). *arXiv*. — 공개 MoE LLM

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_modern_llm.ipynb](01_build_modern_llm.ipynb) | 만들기 | **미니 GPT를 현대식으로 업그레이드하기** — 기준 모델: 2.8의 미니 GPT / RMSNorm과 Pre-LN 적용 / RoPE 구현과 적용 / SwiGLU 적용 / GQA와 KV 캐시 구현, 생성 속도 측정 / 작은 MoE 층 구현 / 부품별 학습 곡선 비교 |
| [02_use_model_configs.ipynb](02_use_model_configs.ipynb) | 가져다 쓰기 | **공개 LLM 설정 파일 읽기** — 여러 공개 모델의 config 불러오기 / 층 수, 헤드 수, KV 헤드 수, 어휘 크기 비교 / 파라미터 수와 KV 캐시 메모리 직접 계산하기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 1886년 자동차와 오늘의 자동차
- 2017년 블록과 현대 LLM 블록 비교도
- RoPE: 위치마다 각도만큼 회전하는 벡터
- 생성하며 쌓여 가는 KV 캐시
- MHA, GQA, MQA의 헤드 공유 비교
- MoE 라우터가 전문가를 고르는 그림

## 새로 나오는 용어

RMSNorm(Root Mean Square Normalization) · Pre-LN(Pre-Layer Normalization) · RoPE(Rotary Position Embedding) · SwiGLU(Swish-Gated Linear Unit) · KV 캐시(Key-Value Cache) · 그룹쿼리 어텐션(Grouped-Query Attention, GQA) · FlashAttention(FlashAttention) · 전문가 혼합(Mixture of Experts, MoE) · 문맥 길이(Context Length)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

구조는 완성됐습니다. 그런데 사전학습만 한 모델에게 질문을 하면 답 대신 엉뚱한 글을 이어 씁니다. 어떻게 해야 '말이 통하는' 어시스턴트가 될까요?

→ 다음: [2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](../ch10-instruction-tuning-and-alignment/README.md)
