# 2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [3부 생성](../README.md) › 2.11  
> 이전: [2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](../ch10-instruction-tuning-and-alignment/README.md) · 다음: [2.12 그림을 그리는 트랜스포머 — 확산 모델과 DiT](../ch12-image-generation/README.md)

**한 줄 요약** — 수십억 개 파라미터를 다 고치지 않고 작은 행렬 두 개만 학습하는 LoRA, 모델 크기를 줄이는 양자화, 그리고 모델이 모르는 지식을 검색해서 넣어 주는 RAG로 'LLM을 내 문제에 맞춰 쓰는 법'을 배웁니다.

**비유로 먼저 보기** — LoRA는 두꺼운 교과서를 새로 쓰는 대신 얇은 포스트잇 메모를 붙이는 것입니다. RAG는 시험에서 오픈북을 허용하는 것입니다. 모든 것을 외우게 하는 대신, 필요한 페이지를 찾아보고 답하게 합니다.

**1막과의 연결** — 행렬 곱(1.3), 임베딩과 코사인 유사도(1.4), 대조 학습(2.4), 미니 GPT(2.8)

## 이 장에서 던지는 질문

- 70억 개 파라미터 모델을 미세조정하려면 GPU 메모리가 얼마나 필요할까요?
- 큰 행렬의 '변화량'도 꼭 큰 행렬이어야 할까요?
- 학습이 끝난 뒤에 생긴 일이나 회사 내부 문서는 모델에게 어떻게 알려 줄까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 전체 미세조정에 드는 메모리를 파라미터·기울기·옵티마이저 상태로 나눠 계산할 수 있습니다.
- 저랭크 분해의 직관과 LoRA 수식을 설명하고 LoRA 층을 직접 구현할 수 있습니다.
- 양자화(8비트, 4비트)의 기초와 QLoRA를 설명할 수 있습니다.
- 문장 임베딩과 벡터 검색으로 RAG 파이프라인을 만들 수 있습니다.
- 프롬프트, RAG, 미세조정 중 무엇을 언제 쓸지 판단할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../ch08-gpt/README.md), [2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](../ch10-instruction-tuning-and-alignment/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 행렬의 랭크와 저랭크 분해, 부동소수점과 수의 표현, 내적과 코사인 유사도

## 이야기 흐름

1. 미세조정은 왜 비쌀까: 파라미터·기울기·옵티마이저 상태의 메모리 계산
2. 파라미터 효율적 미세조정(PEFT)의 계보: 어댑터, 프롬프트 튜닝, LoRA
3. LoRA: 변화량을 작은 행렬 두 개의 곱으로
4. 양자화: 32비트 → 16비트 → 8비트 → 4비트
5. QLoRA: 4비트 모델 위에서 LoRA 학습하기
6. RAG: 검색해서 넣어 주기
7. 문장 임베딩과 벡터 검색(1.4 임베딩과 2.4 대조 학습의 응용)
8. 문서 쪼개기(청크), 검색, 프롬프트 구성, 평가
9. 프롬프트 vs RAG vs 미세조정: 언제 무엇을 쓸까

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 학습에 필요한 메모리(혼합 정밀도 + Adam)**

```math
\underbrace{2\Phi}_{\text{weights (fp16)}} + \underbrace{2\Phi}_{\text{grads (fp16)}} + \underbrace{12\Phi}_{\text{Adam states (fp32)}} = 16\Phi \;\text{bytes}
```

파라미터가 Φ개면 활성값을 빼고도 약 16Φ 바이트가 듭니다. 70억 개면 약 112GB입니다.

**② LoRA**

```math
\mathbf{h} = W_0\mathbf{x} + \Delta W\mathbf{x} = W_0\mathbf{x} + \frac{\alpha}{r}BA\mathbf{x}, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k)
```

원래 가중치 W_0은 얼려 두고, 변화량만 얇은 행렬 두 개(B, A)의 곱으로 학습합니다.

**③ 파라미터 수 비교**

```math
d = k = 4096,\; r = 8: \quad dk = 16{,}777{,}216 \quad \text{vs} \quad r(d + k) = 65{,}536
```

행렬 하나당 학습할 파라미터가 약 256분의 1로 줄어듭니다.

**④ absmax 양자화(8비트)**

```math
x_q = \mathrm{round}\left(\frac{127}{\max_i |x_i|} \cdot x\right)
```

가장 큰 절댓값을 127에 맞춰 눈금을 정하고, 모든 값을 가장 가까운 정수 눈금으로 반올림합니다.

**⑤ RAG**

```math
\text{sim}(q, d) = \frac{E(q) \cdot E(d)}{\lVert E(q) \rVert\, \lVert E(d) \rVert}, \qquad P(y \mid x) \approx P\big(y \mid x, d_1, \dots, d_k\big)
```

질문과 가장 비슷한 문서 k개를 찾아 질문과 함께 모델에 넣고 답을 생성합니다.

## 핵심 논문과 자료

- **Houlsby et al. (2019)**. [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751). *ICML 2019*. — 어댑터. 작은 모듈만 끼워 학습
- **Rajbhandari, Rasley, Ruwase & He (2019)**. [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054). *SC 2020*. — 학습 메모리 구성(파라미터·기울기·옵티마이저 상태) 분석
- **Reimers & Gurevych (2019)**. [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084). *EMNLP 2019*. — 문장 임베딩으로 빠른 의미 검색
- **Aghajanyan, Zettlemoyer & Gupta (2020)**. [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255). *ACL 2021*. — 미세조정에 필요한 변화는 생각보다 저차원이라는 관찰
- **Karpukhin et al. (2020)**. [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906). *EMNLP 2020*. — DPR. 밀집 벡터 검색
- **Lewis et al. (2020)**. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). *NeurIPS 2020*. — RAG. 검색 결과를 넣어 생성
- **Hu et al. (2021)**. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. — LoRA. 가중치 변화량을 저랭크 행렬 두 개로 학습
- **Lester, Al-Rfou & Constant (2021)**. [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691). *EMNLP 2021*. — 프롬프트 튜닝
- **Dettmers, Lewis, Belkada & Zettlemoyer (2022)**. [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339). *NeurIPS 2022*. — 대형 모델의 8비트 양자화
- **Dettmers, Pagnoni, Holtzman & Zettlemoyer (2023)**. [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314). *NeurIPS 2023*. — 4비트 양자화 모델 위에서 LoRA 학습

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_lora.ipynb](01_build_lora.ipynb) | 만들기 | **LoRA와 양자화 직접 구현하기** — 미세조정 메모리 직접 계산해 보기 / LoRA 층 구현 / 2.8 미니 GPT에 LoRA를 붙여 전체 미세조정과 비교 / absmax 양자화 구현과 오차 측정 |
| [02_use_peft_and_rag.ipynb](02_use_peft_and_rag.ipynb) | 가져다 쓰기 | **PEFT 미세조정과 RAG 만들기** — PEFT로 공개 소형 LLM에 LoRA 미세조정 / 한국어 문서로 문장 임베딩 인덱스 만들기 / 검색 → 프롬프트 구성 → 생성으로 RAG 파이프라인 완성 / RAG 전후 답변 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 두꺼운 교과서와 포스트잇
- 학습 메모리 막대: 파라미터, 기울기, 옵티마이저 상태
- ΔW = B × A를 직사각형으로 그린 그림
- 양자화 눈금
- RAG 흐름도: 질문 → 검색 → 프롬프트 → 답

## 새로 나오는 용어

파라미터 효율적 미세조정(Parameter-Efficient Fine-Tuning, PEFT) · 어댑터(Adapter) · LoRA(Low-Rank Adaptation) · 랭크(Rank) · 양자화(Quantization) · 혼합 정밀도(Mixed Precision) · QLoRA(Quantized LoRA) · 검색 증강 생성(Retrieval-Augmented Generation, RAG) · 문장 임베딩(Sentence Embedding) · 벡터 데이터베이스(Vector Database) · 청크(Chunk)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

지금까지 '생성'은 글과 소리였습니다. 이제 트랜스포머가 그림을 그리는 법을 배웁니다.

→ 다음: [2.12 그림을 그리는 트랜스포머 — 확산 모델과 DiT](../ch12-image-generation/README.md)
