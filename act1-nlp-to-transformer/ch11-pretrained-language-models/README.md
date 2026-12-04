# 1.11 사전학습의 시대 — ELMo, GPT, BERT

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.11  
> 이전: [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../ch10-transformer/README.md) · 다음: [2.0 프롤로그 — 모든 것은 토큰이다](../../act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md)

**한 줄 요약** — 많은 글로 언어를 먼저 배우고(사전학습) 과제에 맞게 조금 고쳐 쓰는(미세조정) 방식을 배웁니다. ELMo, GPT, BERT, T5를 비교하고, 사전학습된 BERT로 1막 관통 과제를 마무리합니다.

**비유로 먼저 보기** — 사전학습은 '교양 교육', 미세조정은 '직무 교육'입니다. 책을 많이 읽어 둔 신입은 어떤 업무를 맡아도 금방 익힙니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 사전학습 언어 모델(ELMo, GPT, BERT) |
| 풀어낸 문제 | 레이블 없는 대량의 글로 언어를 먼저 배워 적은 데이터로도 여러 과제를 잘 풀고, 같은 단어라도 문맥에 따라 다른 벡터를 준다 |
| 남긴 문제 | (2막으로) 토큰이라면 글자가 아니어도 되지 않을까? 다음 토큰 예측을 끝까지 키우면 무엇이 될까? |

## 이 장에서 던지는 질문

- 과제마다 처음부터 학습하는 것은 왜 낭비일까요?
- 정답(레이블)이 없는 글만으로 무엇을 배울 수 있을까요?
- 같은 '배'라도 문장마다 다른 벡터를 줄 수 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 전이 학습, 사전학습, 미세조정의 개념을 설명할 수 있습니다.
- ELMo가 문맥 임베딩으로 뜻이 여럿인 단어(동음이의어, 다의어) 문제를 어떻게 풀었는지 설명할 수 있습니다.
- 다음 토큰 예측(GPT)과 빈칸 채우기(BERT)라는 두 자기지도 학습 목표를 비교할 수 있습니다.
- 인코더 전용, 디코더 전용, 인코더-디코더 모델의 차이와 쓰임새를 설명할 수 있습니다.
- 미니 BERT를 사전학습하고, 사전학습된 BERT를 미세조정할 수 있습니다.
- 관통 과제 3회차: 1.3, 1.6과 성능을 비교해 1막의 발전을 숫자로 확인할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../ch10-transformer/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 확률과 조건부 확률, 엔트로피와 교차 엔트로피

## 이야기 흐름

1. 컴퓨터 비전의 교훈: ImageNet 사전학습과 전이 학습
2. ELMo(2018): 문맥에 따라 바뀌는 단어 벡터
3. ULMFiT(2018): 언어 모델 미세조정의 레시피
4. GPT(2018): 트랜스포머 디코더 + 다음 토큰 예측
5. BERT(2018): 트랜스포머 인코더 + 마스크 언어 모델링 + 다음 문장 예측
6. [CLS] 토큰과 과제별 헤드: 분류, 개체명 인식, 질의응답
7. T5(2019): 모든 과제를 '텍스트 → 텍스트'로
8. 한국어 사전학습 모델과 벤치마크(KLUE)
9. 실전: 미니 BERT 사전학습 → 사전학습 BERT 미세조정 (관통 과제 3회차)
10. 1막 정리: 70년 계보를 한 장의 그림으로

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 인과 언어 모델링(GPT)**

```math
L_{\text{CLM}} = -\sum_{t} \log P(x_t \mid x_{<t})
```

왼쪽 문맥만 보고 다음 토큰을 맞힙니다. 1.1의 언어 모델과 같은 목표입니다.

**② 마스크 언어 모델링(BERT)**

```math
L_{\text{MLM}} = -\sum_{i \in \mathcal{M}} \log P(x_i \mid \mathbf{x}_{\setminus \mathcal{M}})
```

토큰의 15%를 골라(그중 80%는 [MASK], 10%는 무작위 토큰, 10%는 그대로) 양쪽 문맥으로 원래 토큰을 맞힙니다.

**③ 미세조정 분류 헤드**

```math
\hat{\mathbf{y}} = \mathrm{softmax}(W\mathbf{h}_{\texttt{[CLS]}} + \mathbf{b})
```

문장 맨 앞 [CLS] 토큰의 마지막 층 벡터를 문장 전체의 요약으로 보고, 그 위에 작은 분류기 하나만 얹습니다.

## 핵심 논문과 자료

- **Devlin, Chang, Lee & Toutanova (2018)**. [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805). *NAACL 2019*. — BERT. 마스크 언어 모델로 양방향 문맥을 학습
- **Howard & Ruder (2018)**. [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146). *ACL 2018*. — ULMFiT. 언어 모델 사전학습 후 미세조정 레시피
- **Peters et al. (2018)**. [Deep Contextualized Word Representations](https://arxiv.org/abs/1802.05365). *NAACL 2018*. — ELMo. 문맥에 따라 달라지는 단어 벡터
- **Radford, Narasimhan, Salimans & Sutskever (2018)**. Improving Language Understanding by Generative Pre-Training. *OpenAI 기술 보고서*. — GPT-1. 트랜스포머 디코더 사전학습 + 미세조정
- **Liu et al. (2019)**. [RoBERTa: A Robustly Optimized BERT Pretraining Approach](https://arxiv.org/abs/1907.11692). *arXiv*. — BERT를 더 오래, 더 많은 데이터로 제대로 학습
- **Raffel et al. (2019)**. [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683). *JMLR 2020*. — T5. 모든 과제를 '텍스트 → 텍스트'로 통일
- **Park et al. (2021)**. [KLUE: Korean Language Understanding Evaluation](https://arxiv.org/abs/2105.09680). *NeurIPS 2021 Datasets and Benchmarks*. — 한국어 자연어 이해 벤치마크

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_mini_bert.ipynb](01_build_mini_bert.ipynb) | 만들기 | **미니 BERT 사전학습하기** — 1.10 인코더로 미니 BERT 만들기 / 마스킹 규칙(15%, 80/10/10) 구현 / 작은 한국어 말뭉치로 MLM 사전학습 / 빈칸 채우기 결과 확인 |
| [02_use_bert_finetuning.ipynb](02_use_bert_finetuning.ipynb) | 가져다 쓰기 | **사전학습 BERT 미세조정 (관통 과제 3회차)** — 사전학습 한국어 BERT(예: klue/bert-base) 불러오기 / NSMC 감성 분류 미세조정 / 1.3, 1.6 결과와 비교 / 문맥 임베딩 확인: 문장마다 달라지는 '배'의 벡터 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 교양 교육 → 직무 교육의 2단계 그림
- GPT(한 방향)와 BERT(양방향)가 문맥을 보는 방식 비교
- MLM 빈칸 채우기 예시
- 인코더 전용·디코더 전용·인코더-디코더 가계도
- 1막 전체 계보 한 장 요약

## 새로 나오는 용어

전이 학습(Transfer Learning) · 사전학습(Pre-training) · 미세조정(Fine-tuning) · 자기지도 학습(Self-supervised Learning) · 레이블(Label) · 문맥 임베딩(Contextual Embedding) · 인과 언어 모델링(Causal Language Modeling) · 마스크 언어 모델링(Masked Language Modeling, MLM) · 다음 문장 예측(Next Sentence Prediction, NSP) · [CLS] 토큰(Classification Token) · 과제 헤드(Task Head) · 인코더 전용(Encoder-only) · 디코더 전용(Decoder-only) · 벤치마크(Benchmark)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

트랜스포머는 '토큰의 나열'이라면 무엇이든 처리할 수 있습니다. 토큰이 단어가 아니라 이미지 조각, 소리 조각이라면 어떨까요? 그리고 다음 토큰 예측을 극한까지 키우면 무엇이 탄생할까요? 2막에서 이어집니다.

→ 다음: [2.0 프롤로그 — 모든 것은 토큰이다](../../act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md)
