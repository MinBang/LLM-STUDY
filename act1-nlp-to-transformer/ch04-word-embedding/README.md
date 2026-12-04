# 1.4 단어의 뜻을 벡터로 — 단어 임베딩

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.4  
> 이전: [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../ch03-neural-network-basics/README.md) · 다음: [1.5 순서를 기억하는 신경망 — RNN](../ch05-rnn/README.md)

**한 줄 요약** — "단어의 뜻은 그 단어의 이웃이 정한다"는 분포 가설에서 출발해, 신경망 언어 모델(NNLM)과 Word2Vec으로 단어를 의미 있는 벡터로 바꾸는 방법을 배웁니다.

**비유로 먼저 보기** — 단어 임베딩은 '단어의 지도'입니다. 뜻이 비슷한 단어는 가까운 동네에 모여 살고, '왕 → 여왕'으로 가는 길과 '남자 → 여자'로 가는 길의 방향이 비슷합니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 신경망 언어 모델(NNLM), Word2Vec |
| 풀어낸 문제 | 비슷한 단어를 비슷한 벡터로 표현해, 처음 보는 조합에도 일반화한다(희소성 완화) |
| 남긴 문제 | 단어 순서와 문맥을 모르고, 뜻이 여럿인 단어도 벡터가 하나뿐이다 |

## 이 장에서 던지는 질문

- 사전을 보지 않고도 단어의 뜻을 알 수 있을까요? (모르는 단어를 앞뒤 문맥으로 짐작하는 우리처럼)
- 수만 차원의 원-핫 벡터를 수백 차원의 '촘촘한' 벡터로 줄이면 무엇이 좋아질까요?
- '왕 - 남자 + 여자 ≈ 여왕' 같은 계산은 왜 가능할까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 분포 가설과 분산 표현의 뜻을 설명할 수 있습니다.
- NNLM이 n-gram의 희소성 문제를 어떻게 풀었는지 설명할 수 있습니다.
- 임베딩 층이 '원-핫 벡터 × 행렬 = 표에서 한 줄 꺼내기'임을 이해합니다.
- Skip-gram과 네거티브 샘플링을 직접 구현하고 학습할 수 있습니다.
- 사전학습된 임베딩으로 유사어와 유추를 실험하고, 다의어 문제 같은 한계를 확인할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../ch02-text-to-numbers/README.md), [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../ch03-neural-network-basics/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 내적과 코사인 유사도, 행렬과 행렬 곱, 고차원 공간의 직관, 시그모이드·tanh·소프트맥스

## 이야기 흐름

1. 분포 가설: "You shall know a word by the company it keeps"(Firth, 1957)
2. 희소 표현과 밀집 표현(분산 표현)
3. NNLM(2003): 신경망으로 만든 첫 언어 모델과 임베딩의 탄생
4. 임베딩 층의 정체: 원-핫 벡터와 행렬 곱 = 표에서 한 줄 꺼내기
5. Word2Vec(2013): CBOW와 Skip-gram
6. 네거티브 샘플링: 수만 개 중 정답 고르기를 '진짜 이웃인가, 아닌가' 맞히기로 바꾸기
7. GloVe: 말뭉치 전체의 동시 등장 통계 활용
8. FastText: 글자 조각으로 처음 보는 단어도 표현
9. 임베딩 공간 탐험: 유사도, 유추, 2차원 시각화
10. 한계: '배'(먹는 배, 타는 배, 몸의 배)도 벡터는 하나 — 정적 임베딩의 문제, 그리고 데이터에 스며든 사회적 편향

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 임베딩 조회**

```math
\mathbf{e}_w = \mathbf{x}_w^{\top} E = E[w,:], \qquad E \in \mathbb{R}^{|V| \times d}
```

원-핫 벡터에 임베딩 행렬을 곱하면 결국 w번째 행 하나를 꺼내는 것과 같습니다. 그래서 실제 구현은 곱셈 대신 '표 조회'를 합니다.

**② Skip-gram의 목표**

```math
\max \frac{1}{T}\sum_{t=1}^{T} \sum_{-c \le j \le c,\, j \neq 0} \log P(w_{t+j} \mid w_t), \qquad P(o \mid c) = \frac{\exp(\mathbf{u}_o^{\top}\mathbf{v}_c)}{\sum_{w \in V}\exp(\mathbf{u}_w^{\top}\mathbf{v}_c)}
```

가운데 단어로 주변 단어를 맞히도록 학습합니다. 분모가 어휘집 전체를 도는 합이라 계산이 매우 비쌉니다.

**③ 네거티브 샘플링**

```math
\log \sigma(\mathbf{u}_o^{\top}\mathbf{v}_c) + \sum_{k=1}^{K} \mathbb{E}_{w_k \sim P_n(w)}\left[\log \sigma(-\mathbf{u}_{w_k}^{\top}\mathbf{v}_c)\right]
```

진짜 이웃 쌍은 점수를 높이고, 무작위로 뽑은 가짜 쌍 K개는 점수를 낮춥니다. 어휘집 전체 대신 K+1개만 계산합니다.

**④ 가짜 단어를 뽑는 분포**

```math
P_n(w) \propto U(w)^{3/4}
```

단어 빈도에 3/4 제곱을 해서, 자주 나오는 단어는 조금 덜 뽑고 드문 단어는 조금 더 뽑습니다.

## 핵심 논문과 자료

- **Harris (1954)**. Distributional Structure. *Word*. — 분포 가설: 비슷한 문맥에 나오는 단어는 뜻도 비슷하다
- **Firth (1957)**. A Synopsis of Linguistic Theory, 1930–1955. *Studies in Linguistic Analysis*. — "You shall know a word by the company it keeps"
- **Bengio, Ducharme, Vincent & Jauvin (2003)**. A Neural Probabilistic Language Model. *JMLR*. — 신경망 언어 모델(NNLM). 단어 임베딩으로 n-gram의 희소성 문제를 돌파
- **Mikolov, Chen, Corrado & Dean (2013)**. [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781). *ICLR 2013 Workshop*. — Word2Vec(CBOW, Skip-gram). 빠르고 좋은 단어 벡터
- **Mikolov, Sutskever, Chen, Corrado & Dean (2013)**. [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546). *NeurIPS 2013*. — 네거티브 샘플링과 구(phrase) 임베딩
- **Pennington, Socher & Manning (2014)**. GloVe: Global Vectors for Word Representation. *EMNLP 2014*. — 전체 말뭉치의 동시 등장 통계를 직접 활용한 임베딩
- **Bojanowski, Grave, Joulin & Mikolov (2016)**. [Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606). *TACL 2017*. — FastText. 글자 n-gram으로 처음 보는 단어도 표현
- **Bolukbasi, Chang, Zou, Saligrama & Kalai (2016)**. [Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings](https://arxiv.org/abs/1607.06520). *NeurIPS 2016*. — 단어 임베딩에 스며든 사회적 편향을 드러냄

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_word2vec.ipynb](01_build_word2vec.ipynb) | 만들기 | **Word2Vec(Skip-gram) 직접 만들기** — 말뭉치 준비와 (중심 단어, 주변 단어) 쌍 만들기 / 임베딩 층 = 표 조회 확인하기 / Skip-gram + 네거티브 샘플링 모델 구현 / 한국어 말뭉치로 학습 / 유사어 찾기와 2차원 시각화 |
| [02_use_pretrained_embeddings.ipynb](02_use_pretrained_embeddings.ipynb) | 가져다 쓰기 | **사전학습 단어 벡터 탐험하기** — 사전학습된 한국어 단어 벡터 불러오기 / 유사어와 유추(왕 - 남자 + 여자) 실험 / 다의어 '배'의 벡터가 하나뿐인 문제 확인 / 임베딩 속 사회적 편향 살펴보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 단어의 지도: 2차원으로 펼친 단어 임베딩 산점도
- 희소 벡터(원-핫)와 밀집 벡터 비교
- 임베딩 = 표에서 한 줄 꺼내기
- Skip-gram의 문맥 창이 문장 위를 미끄러지는 모습
- 왕-여왕-남자-여자 평행사변형

## 새로 나오는 용어

분포 가설(Distributional Hypothesis) · 분산 표현(Distributed Representation) · 희소 벡터(Sparse Vector) · 밀집 벡터(Dense Vector) · 임베딩(Embedding) · 임베딩 층(Embedding Layer) · Word2Vec(Word2Vec) · CBOW(Continuous Bag of Words) · Skip-gram(Skip-gram) · 문맥 창(Context Window) · 네거티브 샘플링(Negative Sampling) · 정적 임베딩(Static Embedding) · 다의어(Polysemy)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

단어 하나하나는 벡터가 되었지만, 문장의 뜻은 단어의 '순서'에 따라 달라집니다('개가 사람을 물었다'와 '사람이 개를 물었다'). 순서를 읽는 신경망이 필요합니다.

→ 다음: [1.5 순서를 기억하는 신경망 — RNN](../ch05-rnn/README.md)
