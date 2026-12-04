# 2.8 다음 토큰을 맞혀라 — GPT와 언어 생성

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [3부 생성](../README.md) › 2.8  
> 이전: [2.7 말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](../../part2-speech/ch07-speech-synthesis/README.md) · 다음: [2.9 오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](../ch09-modern-llm-architecture/README.md)

**한 줄 요약** — 트랜스포머 디코더 하나로 '다음 토큰 맞히기'만 끝없이 연습한 GPT를 밑바닥부터 만들어 한국어 글을 생성해 보고, 모델을 키울수록 나타나는 놀라운 능력(퓨샷 학습)과 생성 전략을 배웁니다.

**비유로 먼저 보기** — GPT는 엄청나게 많은 글을 읽은 '이어 쓰기 장인'입니다. 앞 문장만 주면 그럴듯하게 이어 씁니다. 디코딩 전략은 장인의 성격과 같습니다. 늘 가장 무난한 단어만 고르면 지루해지고(그리디), 주사위를 너무 자유롭게 굴리면 횡설수설합니다(높은 온도).

**1막과의 연결** — 언어 모델(1.1), 인과 마스크(1.9), 디코더 블록(1.10), GPT-1(1.11)

## 이 장에서 던지는 질문

- 다음 단어 맞히기만 연습했는데 어떻게 번역, 요약, 질의응답까지 할까요?
- 모델을 10배 키우면 성능은 어떻게 변할까요?
- 같은 모델이 어떤 때는 창의적으로, 어떤 때는 정확하게 쓰게 하려면 어떻게 해야 할까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 디코더 전용 트랜스포머와 인과 마스크의 역할을 설명할 수 있습니다.
- GPT-1 → GPT-2 → GPT-3의 변화(미세조정 → 제로샷 → 퓨샷)를 설명할 수 있습니다.
- 스케일링 법칙과 컴퓨트 최적(친칠라)의 뜻을 설명할 수 있습니다.
- 그리디, 빔 서치, 온도, top-k, top-p 디코딩을 구현하고 비교할 수 있습니다.
- 미니 GPT를 직접 만들어 한국어 텍스트로 학습시키고 글을 생성할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../../../act1-nlp-to-transformer/ch10-transformer/README.md), [1.11 사전학습의 시대 — ELMo, GPT, BERT](../../../act1-nlp-to-transformer/ch11-pretrained-language-models/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 확률 분포와 샘플링, 시그모이드·tanh·소프트맥스, 지수와 로그

## 이야기 흐름

1. 1.1의 귀환: 결국 모든 것은 언어 모델
2. 디코더 전용 트랜스포머: 인과 마스크 하나면 충분하다
3. GPT-1(2018): 사전학습 + 미세조정
4. GPT-2(2019): 미세조정 없이 — 제로샷
5. GPT-3(2020): 예시 몇 개만으로 — 퓨샷과 문맥 내 학습
6. 스케일링 법칙(2020)과 친칠라(2022): 모델 크기와 데이터의 균형
7. 디코딩 전략: 그리디, 빔 서치, 온도, top-k, top-p
8. 실전: 미니 GPT로 한국어 글 생성

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 학습 목표: 다음 토큰 예측**

```math
L = -\sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})
```

1.1의 n-gram과 목표는 같습니다. 다른 점은 '앞 몇 단어'가 아니라 앞의 모든 토큰을 트랜스포머로 본다는 것입니다.

**② 온도를 적용한 소프트맥스**

```math
p_i = \frac{\exp(z_i / T)}{\sum_{j}\exp(z_j / T)}
```

T < 1이면 1등 후보에 확률이 몰리고(보수적), T > 1이면 고르게 퍼집니다(창의적, 위험).

**③ top-p(뉴클리어스) 샘플링**

```math
V^{(p)} = \text{smallest } V' \subseteq V \;\text{ s.t. }\; \sum_{x \in V'} P(x \mid x_{<t}) \ge p
```

확률이 높은 순으로 누적 합이 p를 넘을 때까지만 후보로 남기고 그 안에서 뽑습니다.

**④ 스케일링 법칙과 학습 계산량**

```math
L(N) \approx \left(\frac{N_c}{N}\right)^{\alpha_N}\; (\alpha_N \approx 0.076), \qquad C \approx 6ND
```

파라미터 수 N이 커질수록 손실이 꾸준히 줄고, 학습 계산량 C는 대략 '6 × 파라미터 수 × 학습 토큰 수'입니다.

**⑤ 친칠라: 컴퓨트 최적**

```math
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}, \qquad D_{\text{opt}} \approx 20N
```

같은 계산량이라면 모델만 키우기보다 학습 토큰 수(D)를 파라미터 수의 약 20배로 맞추는 편이 낫다는 결과입니다.

## 핵심 논문과 자료

- **Fan, Lewis & Dauphin (2018)**. [Hierarchical Neural Story Generation](https://arxiv.org/abs/1805.04833). *ACL 2018*. — top-k 샘플링 사용
- **Radford, Narasimhan, Salimans & Sutskever (2018)**. Improving Language Understanding by Generative Pre-Training. *OpenAI 기술 보고서*. — GPT-1. 트랜스포머 디코더 사전학습 + 미세조정
- **Holtzman, Buys, Du, Forbes & Choi (2019)**. [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). *ICLR 2020*. — top-p(뉴클리어스) 샘플링
- **Radford, Wu, Child, Luan, Amodei & Sutskever (2019)**. Language Models are Unsupervised Multitask Learners. *OpenAI 기술 보고서*. — GPT-2. 미세조정 없이 여러 과제를 푸는 제로샷 능력
- **Brown et al. (2020)**. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165). *NeurIPS 2020*. — GPT-3. 1,750억 파라미터와 문맥 내 학습(퓨샷)
- **Kaplan et al. (2020)**. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361). *arXiv*. — 모델·데이터·계산량과 손실 사이의 거듭제곱 법칙
- **Hoffmann et al. (2022)**. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). *NeurIPS 2022*. — 친칠라. 같은 계산량이면 모델보다 데이터를 늘려라
- Karpathy, nanoGPT (GitHub 저장소)

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_mini_gpt.ipynb](01_build_mini_gpt.ipynb) | 만들기 | **미니 GPT 직접 만들기** — 한국어 말뭉치 준비와 토크나이저(1.2 BPE 재사용) / 1.10 디코더 블록으로 미니 GPT 조립(GPT-1처럼 Post-LN으로 시작) / 학습 루프와 손실 곡선 / 그리디, 온도, top-k, top-p 디코딩 직접 구현 / 생성 결과 비교 |
| [02_use_pretrained_llm.ipynb](02_use_pretrained_llm.ipynb) | 가져다 쓰기 | **공개 LLM으로 생성 실험하기** — 공개 소형 LLM 불러오기 / 제로샷과 퓨샷 프롬프트 비교 / 온도와 top-p에 따른 생성 결과 비교 / 토큰별 확률 들여다보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 이어 쓰기 장인
- 인과 마스크 삼각형과 다음 토큰 예측
- GPT-1·2·3의 크기 비교(1.17억 → 15억 → 1,750억)
- 스케일링 법칙 로그-로그 그래프
- 온도별 확률 분포 막대그래프
- top-k와 top-p의 후보 선택 비교

## 새로 나오는 용어

디코더 전용(Decoder-only) · 자기회귀(Autoregressive) · 제로샷(Zero-shot) · 퓨샷(Few-shot) · 문맥 내 학습(In-Context Learning) · 파라미터(Parameter) · 스케일링 법칙(Scaling Law) · 컴퓨트 최적(Compute-Optimal) · 디코딩 전략(Decoding Strategy) · 온도(Temperature) · top-k 샘플링(Top-k Sampling) · top-p 샘플링(Top-p (Nucleus) Sampling)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

2017년의 트랜스포머와 오늘날의 LLM은 뼈대가 같지만, 부품은 꽤 많이 달라졌습니다. 무엇이 왜 바뀌었을까요?

→ 다음: [2.9 오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](../ch09-modern-llm-architecture/README.md)
