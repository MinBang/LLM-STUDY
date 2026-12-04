# 1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.10  
> 이전: [1.9 스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](../ch09-self-attention/README.md) · 다음: [1.11 사전학습의 시대 — ELMo, GPT, BERT](../ch11-pretrained-language-models/README.md)

**한 줄 요약** — 위치 인코딩, 피드포워드 신경망, 잔차 연결, 층 정규화를 더해 'Attention Is All You Need'의 트랜스포머를 밑바닥부터 조립하고, 직접 번역 모델을 학습합니다.

**비유로 먼저 보기** — 트랜스포머는 똑같은 구조의 층을 여러 번 쌓은 건물입니다. 층마다 회의실(셀프 어텐션)과 개인 작업실(피드포워드)이 있고, 엘리베이터(잔차 연결)가 원래 정보를 층을 건너뛰어 그대로 실어 나릅니다. 각 층 입구의 정리 담당(층 정규화)은 숫자들의 크기를 고르게 맞춰 줍니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 트랜스포머 |
| 풀어낸 문제 | 순환을 완전히 없애 병렬로 학습하고, 위치 인코딩·잔차 연결·층 정규화로 깊게 쌓아도 안정적으로 학습한다 |
| 남긴 문제 | 과제마다 데이터를 모아 처음부터 학습하기엔 비싸다. 문장 길이의 제곱으로 늘어나는 계산량도 숙제로 남는다 |

## 이 장에서 던지는 질문

- 어텐션만으로 단어의 순서를 어떻게 알게 할까요?
- 층을 깊이 쌓아도 학습이 무너지지 않게 하려면 무엇이 필요할까요?
- 인코더와 디코더는 서로 어떻게 정보를 주고받을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 사인·코사인 위치 인코딩의 원리를 설명하고 시각화할 수 있습니다.
- 잔차 연결과 층 정규화의 역할, Post-LN과 Pre-LN의 차이를 설명할 수 있습니다.
- 인코더 블록과 디코더 블록(마스크드 셀프 어텐션, 크로스 어텐션)을 구현할 수 있습니다.
- 학습률 워밍업, 레이블 스무딩 같은 학습 기법을 적용할 수 있습니다.
- 트랜스포머를 밑바닥부터 구현해 번역을 학습하고, 1.8의 결과와 비교할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.9 스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](../ch09-self-attention/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 삼각함수와 주기, 기댓값과 분산, 행렬과 행렬 곱

## 이야기 흐름

1. 큰 그림: 논문의 그림 1 한 장 뜯어보기
2. 입력: 토큰 임베딩 + 위치 인코딩
3. 위치 인코딩: 사인과 코사인으로 만든 '위치 바코드'
4. 인코더 블록: 멀티헤드 셀프 어텐션 → 피드포워드 신경망
5. 잔차 연결(ResNet에서 온 아이디어)과 층 정규화
6. 디코더 블록: 마스크드 셀프 어텐션과 크로스 어텐션
7. 출력: 선형 층 + 소프트맥스, 임베딩 가중치 공유
8. 학습 기법: 워밍업 스케줄, 레이블 스무딩, 드롭아웃
9. 실전: 밑바닥 트랜스포머로 번역 학습(1.7, 1.8과 같은 데이터)
10. 트랜스포머의 세 갈래: 인코더 전용(BERT), 디코더 전용(GPT), 인코더-디코더(T5) — 1.11 예고

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 사인·코사인 위치 인코딩**

```math
PE_{(pos,\,2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
```

차원마다 주기가 다른 사인파를 써서, 위치마다 겹치지 않는 '바코드'를 만듭니다. 시계의 초침·분침·시침이 함께 시각을 나타내는 것과 비슷합니다.

**② 잔차 연결과 층 정규화**

```math
\text{Post-LN: } \mathbf{x} \leftarrow \mathrm{LN}(\mathbf{x} + \mathrm{Sublayer}(\mathbf{x})), \qquad \text{Pre-LN: } \mathbf{x} \leftarrow \mathbf{x} + \mathrm{Sublayer}(\mathrm{LN}(\mathbf{x}))
```

입력을 출력에 그대로 더해 주는 '지름길'이 있어 기울기가 깊은 층까지 잘 전달됩니다. 원 논문은 Post-LN, 오늘날 대부분의 모델은 Pre-LN을 씁니다.

**③ 층 정규화**

```math
\mathrm{LN}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} + \boldsymbol{\beta}
```

한 토큰 벡터 안의 값들을 평균 0, 분산 1로 맞춘 뒤, 학습 가능한 γ, β로 다시 크기와 위치를 조절합니다.

**④ 위치별 피드포워드 신경망**

```math
\mathrm{FFN}(\mathbf{x}) = \max(0,\, \mathbf{x}W_1 + \mathbf{b}_1)W_2 + \mathbf{b}_2
```

토큰마다 따로(같은 가중치로) 적용하는 2층 신경망입니다. 원 논문에서는 512차원을 2048차원으로 넓혔다가 다시 줄입니다.

**⑤ 학습률 워밍업**

```math
\text{lr} = d_{\text{model}}^{-0.5} \cdot \min\left(\text{step}^{-0.5},\; \text{step} \cdot \text{warmup}^{-1.5}\right)
```

처음에는 학습률을 천천히 올리다가(워밍업), 이후 서서히 줄입니다.

**⑥ 레이블 스무딩**

```math
\mathbf{y}^{\text{smooth}} = (1 - \varepsilon)\,\mathbf{y} + \frac{\varepsilon}{K}
```

정답에 100% 확신하지 않도록 정답 확률을 조금 덜어 나머지 클래스에 나눠 줍니다. 원 논문은 ε = 0.1을 썼습니다.

## 핵심 논문과 자료

- **He, Zhang, Ren & Sun (2015)**. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR 2016*. — 잔차 연결로 아주 깊은 신경망 학습을 가능하게 한 ResNet
- **Szegedy, Vanhoucke, Ioffe, Shlens & Wojna (2015)**. [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567). *CVPR 2016*. — 레이블 스무딩 제안
- **Ba, Kiros & Hinton (2016)**. [Layer Normalization](https://arxiv.org/abs/1607.06450). *arXiv*. — 층 정규화
- **Vaswani et al. (2017)**. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). *NeurIPS 2017*. — 순환 없이 어텐션만으로 만든 트랜스포머
- **Xiong et al. (2020)**. [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). *ICML 2020*. — Pre-LN이 학습을 안정시키는 이유 분석
- Rush (2018), "The Annotated Transformer" (Harvard NLP 블로그)
- Alammar (2018), "The Illustrated Transformer" (블로그)

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_transformer.ipynb](01_build_transformer.ipynb) | 만들기 | **트랜스포머 밑바닥부터 조립하기** — 위치 인코딩 구현과 시각화 / 인코더 블록 조립(1.9 멀티헤드 어텐션 재사용, Post-LN과 Pre-LN 모두 지원) / 디코더 블록 조립: 마스크드 셀프 어텐션과 크로스 어텐션 / 전체 모델 조립과 작은 문제(숫자열 뒤집기)로 동작 확인 / 워밍업과 레이블 스무딩을 적용해 한영 번역 학습 / 1.7, 1.8과 성능·학습 속도 비교 |
| [02_use_pretrained_translator.ipynb](02_use_pretrained_translator.ipynb) | 가져다 쓰기 | **사전학습 번역 모델 써 보기** — 사전학습 번역 모델(예: Helsinki-NLP opus-mt 계열) 불러오기 / 직접 만든 모델과 같은 문장 번역 비교 / config를 열어 우리가 만든 구조와 대응시켜 보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 층마다 회의실과 작업실이 있고 엘리베이터가 지나는 건물
- 논문 그림 1에 부품별로 색을 입힌 해설도
- 위치 인코딩 히트맵(위치 × 차원)
- 잔차 연결 '지름길'과 Post-LN·Pre-LN 비교
- 크로스 어텐션: 디코더의 쿼리가 인코더의 키·값을 바라보는 화살표
- 워밍업 학습률 곡선

## 새로 나오는 용어

트랜스포머(Transformer) · 위치 인코딩(Positional Encoding) · 잔차 연결(Residual Connection) · 층 정규화(Layer Normalization) · 피드포워드 신경망(Feed-Forward Network, FFN) · 인코더 블록(Encoder Block) · 디코더 블록(Decoder Block) · 마스크드 셀프 어텐션(Masked Self-Attention) · 크로스 어텐션(Cross-Attention) · 워밍업(Warmup) · 레이블 스무딩(Label Smoothing)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

트랜스포머는 강력하지만 과제마다 데이터를 모아 처음부터 학습하기엔 비쌉니다. 엄청난 양의 글로 '언어 자체'를 먼저 배워 두고, 과제마다 조금씩만 고쳐 쓰면 어떨까요?

→ 다음: [1.11 사전학습의 시대 — ELMo, GPT, BERT](../ch11-pretrained-language-models/README.md)
