# 1.6 오래 기억하는 법 — LSTM과 GRU

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.6  
> 이전: [1.5 순서를 기억하는 신경망 — RNN](../ch05-rnn/README.md) · 다음: [1.7 문장을 문장으로 — Seq2Seq](../ch07-seq2seq/README.md)

**한 줄 요약** — 정보를 지울지, 새로 적을지, 꺼내 쓸지를 스스로 정하는 '게이트'로 기울기 소실을 줄인 LSTM과 GRU를 직접 만들고, 영화 리뷰 감성 분류에 적용합니다.

**비유로 먼저 보기** — LSTM의 셀 상태는 공장의 컨베이어 벨트입니다. 정보는 벨트를 타고 거의 그대로 흘러가고, 세 명의 문지기(게이트)가 벨트 위의 물건을 내리거나(망각), 새로 올리거나(입력), 꺼내서 보여 줍니다(출력).

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | LSTM, GRU |
| 풀어낸 문제 | 게이트와 덧셈 경로로 기울기 소실을 줄여 긴 문맥을 기억한다 |
| 남긴 문제 | 문장 하나에 답 하나는 잘하지만, 번역처럼 길이가 다른 문장으로 바꾸는 일은 아직 못 한다 |

## 이 장에서 던지는 질문

- RNN처럼 매번 메모 전체를 덮어쓰는 방식은 무엇이 문제일까요?
- 기억을 '곱셈' 대신 '덧셈'으로 이어 가면 왜 기울기가 덜 사라질까요?
- LSTM을 더 단순하게 만들 수는 없을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- LSTM의 셀 상태와 세 게이트의 역할을 설명할 수 있습니다.
- 덧셈 경로가 기울기 소실을 줄이는 이유를 설명할 수 있습니다(1.10 잔차 연결의 예고편).
- LSTM과 GRU 셀을 직접 구현하고 PyTorch 내장 모듈과 결과를 맞춰 볼 수 있습니다.
- 양방향·다층 RNN을 쓰고, 길이가 다른 문장을 패딩과 마스크로 묶을 수 있습니다.
- 관통 과제 2회차: 감성 분류 성능을 1.3의 결과와 비교할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.5 순서를 기억하는 신경망 — RNN](../ch05-rnn/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 시그모이드·tanh·소프트맥스, 원소별 곱(아다마르 곱), 연쇄 법칙(미분)

## 이야기 흐름

1. RNN의 기억 방식 돌아보기
2. LSTM(1997)의 핵심: 셀 상태라는 컨베이어 벨트
3. 세 개의 게이트: 망각·입력·출력 (망각 게이트는 2000년에 추가)
4. 덧셈이 기울기를 살린다
5. GRU(2014): 게이트를 두 개로 줄인 간소화 버전
6. 양방향 RNN과 층 쌓기
7. 길이가 다른 문장 묶기: 패딩, 마스크, packed sequence
8. 실전: NSMC 감성 분류 (관통 과제 2회차)

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① LSTM의 게이트**

```math
\begin{aligned} \mathbf{f}_t &= \sigma(W_f[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_f) \\ \mathbf{i}_t &= \sigma(W_i[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_i) \\ \mathbf{o}_t &= \sigma(W_o[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_o) \end{aligned}
```

시그모이드는 0~1 사이 값이라 '얼마나 통과시킬지'를 정하는 밸브 역할을 합니다.

**② 셀 상태와 은닉 상태 갱신**

```math
\begin{aligned} \tilde{\mathbf{c}}_t &= \tanh(W_c[\mathbf{h}_{t-1}; \mathbf{x}_t] + \mathbf{b}_c) \\ \mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t \\ \mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t) \end{aligned}
```

옛 기억은 망각 게이트만큼 남기고, 새 후보 기억은 입력 게이트만큼 '더합니다'. 이 덧셈이 핵심입니다.

**③ 덧셈 경로의 기울기**

```math
\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} \approx \mathrm{diag}(\mathbf{f}_t)
```

게이트를 거쳐 가는 간접 경로를 빼고 보면, 망각 게이트가 1에 가까울 때 기울기가 줄어들지 않고 그대로 과거까지 전달됩니다.

**④ GRU**

```math
\begin{aligned} \mathbf{z}_t &= \sigma(W_z[\mathbf{h}_{t-1}; \mathbf{x}_t]), \quad \mathbf{r}_t = \sigma(W_r[\mathbf{h}_{t-1}; \mathbf{x}_t]) \\ \tilde{\mathbf{h}}_t &= \tanh(W[\mathbf{r}_t \odot \mathbf{h}_{t-1}; \mathbf{x}_t]) \\ \mathbf{h}_t &= (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t \end{aligned}
```

갱신 게이트 z 하나로 '옛것을 얼마나 남기고 새것을 얼마나 받을지'를 함께 정합니다. 논문과 교재마다 z를 쓰는 방향이 다릅니다. PyTorch의 `nn.GRU`는 $`h_t = (1 - z_t) \odot \tilde{h}_t + z_t \odot h_{t-1}`$처럼 반대 방향으로 쓰고 리셋 게이트도 행렬 곱 뒤에 곱하므로, 내장 모듈과 결과를 맞춰 보려면 그 형태로 구현합니다.

## 핵심 논문과 자료

- **Hochreiter & Schmidhuber (1997)**. Long Short-Term Memory. *Neural Computation*. — 셀 상태와 게이트로 장기 기억을 가능하게 한 LSTM
- **Schuster & Paliwal (1997)**. Bidirectional Recurrent Neural Networks. *IEEE Transactions on Signal Processing*. — 양방향 RNN
- **Gers, Schmidhuber & Cummins (2000)**. Learning to Forget: Continual Prediction with LSTM. *Neural Computation*. — 망각 게이트 추가. 오늘날 LSTM의 표준 형태
- **Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk & Bengio (2014)**. [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078). *EMNLP 2014*. — GRU와 RNN 인코더-디코더 제안
- **Chung, Gulcehre, Cho & Bengio (2014)**. [Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling](https://arxiv.org/abs/1412.3555). *NeurIPS 2014 Workshop*. — LSTM과 GRU 비교 실험
- Olah (2015), "Understanding LSTM Networks" (블로그)

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_lstm_gru.ipynb](01_build_lstm_gru.ipynb) | 만들기 | **LSTM과 GRU 직접 만들기** — LSTM 셀 직접 구현하고 nn.LSTM과 출력 일치 확인 / GRU 셀 직접 구현 / RNN과 LSTM의 기울기 전달 비교 실험 / 게이트 값 시각화: 어떤 단어에서 망각 게이트가 닫힐까 |
| [02_build_sentiment_lstm.ipynb](02_build_sentiment_lstm.ipynb) | 만들기 | **LSTM 감성 분류 (관통 과제 2회차)** — 토큰화와 패딩, 마스크 / 사전학습 임베딩(1.4)을 얹은 양방향 LSTM 분류기 / 학습과 평가 / 1.3 결과와 비교하기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 컨베이어 벨트와 세 문지기
- 게이트별로 색을 입힌 LSTM 셀 내부 도식
- 문장 위에 그린 게이트 값 히트맵
- RNN과 LSTM의 시점별 기울기 크기 비교 그래프

## 새로 나오는 용어

LSTM(Long Short-Term Memory) · GRU(Gated Recurrent Unit) · 게이트(Gate) · 셀 상태(Cell State) · 망각 게이트(Forget Gate) · 원소별 곱(Element-wise Product, Hadamard Product) · 양방향 RNN(Bidirectional RNN) · 패딩(Padding) · 마스크(Mask)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

지금까지는 '문장 → 답 하나'였습니다. 번역처럼 '문장 → 문장'인데 두 문장의 길이가 서로 다르면 어떻게 해야 할까요?

→ 다음: [1.7 문장을 문장으로 — Seq2Seq](../ch07-seq2seq/README.md)
