# 1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.3  
> 이전: [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../ch02-text-to-numbers/README.md) · 다음: [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../ch04-word-embedding/README.md)

**한 줄 요약** — 퍼셉트론에서 출발해 다층 신경망, 손실 함수, 경사 하강법, 역전파까지 '학습'의 원리를 배우고, PyTorch로 첫 텍스트 분류기를 만듭니다.

**비유로 먼저 보기** — 경사 하강법은 짙은 안개 속에서 산을 내려가는 일입니다. 앞이 보이지 않으니 발밑의 기울기만 느끼며 가장 가파르게 내려가는 쪽으로 한 걸음씩 옮깁니다. 

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 퍼셉트론 → 다층 신경망과 역전파 |
| 풀어낸 문제 | 직선 하나로 나눌 수 없는 문제(XOR)를 풀고, 수많은 가중치를 데이터에서 자동으로 조정한다 |
| 남긴 문제 | (도구를 갖추는 장) 이제 이 학습 방법으로 단어의 의미 자체를 배울 차례 |

## 이 장에서 던지는 질문

- 기계가 '배운다'는 것은 정확히 무엇을 바꾼다는 뜻일까요?
- 얼마나 틀렸는지를 어떻게 숫자 하나로 잴까요?
- 수백만 개의 숫자(가중치)를 어떻게 한꺼번에 고칠까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 퍼셉트론과 XOR 문제를 통해 다층 신경망이 필요한 이유를 설명할 수 있습니다.
- 활성화 함수, 소프트맥스, 교차 엔트로피 손실의 역할을 설명할 수 있습니다.
- 경사 하강법과 역전파를 계산 그래프로 설명하고 NumPy로 구현할 수 있습니다.
- PyTorch의 텐서, 자동 미분, nn.Module, DataLoader로 학습 루프를 작성할 수 있습니다.
- 과적합을 알아보고 검증 데이터와 드롭아웃으로 대처할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../ch02-text-to-numbers/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 함수와 그래프, 행렬과 행렬 곱, 텐서와 shape, 미분과 기울기, 편미분과 기울기 벡터, 연쇄 법칙(미분), 경사 하강법, 시그모이드·tanh·소프트맥스, 엔트로피와 교차 엔트로피

## 이야기 흐름

1. 퍼셉트론(1958): 뇌세포를 흉내 낸 첫 학습 기계
2. XOR 문제와 『퍼셉트론』(1969), 그리고 신경망 연구의 침체
3. 다층 퍼셉트론과 활성화 함수(시그모이드, tanh, ReLU)
4. 분류 결과를 확률로: 소프트맥스
5. 얼마나 틀렸나: 평균 제곱 오차와 교차 엔트로피
6. 경사 하강법: 안개 낀 산 내려가기와 학습률
7. 역전파(1986): 연쇄 법칙과 계산 그래프 — 틀린 결과를 두고 '누가 얼마나 책임이 있는지' 출력에서 입력 쪽으로 거꾸로 나눠 주는 정산표
8. PyTorch 입문: 텐서와 shape, 자동 미분, nn.Module, 옵티마이저(SGD, Adam)
9. 학습 루프의 표준 형태: 순전파 → 손실 → 역전파 → 갱신
10. 과적합, 검증 데이터, 드롭아웃
11. 실전: TF-IDF + 다층 퍼셉트론으로 영화 리뷰 감성 분류 (1막 관통 과제 1회차)

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 인공 뉴런 하나와 층 하나**

```math
y = \sigma(\mathbf{w} \cdot \mathbf{x} + b), \qquad \mathbf{h} = f(W\mathbf{x} + \mathbf{b})
```

입력에 가중치를 곱해 더하고(가중합), 편향을 더한 뒤, 활성화 함수로 휘어 줍니다. 층은 이런 뉴런 여러 개를 행렬 곱 한 번으로 계산한 것입니다.

**② 소프트맥스**

```math
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}
```

아무 실수 점수(로짓)나 '모두 양수이고 합이 1인' 확률로 바꿉니다.

**③ 교차 엔트로피 손실**

```math
L = -\sum_{i} y_i \log \hat{y}_i
```

정답 클래스에 매긴 확률이 높을수록 손실이 작아집니다. 정답 확률이 0에 가까우면 손실이 끝없이 커집니다.

**④ 경사 하강법**

```math
\theta \leftarrow \theta - \eta \, \nabla_{\theta} L
```

손실이 커지는 방향(기울기)의 반대쪽으로, 기울기에 학습률 η를 곱한 만큼 가중치를 옮깁니다.

**⑤ 연쇄 법칙**

```math
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial x}
```

역전파의 전부입니다. 뒤에서 받은 기울기에 내 몫의 기울기를 곱해 앞으로 넘깁니다.

**⑥ 소프트맥스 + 교차 엔트로피의 기울기**

```math
\frac{\partial L}{\partial \mathbf{z}} = \hat{\mathbf{y}} - \mathbf{y}
```

'예측 확률 - 정답'이라는 놀랍도록 단순한 결과가 나옵니다. 직접 유도해 봅니다.

## 핵심 논문과 자료

- **Rosenblatt (1958)**. The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain. *Psychological Review*. — 학습하는 인공 뉴런, 퍼셉트론의 탄생
- **Minsky & Papert (1969)**. Perceptrons. *MIT Press (단행본)*. — 단층 퍼셉트론의 한계(XOR)를 보여, 신경망 연구가 한동안 침체하는 계기가 됨
- **Rumelhart, Hinton & Williams (1986)**. Learning Representations by Back-propagating Errors. *Nature*. — 역전파로 다층 신경망을 학습시키는 방법을 널리 알림
- **Kingma & Ba (2014)**. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). *ICLR 2015*. — 오늘날 가장 널리 쓰이는 옵티마이저
- **Srivastava, Hinton, Krizhevsky, Sutskever & Salakhutdinov (2014)**. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. *JMLR*. — 학습 중 뉴런을 무작위로 끄는 과적합 방지법

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_neural_net_numpy.ipynb](01_build_neural_net_numpy.ipynb) | 만들기 | **NumPy로 신경망과 역전파 구현하기** — 퍼셉트론으로 AND·OR 풀기, XOR에서 실패하기 / 2층 신경망의 순전파 구현 / 역전파를 손으로 유도하고 코드로 옮기기 / XOR 학습과 결정 경계 시각화 |
| [02_build_pytorch_basics.ipynb](02_build_pytorch_basics.ipynb) | 만들기 | **PyTorch 첫걸음** — 텐서 만들기와 shape 다루기 / 자동 미분: 손으로 구한 기울기와 autograd 비교 / nn.Module로 같은 신경망 다시 만들기 / Dataset, DataLoader, 옵티마이저로 학습 루프 작성하기 |
| [03_build_sentiment_mlp.ipynb](03_build_sentiment_mlp.ipynb) | 만들기 | **영화 리뷰 감성 분류 (관통 과제 1회차)** — NSMC 데이터 불러오기와 살펴보기 / TF-IDF 특징 만들기(1.2 재사용) / 다층 퍼셉트론 분류기 학습 / 과적합 관찰과 드롭아웃 적용 / 기준 성능 기록: 이후 1.6, 1.11과 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 생물 뉴런과 인공 뉴런 나란히 보기
- XOR: 점 네 개를 직선 하나로 나눌 수 없는 그림
- 안개 낀 산에서 경사 하강법으로 내려가기, 학습률이 너무 크거나 작을 때
- 계산 그래프 위의 순전파(→)와 역전파(←)
- 과적합: 학습 손실은 내려가는데 검증 손실은 올라가는 곡선

## 새로 나오는 용어

뉴런(Neuron) · 퍼셉트론(Perceptron) · 가중치(Weight) · 편향(Bias) · 파라미터(Parameter) · 활성화 함수(Activation Function) · 다층 퍼셉트론(Multi-Layer Perceptron, MLP) · 은닉층(Hidden Layer) · 로짓(Logit) · 소프트맥스(Softmax) · 손실 함수(Loss Function) · 교차 엔트로피(Cross-Entropy) · 경사 하강법(Gradient Descent) · 학습률(Learning Rate) · 역전파(Backpropagation) · 계산 그래프(Computational Graph) · 텐서(Tensor) · 자동 미분(Automatic Differentiation, Autograd) · 에포크(Epoch) · 미니배치(Mini-batch) · 옵티마이저(Optimizer) · 과적합(Overfitting) · 검증 데이터(Validation Data) · 드롭아웃(Dropout)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

이제 기계를 학습시킬 수 있습니다. 그렇다면 단어의 '뜻'을 담은 벡터도 학습으로 얻을 수 있지 않을까요?

→ 다음: [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../ch04-word-embedding/README.md)
