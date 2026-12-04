# 1.5 순서를 기억하는 신경망 — RNN

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.5  
> 이전: [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../ch04-word-embedding/README.md) · 다음: [1.6 오래 기억하는 법 — LSTM과 GRU](../ch06-lstm-gru/README.md)

**한 줄 요약** — 지금까지 읽은 내용을 '은닉 상태'라는 메모에 적어 두며 단어를 하나씩 읽는 순환 신경망(RNN)을 만들고, 왜 긴 문장에서는 앞부분을 잊어버리는지(기울기 소실) 직접 확인합니다.

**비유로 먼저 보기** — RNN은 책을 한 단어씩 읽으며 포스트잇 한 장에 줄거리를 계속 고쳐 쓰는 독자입니다. 포스트잇이 한 장뿐이라 오래 읽을수록 앞부분의 내용이 흐려집니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 순환 신경망(RNN) |
| 풀어낸 문제 | 길이가 제각각인 순서 데이터를 같은 가중치로 처리하고, 앞 내용을 은닉 상태로 이어 간다 |
| 남긴 문제 | 문장이 길어지면 기울기가 소실되어 먼 앞부분을 학습하지 못한다(장기 의존성 문제) |

## 이 장에서 던지는 질문

- 길이가 제각각인 문장을 하나의 신경망으로 어떻게 처리할까요?
- 앞에서 읽은 내용을 어떻게 기억해 둘까요?
- RNN은 왜 긴 문장의 앞부분을 잊어버릴까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- RNN의 구조와 '같은 가중치를 매 시점마다 다시 쓴다'는 것의 의미를 설명할 수 있습니다.
- RNN 셀을 직접 구현하고 문자 단위 언어 모델로 글을 생성할 수 있습니다.
- 시간 펼침 역전파(BPTT)와 기울기 소실·폭주의 원리를 수식과 실험으로 설명할 수 있습니다.
- 기울기 클리핑으로 기울기 폭주에 대처할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../ch03-neural-network-basics/README.md), [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../ch04-word-embedding/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 행렬과 행렬 곱, 연쇄 법칙(미분), 노름(벡터의 길이), 행렬 거듭제곱과 고윳값의 직관

## 이야기 흐름

1. 순서가 중요한 데이터: 문장, 음성, 주가
2. 순환 구조: 은닉 상태와 가중치 공유
3. 펼쳐 보기: 시간 축으로 늘어놓은 RNN
4. RNN 언어 모델(2010): n-gram의 고정된 창을 넘어서
5. 시간 펼침 역전파(BPTT)
6. 기울기 소실과 폭주: 같은 수를 100번 곱하면 생기는 일
7. 기울기 클리핑
8. 입력과 출력의 여러 형태: 다대일(분류), 다대다(태깅), 일대다(생성)
9. 실전: 문자 단위 RNN으로 한국어 문장 생성

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① RNN의 한 걸음**

```math
\mathbf{h}_t = \tanh(W_{hh}\mathbf{h}_{t-1} + W_{xh}\mathbf{x}_t + \mathbf{b}_h), \qquad \hat{\mathbf{y}}_t = \mathrm{softmax}(W_{hy}\mathbf{h}_t + \mathbf{b}_y)
```

이전 메모(h_{t-1})와 지금 읽은 단어(x_t)를 섞어 새 메모(h_t)를 씁니다. W들은 모든 시점에서 같은 값을 씁니다.

**② 기울기가 시간을 거슬러 갈 때**

```math
\frac{\partial \mathbf{h}_t}{\partial \mathbf{h}_k} = \prod_{i=k+1}^{t} \frac{\partial \mathbf{h}_i}{\partial \mathbf{h}_{i-1}} = \prod_{i=k+1}^{t} \mathrm{diag}(1 - \mathbf{h}_i^2)\, W_{hh}
```

먼 과거로 갈수록 비슷한 행렬을 계속 곱하게 됩니다. 이 곱이 0으로 줄어들면 소실, 끝없이 커지면 폭주입니다.

**③ 직관: 같은 수를 100번 곱하면**

```math
0.9^{100} \approx 2.7 \times 10^{-5}, \qquad 1.1^{100} \approx 1.4 \times 10^{4}
```

1보다 조금 작은 수도, 조금 큰 수도 거듭 곱하면 극단으로 치닫습니다.

**④ 기울기 클리핑**

```math
\mathbf{g} \leftarrow \mathbf{g} \cdot \frac{\tau}{\lVert \mathbf{g} \rVert} \quad \text{if } \lVert \mathbf{g} \rVert > \tau
```

기울기의 길이가 기준값 τ를 넘으면 방향은 그대로 두고 길이만 τ로 줄입니다.

## 핵심 논문과 자료

- **Elman (1990)**. Finding Structure in Time. *Cognitive Science*. — 단순 순환 신경망(Elman 네트워크)
- **Werbos (1990)**. Backpropagation Through Time: What It Does and How to Do It. *Proceedings of the IEEE*. — 시간 펼침 역전파(BPTT) 정리
- **Bengio, Simard & Frasconi (1994)**. Learning Long-Term Dependencies with Gradient Descent is Difficult. *IEEE Transactions on Neural Networks*. — RNN의 기울기 소실 문제를 분석
- **Mikolov, Karafiát, Burget, Černocký & Khudanpur (2010)**. Recurrent Neural Network Based Language Model. *Interspeech 2010*. — RNN 언어 모델로 n-gram을 크게 앞섬
- **Pascanu, Mikolov & Bengio (2012)**. [On the Difficulty of Training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063). *ICML 2013*. — 기울기 소실·폭주 분석과 기울기 클리핑
- Karpathy (2015), "The Unreasonable Effectiveness of Recurrent Neural Networks" (블로그)

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_char_rnn.ipynb](01_build_char_rnn.ipynb) | 만들기 | **RNN 직접 만들기와 문자 단위 언어 모델** — RNN 셀 직접 구현하고 nn.RNN과 결과 비교 / 문자 단위 데이터 준비 / 문자 단위 언어 모델 학습 / 온도를 바꿔 가며 문장 생성 |
| [02_lab_vanishing_gradient.ipynb](02_lab_vanishing_gradient.ipynb) | 실험 | **기울기 소실을 눈으로 보기** — 시퀀스 길이에 따른 기울기 크기 측정 / 가중치 크기에 따른 소실과 폭주 비교 / 기울기 클리핑 효과 확인 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 포스트잇 한 장에 줄거리를 고쳐 쓰는 독자
- 접힌 RNN과 시간 축으로 펼친 RNN
- 기울기가 과거로 갈수록 옅어지는 그림
- 다대일, 다대다, 일대다 구조 비교

## 새로 나오는 용어

순환 신경망(Recurrent Neural Network, RNN) · 시퀀스(Sequence) · 은닉 상태(Hidden State) · 가중치 공유(Weight Sharing) · BPTT(Backpropagation Through Time) · 기울기 소실(Vanishing Gradient) · 기울기 폭주(Exploding Gradient) · 기울기 클리핑(Gradient Clipping) · 장기 의존성(Long-term Dependency) · 온도(Temperature)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

RNN은 문장이 길어질수록 앞 내용을 잊습니다. 중요한 내용은 오래 간직하고 필요 없는 내용은 지우는 '선택적 기억'이 필요합니다.

→ 다음: [1.6 오래 기억하는 법 — LSTM과 GRU](../ch06-lstm-gru/README.md)
