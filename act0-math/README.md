# 0막. 그림으로 이해하는 자연어 처리를 위한 수학

> **상태**: 완성 — 8장 모두 본문, 그림, 실험 노트북을 갖췄습니다.  
> **위치**: 0막 · 다음: [1막. 단어에서 트랜스포머까지](../act1-nlp-to-transformer/README.md)

## 0막의 목표

1막과 2막에서 만나는 수식이 '외워야 할 기호'가 아니라 '머릿속에 그림으로 떠오르는 장면'이 되게 하는 것이 목표입니다. 수학 교과서처럼 증명을 쌓아 가기보다, 1·2막에서 실제로 쓰는 개념만 골라 그림과 코드로 직관을 만듭니다.

0막은 **중학교 수학을 마친 사람**이 혼자 읽을 수 있게 씁니다. 좌표평면, 일차함수의 기울기, 피타고라스 정리, 삼각비, 거듭제곱, 경우의 수와 확률, 평균과 분산까지가 출발점입니다. 그 너머(벡터, 행렬, 로그, 미분, 조건부 확률, 정규 분포, 복소수)는 이 막에서 처음부터 그림으로 만들어 갑니다.

## 이렇게 읽으세요

1. **그림 먼저**: 모든 개념은 그림 한 장으로 시작합니다. 벡터는 화살표, 내적은 그림자, 행렬은 모눈종이를 비트는 기계, 미분은 비탈의 기울기, 확률은 넓이, 로그는 '곱셈을 몇 번 했나'입니다.
2. **공간에서 보기**: 2차원 평면과 3차원 공간에서 먼저 눈으로 보고, 그다음 '숫자가 768개인 공간'처럼 눈으로 볼 수 없는 공간으로 넓힙니다. 2차원에서 성립하는 그림이 고차원에서도 그대로 쓰입니다.
3. **자연어 처리의 예로**: 벡터는 '단어 벡터'로, 조건부 확률은 '다음 단어 확률'로, 로그는 '퍼플렉서티'로 설명합니다. 장마다 '1·2막에서는 여기에 씁니다'를 붙입니다.
4. **손으로, 그리고 코드로**: 작은 정수로 손으로 계산해 보는 예시를 먼저 두고, 같은 계산을 NumPy 한 줄로 보여 줍니다. 장마다 숫자를 바꿔 가며 그림이 어떻게 달라지는지 직접 보는 실험 노트북이 있습니다.
5. **필요한 만큼만, 그러나 정확하게**: 증명은 줄이되, 1·2막에서 쓰는 성질은 빠짐없이 정확하게 다룹니다.

## 장 구성

| 장 | 제목 | 중학교에서 출발하는 곳 | 담는 개념 | 1·2막에서 쓰는 곳 |
|---|---|---|---|---|
| 0.1 | [숫자 목록을 화살표로 — 벡터](ch01-vectors/README.md) | 좌표평면, 피타고라스 정리 | 벡터, 덧셈과 실수배, 길이(노름), 거리, 단위 벡터, 고차원, 원-핫 벡터 | 단어 벡터(1.2, 1.4), 그림과 소리를 숫자 목록으로(2.0) |
| 0.2 | [얼마나 닮았나 — 내적과 코사인 유사도](ch02-dot-product/README.md) | 삼각비(cos) | 내적, 그림자(투영), 각도, 코사인 유사도, 직교, 가중합, 미끄러지는 내적(합성곱) | 유사도(1.4), 어텐션 점수(1.8~1.9), CLIP(2.4), RAG(2.11) |
| 0.3 | [공간을 바꾸는 기계 — 행렬](ch03-matrices/README.md) | 연립일차방정식 | 행렬, 선형 변환, 행렬 곱, shape와 텐서, 전치, 회전, 랭크, 거듭 곱하기 | 신경망 층(1.3), 어텐션(1.9), RoPE(2.9), LoRA(2.11) |
| 0.4 | [곱셈을 세는 법 — 지수와 로그](ch04-exponents-and-logs/README.md) | 거듭제곱, 지수법칙, 제곱근 | 거듭제곱과 지수법칙, 로그, 로그 눈금과 거듭제곱 법칙, e와 ln, 로그 확률, 소프트맥스와 온도, 부동소수점 | 소프트맥스(1.3), 퍼플렉서티(1.1), 스케일링 법칙(2.0), 양자화(2.11) |
| 0.5 | [언덕을 내려가는 법 — 미분과 경사 하강법](ch05-derivatives/README.md) | 일차함수의 기울기, 이차함수 | 변화율, 할선과 접선, 미분과 도함수, 극솟값, 경사 하강법과 학습률, 편미분과 기울기 벡터, 연쇄 법칙과 기울기 소실 | 학습 전부(1.3), 역전파(1.3), 기울기 소실(1.5) |
| 0.6 | [가능성을 세는 법 — 확률과 통계](ch06-probability/README.md) | 경우의 수, 확률, 평균과 분산 | 확률 분포, 조건부 확률, 확률의 연쇄 법칙, 최대우도, 가중 평균과 기댓값, 분산과 √d, 정규 분포, 샘플링, 지수 이동 평균, 동적 계획법 | 언어 모델(1.1), 생성(2.8), 확산 모델(2.12) |
| 0.7 | [놀람을 재는 법 — 정보이론](ch07-information/README.md) | 확률, 로그(0.4) | 비트와 놀람, 엔트로피, 부호와 압축, 교차 엔트로피, KL 발산, 퍼플렉서티와 글자당 비트 | 손실 함수(1.3), 언어 모델 평가(1.1, 2.8), 정렬(2.10) |
| 0.8 | [돌고 도는 수 — 삼각함수, 복소수, 푸리에 변환](ch08-waves-and-rotation/README.md) | 삼각비, 좌표평면 | 원 위의 점과 라디안, 사인파(진폭·주파수·위상), 파동 더하기와 나누기(푸리에), 복소수와 오일러 공식, 위치 인코딩과 RoPE | 위치 인코딩(1.10), 스펙트로그램(2.5), RoPE(2.9) |

0.1부터 차례로 읽는 것을 권하지만, 1·2막을 읽다가 막힌 곳만 찾아 읽어도 됩니다. 각 장의 '미리 알아 둘 것'에 필요한 0막의 장을 적어 두었습니다.

## 1막·2막에서 필요한 수학

각 장의 README에 적은 '미리 알아 둘 수학'을 영역별로 모았습니다. 0막의 장을 정할 때 이 표가 체크리스트가 됩니다.

### 선형대수

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 벡터와 벡터 공간 | [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | 단어·문장·이미지를 숫자 목록으로 표현하기 |
| 내적과 코사인 유사도 | [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md), [1.4](../act1-nlp-to-transformer/ch04-word-embedding/README.md), [1.8](../act1-nlp-to-transformer/ch08-attention/README.md), [2.4](../act2-transformer-everywhere/part1-vision/ch04-clip/README.md), [2.11](../act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 단어 유사도, 어텐션 점수, CLIP의 이미지-문장 비교 |
| 노름(벡터의 길이) | [1.5 순서를 기억하는 신경망 — RNN](../act1-nlp-to-transformer/ch05-rnn/README.md) | [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md), [2.3](../act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md), [2.4](../act2-transformer-everywhere/part1-vision/ch04-clip/README.md), [2.7](../act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | 벡터 정규화, 기울기 클리핑, 벡터 양자화의 거리 |
| 직교 | [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | 원-핫 벡터가 의미를 담지 못하는 이유 |
| 행렬과 행렬 곱 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md), [1.4](../act1-nlp-to-transformer/ch04-word-embedding/README.md), [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md), [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md), [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md), [2.1](../act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md), [2.9](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 신경망 층 하나 = 행렬 곱 하나 |
| 전치 | [1.9 스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](../act1-nlp-to-transformer/ch09-self-attention/README.md) | [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md) | 어텐션의 QKᵀ |
| 텐서와 shape | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md), [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md), [2.0](../act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md), [2.1](../act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md), [2.2](../act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | 배치·시퀀스·차원을 다루는 모든 코드 |
| 선형 변환(투영) | [1.9 스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](../act1-nlp-to-transformer/ch09-self-attention/README.md) | [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md), [2.2](../act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md), [2.13](../act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | 쿼리·키·값 만들기, 패치 임베딩, 프로젝터 |
| 원소별 곱(아다마르 곱) | [1.6 오래 기억하는 법 — LSTM과 GRU](../act1-nlp-to-transformer/ch06-lstm-gru/README.md) | [1.6](../act1-nlp-to-transformer/ch06-lstm-gru/README.md), [2.9](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | LSTM 게이트, SwiGLU |
| 행렬 거듭제곱과 고윳값의 직관 | [1.5 순서를 기억하는 신경망 — RNN](../act1-nlp-to-transformer/ch05-rnn/README.md) | [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md) | RNN의 기울기 소실과 폭주 |
| 행렬의 랭크와 저랭크 분해 | [2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG](../act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | [2.11](../act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | LoRA |
| 회전 행렬 | [2.9 오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | [2.9](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | RoPE |
| 고차원 공간의 직관 | [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../act1-nlp-to-transformer/ch04-word-embedding/README.md) | [1.4](../act1-nlp-to-transformer/ch04-word-embedding/README.md) | 임베딩 공간과 유추 산술 |
| 합성곱 | [2.1 이미지를 숫자로 — 픽셀, 합성곱, ResNet](../act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | [2.1](../act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md), [2.2](../act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | CNN, 패치 임베딩 |

### 미적분과 최적화

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 함수와 그래프 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 활성화 함수, 손실 곡선 읽기 |
| 지수와 로그 | [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md), [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md), [1.7](../act1-nlp-to-transformer/ch07-seq2seq/README.md), [2.0](../act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md), [2.5](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md), [2.6](../act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md), [2.8](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md), [2.10](../act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 소프트맥스, 로그 확률, 퍼플렉서티, 로그-로그 그래프 |
| 시그모이드·tanh·소프트맥스 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md), [1.4](../act1-nlp-to-transformer/ch04-word-embedding/README.md), [1.6](../act1-nlp-to-transformer/ch06-lstm-gru/README.md), [1.8](../act1-nlp-to-transformer/ch08-attention/README.md), [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md), [2.4](../act2-transformer-everywhere/part1-vision/ch04-clip/README.md), [2.8](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md), [2.10](../act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | 확률로 바꾸기, 게이트, 어텐션 가중치, 온도 |
| 미분과 기울기 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 학습의 출발점 |
| 편미분과 기울기 벡터 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 수많은 가중치의 기울기를 한꺼번에 |
| 연쇄 법칙(미분) | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md), [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md), [1.6](../act1-nlp-to-transformer/ch06-lstm-gru/README.md) | 역전파, 기울기 소실 분석 |
| 경사 하강법 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 모든 학습 |

### 확률과 통계

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 확률과 조건부 확률 | [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md), [1.11](../act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | 언어 모델의 정의 |
| 확률의 연쇄 법칙 | [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md), [1.7](../act1-nlp-to-transformer/ch07-seq2seq/README.md), [2.6](../act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md), [2.7](../act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md), [2.13](../act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | 문장 확률, 자기회귀 생성, CTC |
| 최대우도 추정 | [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | n-gram 확률, 교차 엔트로피 손실의 의미 |
| 가중 평균 | [1.8 어디를 볼 것인가 — 어텐션](../act1-nlp-to-transformer/ch08-attention/README.md) | [1.8](../act1-nlp-to-transformer/ch08-attention/README.md) | 어텐션은 값들의 가중 평균 |
| 기댓값과 분산 | [1.9 스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](../act1-nlp-to-transformer/ch09-self-attention/README.md) | [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md), [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md), [2.10](../act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md), [2.12](../act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | √d_k 스케일링, 층 정규화, 확산 모델 |
| 정규 분포 | [2.12 그림을 그리는 트랜스포머 — 확산 모델과 DiT](../act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | [2.12](../act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 확산 모델의 노이즈 |
| 확률 분포와 샘플링 | [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | [2.8](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md), [2.12](../act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | 텍스트 생성, 이미지 생성 |
| 지수 이동 평균 | [2.3 가려진 그림 맞히기 — 비전 자기지도 학습](../act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | [2.3](../act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | DINO의 교사 갱신 (Adam 옵티마이저의 모멘텀도 같은 원리) |

### 정보이론

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 엔트로피와 교차 엔트로피 | [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md), [1.11](../act1-nlp-to-transformer/ch11-pretrained-language-models/README.md), [2.3](../act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md), [2.4](../act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | 분류 손실, 언어 모델 손실, InfoNCE |
| KL 발산 | [2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](../act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | [2.10](../act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md), [2.12](../act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | RLHF의 KL 페널티, VAE |

### 신호와 주기

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 삼각함수와 주기 | [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../act1-nlp-to-transformer/ch10-transformer/README.md) | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md), [2.5](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 위치 인코딩, 소리의 파동 |
| 복소수와 오일러 공식 | [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | [2.5](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md), [2.9](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | 푸리에 변환, RoPE |
| 푸리에 변환 | [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | [2.5](../act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | 스펙트로그램 |

### 컴퓨터 속의 수와 알고리즘

| 개념 | 처음 쓰이는 장 | 쓰이는 장 | 어디에 쓰이나 |
|---|---|---|---|
| 부동소수점과 수의 표현 | [2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG](../act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | [2.11](../act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | 혼합 정밀도 학습, 양자화 |
| 동적 계획법 | [2.6 듣는 트랜스포머 — 음성 인식(ASR)](../act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | [2.6](../act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | CTC 손실 계산 |

> 표의 '처음 쓰이는 장'과 '쓰이는 장'은 1·2막 각 장의 README에 적은 '미리 알아 둘 수학'을 모은 것입니다. 0막의 장 구성은 이 표를 빠짐없이 덮도록 정했습니다. 선형대수는 0.1~0.3, 지수와 로그·부동소수점은 0.4, 미적분과 최적화는 0.5, 확률과 통계·동적 계획법은 0.6, 정보이론은 0.7, 신호와 주기는 0.8에서 다룹니다.
