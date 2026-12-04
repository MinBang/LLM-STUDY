# 2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [2부 음성](../README.md) › 2.5  
> 이전: [2.4 그림과 말을 잇다 — CLIP](../../part1-vision/ch04-clip/README.md) · 다음: [2.6 듣는 트랜스포머 — 음성 인식(ASR)](../ch06-speech-recognition/README.md)

**한 줄 요약** — 공기의 떨림인 소리가 어떻게 숫자 배열(파형)이 되고, 다시 '시간-주파수 그림'인 스펙트로그램이 되는지 배웁니다. 음성 모델이 실제로 보는 입력을 직접 만들어 봅니다.

**비유로 먼저 보기** — 스펙트로그램은 '소리의 악보'입니다. 가로축은 시간, 세로축은 음의 높이(주파수), 색의 진하기는 그 음의 세기입니다.

**1막과의 연결** — 벡터와 행렬(1.3), 사인·코사인(1.10 위치 인코딩), 패치 토큰화(2.2)

## 이 장에서 던지는 질문

- 마이크로 들어온 소리는 컴퓨터에 어떤 숫자로 저장될까요?
- 1초에 16,000개나 되는 숫자를 그대로 트랜스포머에 넣으면 무슨 문제가 생길까요?
- 사람의 귀는 낮은 음과 높은 음을 똑같이 섬세하게 구별할까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 샘플링, 샘플링 레이트, 나이퀴스트 주파수, 비트 깊이를 설명할 수 있습니다.
- 푸리에 변환을 '소리를 사인파들로 분해하기'로 직관적으로 설명할 수 있습니다.
- STFT로 스펙트로그램을 만들고, 창 크기에 따른 시간·주파수 해상도의 트레이드오프와 홉 길이의 역할을 설명할 수 있습니다.
- 멜 스케일, 로그 멜 스펙트로그램, MFCC를 계산하고 시각화할 수 있습니다.
- 멜 스펙트로그램과 작은 트랜스포머로 음성 명령을 분류할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.0 프롤로그 — 모든 것은 토큰이다](../../ch00-prologue-everything-is-a-token/README.md), [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../../../act1-nlp-to-transformer/ch10-transformer/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 삼각함수와 주기, 복소수와 오일러 공식, 푸리에 변환, 지수와 로그

## 이야기 흐름

1. 소리란: 공기 압력의 변화
2. 디지털화: 샘플링과 양자화, 샘플링 정리(나이퀴스트-섀넌)
3. 파형으로 볼 수 있는 것과 없는 것
4. 푸리에 변환: 복잡한 소리 = 여러 사인파의 합 (화음을 듣고 어떤 음이 섞였는지 알아맞히는 절대음감처럼)
5. 단시간 푸리에 변환(STFT)과 스펙트로그램
6. 사람의 귀를 닮은 멜 스케일과 로그 멜 스펙트로그램
7. 데이터 증강: SpecAugment
8. 실전: 음성 명령 분류(키워드 인식)

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 샘플링과 나이퀴스트 주파수**

```math
x[n] = x\!\left(\frac{n}{f_s}\right), \qquad f_{\max} < \frac{f_s}{2}
```

1초에 f_s번, 그 순간의 공기 압력 값(진폭)을 재서 저장합니다. 이때 f_s의 절반보다 높은 주파수는 담을 수 없습니다.

**② 이산 푸리에 변환(DFT)**

```math
X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-i 2\pi k n / N}
```

신호에 여러 주파수의 '회전하는 바늘'을 곱해 더해 보고, 크게 공명하는 주파수를 찾습니다.

**③ 단시간 푸리에 변환(STFT)**

```math
X[m, k] = \sum_{n} x[n]\, w[n - mH]\, e^{-i 2\pi k n / N}
```

창 함수 w로 짧은 구간만 잘라 푸리에 변환하고, 홉 길이 H만큼 옮겨 가며 반복합니다. 결과를 쌓으면 스펙트로그램이 됩니다.

**④ 멜 스케일**

```math
m = 2595 \log_{10}\left(1 + \frac{f}{700}\right)
```

사람의 귀는 낮은 주파수의 차이에 민감하고 높은 주파수의 차이에 둔합니다. 그 감각에 맞춰 주파수 축을 휘어 줍니다.

## 핵심 논문과 자료

- **Stevens, Volkmann & Newman (1937)**. A Scale for the Measurement of the Psychological Magnitude Pitch. *JASA*. — 사람이 느끼는 음 높이를 반영한 멜 스케일
- **Shannon (1949)**. Communication in the Presence of Noise. *Proceedings of the IRE*. — 샘플링 정리(나이퀴스트-섀넌)
- **Davis & Mermelstein (1980)**. Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences. *IEEE Transactions on ASSP*. — MFCC를 음성 인식 특징으로 정착시킴
- **Warden (2018)**. [Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition](https://arxiv.org/abs/1804.03209). *arXiv*. — 짧은 음성 명령어 데이터셋
- **Park et al. (2019)**. [SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition](https://arxiv.org/abs/1904.08779). *Interspeech 2019*. — 스펙트로그램을 가리는 단순한 데이터 증강

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_spectrogram.ipynb](01_build_spectrogram.ipynb) | 만들기 | **스펙트로그램 직접 만들기** — 사인파를 합성하고 들어 보기 / DFT를 직접 구현하고 FFT와 비교 / STFT로 스펙트로그램 만들기 / 멜 필터뱅크와 로그 멜 스펙트로그램 / torchaudio 결과와 비교 |
| [02_build_keyword_spotting.ipynb](02_build_keyword_spotting.ipynb) | 만들기 | **음성 명령 분류 모델 만들기** — 음성 명령 데이터 불러오기 / 로그 멜 스펙트로그램을 프레임 토큰으로 / 작은 트랜스포머 분류기 학습(1.10 인코더 재사용) / SpecAugment 적용 전후 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 소리의 악보로서의 스펙트로그램
- 연속 파형이 점(샘플)으로 바뀌는 그림
- 사인파 여러 개가 합쳐지고 다시 분해되는 그림
- 시간 × 주파수 스펙트로그램
- 선형 주파수 축과 멜 주파수 축 비교
- 창 크기에 따른 시간·주파수 해상도 트레이드오프

## 새로 나오는 용어

파형(Waveform) · 샘플링 레이트(Sampling Rate) · 나이퀴스트 주파수(Nyquist Frequency) · 주파수(Frequency) · 푸리에 변환(Fourier Transform) · STFT(Short-Time Fourier Transform) · 스펙트로그램(Spectrogram) · 홉 길이(Hop Length) · 멜 스케일(Mel Scale) · 멜 스펙트로그램(Mel Spectrogram) · MFCC(Mel-Frequency Cepstral Coefficients)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

소리를 프레임 토큰으로 만들었습니다. 그런데 1초에 100개인 프레임과 고작 다섯 글자인 문장은 어떻게 짝지을까요? 음성 인식의 핵심 난제입니다.

→ 다음: [2.6 듣는 트랜스포머 — 음성 인식(ASR)](../ch06-speech-recognition/README.md)
