# 2.7 말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [2부 음성](../README.md) › 2.7  
> 이전: [2.6 듣는 트랜스포머 — 음성 인식(ASR)](../ch06-speech-recognition/README.md) · 다음: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../../part3-generation/ch08-gpt/README.md)

**한 줄 요약** — 글자를 소리로 바꾸는 음성 합성의 파이프라인(텍스트 → 멜 스펙트로그램 → 파형)을 이해하고, 소리를 '코덱 토큰'으로 바꿔 언어 모델처럼 생성하는 최신 흐름(VALL-E)까지 살펴봅니다.

**비유로 먼저 보기** — 전통적인 TTS는 '작곡가(텍스트 → 악보, 곧 멜 스펙트로그램)'와 '연주자(악보 → 소리, 곧 보코더)'의 2인조입니다. 최신 방식은 소리를 레고 블록 같은 토큰으로 바꿔, GPT가 다음 단어를 쓰듯 다음 소리 조각을 이어 씁니다.

**1막과의 연결** — 자기회귀 생성(1.7), 트랜스포머(1.10), 멜 스펙트로그램(2.5), GPT(2.8 예고)

## 이 장에서 던지는 질문

- 같은 문장도 사람마다, 감정마다 다르게 읽는데 정답이 하나일까요?
- 텍스트 10글자에 소리 프레임 수백 개, 이 길이 차이를 어떻게 맞출까요?
- 소리도 '단어'처럼 토큰으로 만들 수 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- TTS 파이프라인(텍스트 처리, 음향 모델, 보코더)을 설명할 수 있습니다.
- 자기회귀 TTS(Tacotron 2, Transformer TTS)와 비자기회귀 TTS(FastSpeech 2)의 장단점을 비교할 수 있습니다.
- 벡터 양자화와 잔차 벡터 양자화(RVQ)를 직접 구현할 수 있습니다.
- 코덱 언어 모델(VALL-E)이 TTS를 '다음 토큰 예측'으로 바꾼 방식을 설명할 수 있습니다.
- 음성 합성 기술의 윤리적 문제(음성 복제, 딥페이크)를 설명할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../ch05-audio-as-numbers/README.md), [2.6 듣는 트랜스포머 — 음성 인식(ASR)](../ch06-speech-recognition/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 노름(벡터의 길이), 확률의 연쇄 법칙

## 이야기 흐름

1. 음성 합성의 역사: 녹음 조각 이어 붙이기 → 통계적 모델 → 신경망
2. 텍스트 처리: 정규화와 발음 변환(한국어 G2P: '같이' → [가치])
3. 음향 모델: 텍스트 → 멜 스펙트로그램(Tacotron 2, Transformer TTS)
4. 길이 문제와 비자기회귀 모델: FastSpeech 2의 길이 예측기
5. 보코더: 멜 스펙트로그램 → 파형(WaveNet, HiFi-GAN)
6. 종단간 모델: VITS
7. 소리를 토큰으로: 신경망 오디오 코덱(SoundStream, EnCodec)과 RVQ
8. 코덱 언어 모델: VALL-E, 3초 목소리로 따라 말하기
9. 평가와 윤리: MOS, 음성 복제와 딥페이크

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 길이 조절**

```math
\mathbf{h}_{1:N} \xrightarrow{\;d_1, \dots, d_N\;} \underbrace{\mathbf{h}_1, \dots, \mathbf{h}_1}_{d_1}, \dots, \underbrace{\mathbf{h}_N, \dots, \mathbf{h}_N}_{d_N}, \qquad T = \sum_{i=1}^{N} d_i
```

음소마다 '몇 프레임 동안 소리 낼지(d_i)'를 예측해 그만큼 복사합니다. 그러면 출력 길이를 한 번에 정할 수 있습니다.

**② 벡터 양자화**

```math
q(\mathbf{z}) = \mathbf{e}_k, \qquad k = \arg\min_{j} \lVert \mathbf{z} - \mathbf{e}_j \rVert
```

연속적인 벡터를 코드북에서 가장 가까운 대표 벡터로 바꿉니다. 그 번호 k가 곧 '소리 토큰'입니다.

**③ 잔차 벡터 양자화(RVQ)**

```math
\mathbf{r}_0 = \mathbf{z}, \quad \mathbf{q}_i = q_i(\mathbf{r}_{i-1}), \quad \mathbf{r}_i = \mathbf{r}_{i-1} - \mathbf{q}_i, \qquad \hat{\mathbf{z}} = \sum_{i} \mathbf{q}_i
```

한 번 양자화하고 남은 오차를 다음 코드북이 다시 양자화합니다. 코드북을 늘릴수록 음질이 좋아집니다.

**④ 코덱 언어 모델**

```math
P(\mathbf{a}_{1:T} \mid \text{text}, \text{prompt}) = \prod_{t=1}^{T} P(\mathbf{a}_t \mid \mathbf{a}_{<t}, \text{text}, \text{prompt})
```

목소리 견본(prompt)과 텍스트를 조건으로, 소리 토큰을 하나씩 이어 생성합니다. GPT와 같은 꼴입니다.

## 핵심 논문과 자료

- **van den Oord et al. (2016)**. [WaveNet: A Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499). *arXiv*. — 파형을 샘플 단위로 생성하는 신경망 보코더의 시작
- **Shen et al. (2017)**. [Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions](https://arxiv.org/abs/1712.05884). *ICASSP 2018*. — Tacotron 2. 사람에 가까운 합성 음질
- **Wang et al. (2017)**. [Tacotron: Towards End-to-End Speech Synthesis](https://arxiv.org/abs/1703.10135). *Interspeech 2017*. — 텍스트에서 스펙트로그램을 바로 만드는 종단간 TTS
- **Li et al. (2018)**. [Neural Speech Synthesis with Transformer Network](https://arxiv.org/abs/1809.08895). *AAAI 2019*. — Transformer TTS. RNN을 트랜스포머로 교체
- **Ren et al. (2019)**. [FastSpeech: Fast, Robust and Controllable Text to Speech](https://arxiv.org/abs/1905.09263). *NeurIPS 2019*. — 길이 조절기를 쓴 비자기회귀 TTS
- **Kong, Kim & Bae (2020)**. [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646). *NeurIPS 2020*. — 빠르고 고음질인 GAN 보코더 (국내 연구진)
- **Ren et al. (2020)**. [FastSpeech 2: Fast and High-Quality End-to-End Text to Speech](https://arxiv.org/abs/2006.04558). *ICLR 2021*. — 음 높이·에너지까지 예측하는 개선판
- **Kim, Kong & Son (2021)**. [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103). *ICML 2021*. — VITS. 음향 모델과 보코더를 하나로 합친 종단간 TTS (국내 연구진)
- **Zeghidour et al. (2021)**. [SoundStream: An End-to-End Neural Audio Codec](https://arxiv.org/abs/2107.03312). *IEEE/ACM TASLP*. — 잔차 벡터 양자화(RVQ)를 쓴 신경망 오디오 코덱
- **Défossez, Copet, Synnaeve & Adi (2022)**. [High Fidelity Neural Audio Compression](https://arxiv.org/abs/2210.13438). *TMLR 2023*. — EnCodec. 공개 신경망 오디오 코덱
- **Wang et al. (2023)**. [Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers](https://arxiv.org/abs/2301.02111). *arXiv*. — VALL-E. 코덱 토큰을 언어 모델로 생성, 3초 목소리 복제

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_vector_quantization.ipynb](01_build_vector_quantization.ipynb) | 만들기 | **벡터 양자화와 RVQ 직접 만들기** — 2차원 점 데이터로 벡터 양자화 이해하기 / 코드북 학습 구현 / RVQ 구현과 단계별 오차 시각화 / 멜 스펙트로그램을 토큰으로 바꿨다 되돌리기 |
| [02_use_tts_and_codec.ipynb](02_use_tts_and_codec.ipynb) | 가져다 쓰기 | **사전학습 TTS와 오디오 코덱 써 보기** — 사전학습 한국어 TTS 모델(예: MMS-TTS 계열)로 문장 읽기 / 사전학습 오디오 코덱(예: EnCodec)으로 소리를 토큰으로 바꿨다 복원하기 / 코드북 개수에 따른 음질 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 작곡가와 연주자 2인조
- TTS 파이프라인 전체 그림
- 자기회귀와 비자기회귀 생성 비교
- 길이 조절기: 음소 벡터를 늘이는 모습
- RVQ의 단계별 잔차
- VALL-E 구조

## 새로 나오는 용어

음성 합성(Text-to-Speech, TTS) · 발음 변환(Grapheme-to-Phoneme, G2P) · 음향 모델(Acoustic Model) · 보코더(Vocoder) · 자기회귀(Autoregressive) · 비자기회귀(Non-autoregressive) · 오디오 코덱(Audio Codec) · 벡터 양자화(Vector Quantization, VQ) · 코드북(Codebook) · 잔차 벡터 양자화(Residual Vector Quantization, RVQ) · MOS(Mean Opinion Score)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

소리까지 '다음 토큰 예측'으로 만들 수 있었습니다. 이제 이 단순한 원리를 끝까지 키운 주인공, GPT를 만날 차례입니다.

→ 다음: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../../part3-generation/ch08-gpt/README.md)
