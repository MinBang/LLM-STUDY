# 2.6 듣는 트랜스포머 — 음성 인식(ASR)

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [2부 음성](../README.md) › 2.6  
> 이전: [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../ch05-audio-as-numbers/README.md) · 다음: [2.7 말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](../ch07-speech-synthesis/README.md)

**한 줄 요약** — 소리를 글자로 바꾸는 음성 인식의 핵심 난제인 '정렬'을 CTC로 풀고, 자기지도 학습(wav2vec 2.0)과 대규모 약지도 학습(Whisper)으로 발전해 온 흐름을 따라갑니다.

**비유로 먼저 보기** — CTC는 받아쓰기 시험에서 '어느 순간에 어떤 글자를 썼는지'는 묻지 않고 최종 답만 맞으면 되는 채점 방식입니다. "안안_녕녕녕_하하세_요"처럼 들쭉날쭉하게 받아 적어도, '연속 중복 합치기 → 빈칸 지우기' 규칙을 거치면 "안녕하세요"가 됩니다.

**1막과의 연결** — Seq2Seq와 인코더-디코더(1.7, 1.10), 마스크 언어 모델링(1.11), 대조 학습(2.4)

## 이 장에서 던지는 질문

- 1초에 100프레임인 소리와 다섯 글자인 문장, 어느 프레임이 어느 글자일까요?
- 정답 문장만 있고 글자별 시각 정보가 없는데 어떻게 학습할까요?
- 레이블 없는 녹음 수만 시간을 어떻게 활용할 수 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 음성 인식 문제를 정의하고 정렬 문제를 설명할 수 있습니다.
- CTC의 빈칸 토큰, 축약 규칙, 손실, 디코딩을 설명하고 구현할 수 있습니다.
- Conformer가 합성곱과 어텐션을 결합한 이유를 설명할 수 있습니다.
- wav2vec 2.0이 BERT와 대조 학습의 아이디어를 소리에 어떻게 적용했는지 설명할 수 있습니다.
- Whisper의 인코더-디코더 구조와 다과제 토큰 형식을 이해하고 활용할 수 있습니다.
- WER과 CER로 성능을 평가하고, 한국어에서 CER을 주로 쓰는 이유를 설명할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../ch05-audio-as-numbers/README.md), [1.7 문장을 문장으로 — Seq2Seq](../../../act1-nlp-to-transformer/ch07-seq2seq/README.md), [1.11 사전학습의 시대 — ELMo, GPT, BERT](../../../act1-nlp-to-transformer/ch11-pretrained-language-models/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 확률의 연쇄 법칙, 동적 계획법, 지수와 로그

## 이야기 흐름

1. 음성 인식의 역사: HMM-GMM → 딥러닝 혼합 시스템 → 종단간 학습
2. 정렬 문제: 입력은 길고, 출력은 짧고, 대응 관계는 모른다
3. CTC: 빈칸 토큰과 축약 규칙
4. CTC 손실: 가능한 모든 정렬의 확률을 더하기(동적 계획법 직관)
5. 트랜스포머 + CTC로 받아쓰기 모델 만들기
6. Conformer: 지역 패턴(합성곱)과 전역 문맥(어텐션)의 결합
7. wav2vec 2.0: 소리 버전의 BERT
8. Whisper: 대규모 약지도 학습과 인코더-디코더 — 1.7과 1.10의 귀환
9. 평가: WER과 CER

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① CTC 축약 규칙**

```math
\mathcal{B}(a\,a\,\epsilon\,b\,b\,\epsilon\,\epsilon\,b) = abb
```

연속으로 반복된 글자를 하나로 합친 뒤 빈칸(ε)을 지웁니다. 같은 글자가 두 번 나와야 하면 사이에 빈칸이 있어야 합니다.

**② CTC 손실**

```math
P(\mathbf{y} \mid \mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} \prod_{t=1}^{T} P(\pi_t \mid \mathbf{x}), \qquad L = -\log P(\mathbf{y} \mid \mathbf{x})
```

축약하면 정답이 되는 모든 프레임별 경로(π)의 확률을 더합니다. 경로가 엄청나게 많지만 동적 계획법으로 효율적으로 계산합니다.

**③ 글자 오류율(CER)**

```math
\mathrm{CER} = \frac{S + D + I}{N}
```

정답 N글자 중 바뀐(S), 빠진(D), 끼어든(I) 글자 수의 비율입니다. 단어 단위로 세면 WER입니다.

**④ wav2vec 2.0의 대조 손실**

```math
L_m = -\log \frac{\exp(\mathrm{sim}(\mathbf{c}_t, \mathbf{q}_t)/\kappa)}{\sum_{\tilde{\mathbf{q}} \in Q_t}\exp(\mathrm{sim}(\mathbf{c}_t, \tilde{\mathbf{q}})/\kappa)}
```

가려진 구간의 문맥 표현 c_t가 진짜 소리 조각 q_t를 가짜 후보들 사이에서 골라내도록 학습합니다. 2.4 CLIP의 InfoNCE와 같은 꼴입니다.

## 핵심 논문과 자료

- **Graves, Fernández, Gomez & Schmidhuber (2006)**. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. *ICML 2006*. — CTC. 정렬 정보 없이 시퀀스 레이블을 학습
- **Graves, Mohamed & Hinton (2013)**. [Speech Recognition with Deep Recurrent Neural Networks](https://arxiv.org/abs/1303.5778). *ICASSP 2013*. — 깊은 양방향 LSTM + CTC 음성 인식
- **Chan, Jaitly, Le & Vinyals (2015)**. [Listen, Attend and Spell](https://arxiv.org/abs/1508.01211). *ICASSP 2016*. — 어텐션 기반 인코더-디코더 음성 인식
- **Baevski, Zhou, Mohamed & Auli (2020)**. [wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations](https://arxiv.org/abs/2006.11477). *NeurIPS 2020*. — 소리를 가리고 맞히는 자기지도 음성 사전학습
- **Gulati et al. (2020)**. [Conformer: Convolution-augmented Transformer for Speech Recognition](https://arxiv.org/abs/2005.08100). *Interspeech 2020*. — 합성곱과 트랜스포머를 결합한 음성 인식 표준 구조
- **Radford et al. (2022)**. [Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356). *ICML 2023*. — Whisper. 68만 시간 약지도 학습으로 만든 다국어 음성 인식

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_ctc_asr.ipynb](01_build_ctc_asr.ipynb) | 만들기 | **트랜스포머 + CTC 받아쓰기 모델 만들기** — 짧은 음성-문장 데이터 준비 / CTC 축약 규칙과 그리디 디코딩 직접 구현 / 멜 스펙트로그램 + 트랜스포머 인코더 + CTC 모델 학습 / CER 계산과 오류 사례 분석 |
| [02_use_whisper.ipynb](02_use_whisper.ipynb) | 가져다 쓰기 | **Whisper로 한국어 받아쓰기** — Whisper 불러오기와 한국어 음성 받아쓰기 / 모델 크기별 CER과 속도 비교 / 로그 멜 입력과 디코더 특수 토큰 살펴보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 받아쓰기 채점 방식으로 보는 CTC
- 시간 × 글자 정렬 격자와 가능한 경로들
- CTC 축약 과정 단계별 그림
- Conformer 블록 구조
- wav2vec 2.0: 마스킹 + 대조 학습
- Whisper의 다과제 토큰 형식

## 새로 나오는 용어

음성 인식(Automatic Speech Recognition, ASR) · 정렬(Alignment) · CTC(Connectionist Temporal Classification) · 빈칸 토큰(Blank Token) · 종단간 학습(End-to-End Learning) · 약지도 학습(Weak Supervision) · WER(Word Error Rate) · CER(Character Error Rate)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

듣기를 배웠으니 이제 말하기입니다. 글자를 소리로 바꾸는 일은 소리를 글자로 바꾸는 일보다 쉬울까요, 어려울까요?

→ 다음: [2.7 말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](../ch07-speech-synthesis/README.md)
