# 1.7 문장을 문장으로 — Seq2Seq

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.7  
> 이전: [1.6 오래 기억하는 법 — LSTM과 GRU](../ch06-lstm-gru/README.md) · 다음: [1.8 어디를 볼 것인가 — 어텐션](../ch08-attention/README.md)

**한 줄 요약** — 입력 문장을 읽는 인코더와 출력 문장을 쓰는 디코더를 이어 붙인 Seq2Seq로 번역 모델을 만들고, '고정 길이 벡터 병목'이라는 결정적인 한계를 직접 관찰합니다.

**비유로 먼저 보기** — Seq2Seq는 연설을 끝까지 들은 통역사가 메모지 한 장에만 요약한 뒤, 그 메모만 보고 다른 언어로 다시 말하는 것과 같습니다. 연설이 길어질수록 메모 한 장으로는 부족해집니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | Seq2Seq(인코더-디코더) |
| 풀어낸 문제 | 입력과 출력의 길이가 다른 '문장 → 문장' 변환을 하나의 신경망으로 학습한다 |
| 남긴 문제 | 입력 전체를 고정 길이 벡터 하나에 눌러 담아야 해서, 문장이 길어질수록 성능이 떨어진다(병목) |

## 이 장에서 던지는 질문

- 입력과 출력의 길이가 다른 문제는 어떻게 풀까요?
- 디코더는 언제 말을 멈춰야 하는지 어떻게 알까요?
- 학습할 때와 실제로 쓸 때는 무엇이 다를까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 인코더-디코더 구조와 문맥 벡터를 설명할 수 있습니다.
- 티처 포싱의 원리와 노출 편향 문제를 설명할 수 있습니다.
- 그리디 디코딩과 빔 서치를 구현할 수 있습니다.
- BLEU로 번역 품질을 평가할 수 있습니다.
- 입력이 길어질 때 성능이 떨어지는 병목 현상을 실험으로 보여 줄 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.6 오래 기억하는 법 — LSTM과 GRU](../ch06-lstm-gru/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 확률의 연쇄 법칙, 지수와 로그

## 이야기 흐름

1. 기계 번역의 짧은 역사: 규칙 기반 → 통계적 기계 번역 → 신경망 기계 번역(2016년 구글 번역의 전환)
2. 인코더와 디코더
3. 문맥 벡터: 문장 전체를 담은 벡터 하나
4. 특수 토큰 <BOS>, <EOS>와 생성 멈추기
5. 학습: 티처 포싱과 노출 편향
6. 추론: 그리디 디코딩과 빔 서치
7. 평가: BLEU
8. 실전: 작은 한영 번역 모델 만들기
9. 병목 관찰: 입력 길이별 BLEU

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 인코더와 디코더**

```math
\mathbf{h}_t = \mathrm{Enc}(\mathbf{x}_t, \mathbf{h}_{t-1}), \quad \mathbf{c} = \mathbf{h}_T, \qquad \mathbf{s}_t = \mathrm{Dec}(y_{t-1}, \mathbf{s}_{t-1}, \mathbf{c})
```

인코더의 마지막 은닉 상태 하나(c)가 디코더에게 전달되는 유일한 정보입니다. 이것이 병목입니다.

**② 학습 목표**

```math
P(y_t \mid y_{<t}, \mathbf{x}) = \mathrm{softmax}(W\mathbf{s}_t), \qquad L = -\sum_{t} \log P(y_t \mid y_{<t}, \mathbf{x})
```

정답 문장의 단어를 하나씩 맞히는 언어 모델과 같습니다. 다만 입력 문장 x가 조건으로 붙습니다.

**③ 빔 서치의 길이 보정 점수**

```math
\text{score}(\mathbf{y}) = \frac{1}{|\mathbf{y}|^{\alpha}} \sum_{t=1}^{|\mathbf{y}|} \log P(y_t \mid y_{<t}, \mathbf{x})
```

로그 확률은 더할수록 작아져 짧은 문장이 유리해지므로, 길이로 나눠 공정하게 비교합니다.

**④ BLEU**

```math
\mathrm{BLEU} = \mathrm{BP} \cdot \exp\left(\sum_{n=1}^{4} w_n \log p_n\right), \qquad \mathrm{BP} = \min\left(1, e^{1 - r/c}\right)
```

1~4단어 묶음(n-gram)이 정답 번역과 얼마나 겹치는지(p_n) 보고, 너무 짧은 번역에는 벌점(BP)을 줍니다. r은 정답 길이, c는 번역 길이입니다.

## 핵심 논문과 자료

- **Papineni, Roukos, Ward & Zhu (2002)**. BLEU: a Method for Automatic Evaluation of Machine Translation. *ACL 2002*. — 번역 품질 자동 평가 지표 BLEU
- **Kalchbrenner & Blunsom (2013)**. Recurrent Continuous Translation Models. *EMNLP 2013*. — 신경망만으로 번역하는 초기 시도
- **Cho, van Merriënboer, Gulcehre, Bahdanau, Bougares, Schwenk & Bengio (2014)**. [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078). *EMNLP 2014*. — GRU와 RNN 인코더-디코더 제안
- **Sutskever, Vinyals & Le (2014)**. [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215). *NeurIPS 2014*. — LSTM 인코더-디코더(Seq2Seq)로 신경망 기계 번역의 문을 엶
- **Bengio, Vinyals, Jaitly & Shazeer (2015)**. [Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks](https://arxiv.org/abs/1506.03099). *NeurIPS 2015*. — 티처 포싱의 노출 편향을 줄이는 방법
- **Wu et al. (2016)**. [Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation](https://arxiv.org/abs/1609.08144). *arXiv*. — 구글 번역을 신경망 기계 번역으로 전환한 GNMT

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_seq2seq.ipynb](01_build_seq2seq.ipynb) | 만들기 | **Seq2Seq 번역 모델 직접 만들기** — 한영 병렬 말뭉치 준비와 토큰화 / GRU 인코더와 디코더 구현 / 티처 포싱으로 학습 / 그리디 디코딩과 빔 서치 구현 / BLEU로 평가 |
| [02_lab_bottleneck.ipynb](02_lab_bottleneck.ipynb) | 실험 | **고정 길이 벡터 병목 관찰하기** — 입력 길이별로 테스트 문장 나누기 / 길이별 BLEU 측정과 그래프 / 왜 긴 문장에서 무너지는가: 문맥 벡터 하나의 한계 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 메모지 한 장만 들고 통역하는 통역사
- 가운데가 좁은 병 모양으로 그린 인코더-디코더
- 티처 포싱(정답을 입력)과 자기 출력 입력 비교
- 빔 서치 후보 트리
- 입력 길이가 길어질수록 떨어지는 BLEU 그래프

## 새로 나오는 용어

기계 번역(Machine Translation) · 병렬 말뭉치(Parallel Corpus) · 시퀀스-투-시퀀스(Sequence-to-Sequence, Seq2Seq) · 인코더(Encoder) · 디코더(Decoder) · 문맥 벡터(Context Vector) · 티처 포싱(Teacher Forcing) · 노출 편향(Exposure Bias) · 그리디 디코딩(Greedy Decoding) · 빔 서치(Beam Search) · BLEU(Bilingual Evaluation Understudy) · 병목(Bottleneck)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

디코더가 단어를 하나 쓸 때마다 입력 문장에서 '지금 필요한 부분'을 다시 들여다볼 수 있다면 어떨까요?

→ 다음: [1.8 어디를 볼 것인가 — 어텐션](../ch08-attention/README.md)
