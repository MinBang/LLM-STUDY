# 2.3 가려진 그림 맞히기 — 비전 자기지도 학습

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [1부 이미지](../README.md) › 2.3  
> 이전: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../ch02-vision-transformer/README.md) · 다음: [2.4 그림과 말을 잇다 — CLIP](../ch04-clip/README.md)

**한 줄 요약** — 레이블 없이 이미지만으로 학습하는 방법을 배웁니다. BERT의 빈칸 채우기를 이미지로 옮긴 MAE와, 스스로를 가르치는 DINO를 살펴봅니다.

**비유로 먼저 보기** — MAE는 그림의 75%를 포스트잇으로 가리고 남은 25%만 보고 전체를 그려 내는 연습입니다. 이 연습을 많이 하면 '그림이 대체로 어떻게 생겼는지'를 깊이 이해하게 됩니다.

**1막과의 연결** — 마스크 언어 모델링(1.11), ViT(2.2)

## 이 장에서 던지는 질문

- 사람이 일일이 '고양이', '개' 레이블을 달지 않아도 배울 수 있을까요?
- 문장에서는 15%만 가렸는데, 이미지에서는 왜 75%나 가릴까요?
- 정답 없이 배운 특징이 실제로 쓸모가 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 자기지도 학습의 두 갈래(복원형, 대조·증류형)를 구분할 수 있습니다.
- MAE의 비대칭 인코더-디코더 구조와 높은 마스킹 비율의 이유를 설명할 수 있습니다.
- DINO의 교사-학생 자기 증류를 직관적으로 설명할 수 있습니다.
- 선형 탐사와 최근접 이웃 검색으로 학습된 표현을 평가할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../ch02-vision-transformer/README.md), [1.11 사전학습의 시대 — ELMo, GPT, BERT](../../../act1-nlp-to-transformer/ch11-pretrained-language-models/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 노름(벡터의 길이), 지수 이동 평균, 엔트로피와 교차 엔트로피

## 이야기 흐름

1. 레이블은 비싸다: 자기지도 학습이 필요한 이유
2. BERT에서 BEiT로: 이미지 토큰을 맞히기
3. MAE: 픽셀을 복원하라
4. 마스킹 비율: 언어 15%와 이미지 75% — 정보 밀도의 차이
5. 비대칭 구조: 보이는 패치만 인코더에 넣어 계산 아끼기
6. DINO: 학생이 교사를 따라 하는 자기 증류, 그리고 저절로 나타나는 물체 분할
7. 평가 방법: 선형 탐사와 최근접 이웃 검색
8. 사전학습 특징 활용: DINOv2로 비슷한 이미지 찾기

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① MAE 손실**

```math
L = \frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \lVert \mathbf{x}_i - \hat{\mathbf{x}}_i \rVert^2
```

가려진 패치(M)에서만 원래 픽셀과 복원한 픽셀의 차이를 잽니다.

**② DINO 손실**

```math
L = -\sum_{k} P_t(\mathbf{x})_k \log P_s(\mathbf{x}')_k, \qquad P = \mathrm{softmax}(g(\cdot)/\tau)
```

같은 이미지를 다르게 변형한 두 장면에서, 학생(s)의 출력 분포가 교사(t)의 분포를 따라가도록 학습합니다.

**③ 교사 갱신(지수 이동 평균)**

```math
\theta_t \leftarrow \lambda\,\theta_t + (1 - \lambda)\,\theta_s
```

교사는 기울기로 학습하지 않고, 학생의 가중치를 천천히 따라 움직입니다.

## 핵심 논문과 자료

- **Chen, Kornblith, Norouzi & Hinton (2020)**. [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709). *ICML 2020*. — SimCLR. 같은 이미지의 두 변형을 가깝게 하는 대조 학습
- **Grill et al. (2020)**. [Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning](https://arxiv.org/abs/2006.07733). *NeurIPS 2020*. — BYOL. 음성 예시 없이 교사-학생 구조로 학습
- **Bao, Dong, Piao & Wei (2021)**. [BEiT: BERT Pre-Training of Image Transformers](https://arxiv.org/abs/2106.08254). *ICLR 2022*. — 이미지 토큰을 맞히는 BERT식 사전학습
- **Caron et al. (2021)**. [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294). *ICCV 2021*. — DINO. 자기 증류로 학습한 ViT에서 물체 분할 능력이 저절로 나타남
- **He et al. (2021)**. [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377). *CVPR 2022*. — MAE. 패치 75%를 가리고 복원하는 단순하고 강력한 사전학습
- **Oquab et al. (2023)**. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193). *TMLR 2024*. — 범용으로 쓰는 자기지도 시각 특징

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_mini_mae.ipynb](01_build_mini_mae.ipynb) | 만들기 | **미니 MAE 직접 만들기** — 무작위 패치 마스킹 구현 / 2.2 ViT로 비대칭 인코더-디코더 조립 / 작은 데이터셋으로 사전학습 / 원본·가린 이미지·복원 이미지 비교 / 선형 탐사로 표현 평가 |
| [02_use_dinov2_features.ipynb](02_use_dinov2_features.ipynb) | 가져다 쓰기 | **DINOv2 특징으로 이미지 검색** — 사전학습 DINOv2 불러오기 / 이미지 특징 추출과 유사 이미지 검색 / 패치 특징을 PCA로 색칠해 보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 포스트잇으로 75%를 가린 그림
- BERT의 MLM과 MAE를 나란히 놓은 그림
- 비대칭 인코더-디코더 구조
- 원본 / 가림 / 복원 3단 비교
- DINO의 교사-학생 구조

## 새로 나오는 용어

마스크 이미지 모델링(Masked Image Modeling) · 마스킹 비율(Masking Ratio) · 자기 증류(Self-distillation) · 지수 이동 평균(Exponential Moving Average, EMA) · 선형 탐사(Linear Probing) · 표현(Representation)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

지금까지는 이미지만 따로 배웠습니다. 인터넷에는 이미지와 그 설명이 짝지어진 데이터가 넘쳐 납니다. 이미지와 말을 함께 배우면 어떤 일이 가능해질까요?

→ 다음: [2.4 그림과 말을 잇다 — CLIP](../ch04-clip/README.md)
