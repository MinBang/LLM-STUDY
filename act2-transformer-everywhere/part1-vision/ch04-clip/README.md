# 2.4 그림과 말을 잇다 — CLIP

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [1부 이미지](../README.md) › 2.4  
> 이전: [2.3 가려진 그림 맞히기 — 비전 자기지도 학습](../ch03-self-supervised-vision/README.md) · 다음: [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../../part2-speech/ch05-audio-as-numbers/README.md)

**한 줄 요약** — 인터넷에서 모은 이미지-설명 쌍 4억 개로 이미지와 문장을 같은 공간에 놓는 CLIP을 배웁니다. 대조 학습의 원리를 익히고, 따로 배운 적 없는 분류를 해내는 제로샷 능력을 확인합니다.

**비유로 먼저 보기** — CLIP은 사진과 설명 카드의 짝을 맞추는 카드 게임입니다. 한 묶음 안에서 진짜 짝끼리는 가깝게, 엉뚱한 짝끼리는 멀리 놓는 연습을 반복하면, 사진과 말이 같은 지도 위에 자리 잡습니다.

**1막과의 연결** — 임베딩 공간과 코사인 유사도(1.2, 1.4), 소프트맥스와 교차 엔트로피(1.3), ViT(2.2)

## 이 장에서 던지는 질문

- 이미지와 문장을 어떻게 서로 '비교'할 수 있을까요?
- 정해진 클래스 목록 없이도 분류할 수 있을까요?
- 1.4의 단어 임베딩과 CLIP의 임베딩은 어떤 점이 닮았을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 이미지 인코더, 텍스트 인코더, 공유 임베딩 공간으로 이루어진 CLIP 구조를 설명할 수 있습니다.
- 대조 학습과 InfoNCE 손실을 배치 안의 N×N 유사도 행렬로 설명할 수 있습니다.
- 온도(τ)의 역할을 설명할 수 있습니다.
- 제로샷 분류를 '프롬프트 문장과의 유사도 비교'로 구현할 수 있습니다.
- 미니 CLIP을 직접 학습하고, 사전학습 CLIP으로 이미지 검색과 분류를 할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../ch02-vision-transformer/README.md), [1.4 단어의 뜻을 벡터로 — 단어 임베딩](../../../act1-nlp-to-transformer/ch04-word-embedding/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 내적과 코사인 유사도, 노름(벡터의 길이), 시그모이드·tanh·소프트맥스, 엔트로피와 교차 엔트로피

## 이야기 흐름

1. 두 세계를 잇기: 멀티모달의 첫걸음
2. 두 개의 인코더: 이미지(ViT 또는 ResNet)와 텍스트(트랜스포머)
3. 대조 학습: 짝은 가깝게, 짝이 아니면 멀게
4. N×N 유사도 행렬과 대칭 교차 엔트로피
5. 온도: 확률 분포를 날카롭게 또는 부드럽게
6. 제로샷 분류: "a photo of a {고양이}" — 프롬프트 설계의 시작
7. 응용: 이미지 검색, 그리고 이미지 생성의 조건(2.12 예고)
8. 한계와 사회적 편향

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 정규화된 임베딩과 유사도**

```math
\mathbf{u}_i = \frac{f(I_i)}{\lVert f(I_i) \rVert}, \quad \mathbf{v}_j = \frac{g(T_j)}{\lVert g(T_j) \rVert}, \qquad s_{ij} = \frac{\mathbf{u}_i \cdot \mathbf{v}_j}{\tau}
```

이미지와 문장을 길이 1인 벡터로 만든 뒤 내적(= 코사인 유사도)을 온도 τ로 나눕니다.

**② InfoNCE(이미지 → 텍스트 방향)**

```math
L_{I \to T} = -\frac{1}{N}\sum_{i=1}^{N} \log \frac{\exp(s_{ii})}{\sum_{j=1}^{N}\exp(s_{ij})}, \qquad L = \frac{1}{2}\left(L_{I \to T} + L_{T \to I}\right)
```

N×N 유사도 행렬의 각 행에서 '대각선이 정답'인 N지선다 분류 문제를 풉니다. 열 방향(텍스트 → 이미지)도 똑같이 풀어 평균 냅니다.

**③ 제로샷 분류**

```math
\hat{y} = \arg\max_{k} \; \mathbf{u} \cdot \mathbf{v}_k
```

클래스 이름마다 "a photo of a {클래스}" 같은 문장을 만들어 임베딩(v_k)한 뒤, 이미지 임베딩(u)과 가장 가까운 문장을 고릅니다.

## 핵심 논문과 자료

- **van den Oord, Li & Vinyals (2018)**. [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748). *arXiv*. — InfoNCE 손실 제안
- **Jia et al. (2021)**. [Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision](https://arxiv.org/abs/2102.05918). *ICML 2021*. — ALIGN. 잡음 많은 대규모 데이터로 CLIP식 학습
- **Radford et al. (2021)**. [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). *ICML 2021*. — CLIP. 이미지-텍스트 4억 쌍으로 대조 학습, 제로샷 분류
- **Zhai, Mustafa, Kolesnikov & Beyer (2023)**. [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343). *ICCV 2023*. — SigLIP. 소프트맥스 대신 시그모이드로 쌍별 학습

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_mini_clip.ipynb](01_build_mini_clip.ipynb) | 만들기 | **미니 CLIP 직접 만들기** — 작은 이미지-캡션 데이터 준비 / 이미지 인코더와 텍스트 인코더 구성 / InfoNCE 손실 구현 / 학습과 유사도 행렬 시각화 / 제로샷 분류 시험 |
| [02_use_pretrained_clip.ipynb](02_use_pretrained_clip.ipynb) | 가져다 쓰기 | **사전학습 CLIP 써 보기** — 사전학습 CLIP(다국어·한국어 지원 모델 포함) 불러오기 / 한국어 문장으로 이미지 검색 / 프롬프트 문구에 따른 제로샷 분류 성능 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 사진과 설명 카드 짝 맞추기
- 두 인코더 → 하나의 공유 공간
- 대각선이 강조된 N×N 유사도 행렬
- 온도에 따라 날카로워지고 부드러워지는 분포
- 제로샷 분류의 흐름

## 새로 나오는 용어

멀티모달(Multimodal) · 대조 학습(Contrastive Learning) · InfoNCE(InfoNCE Loss) · 온도(Temperature) · 제로샷(Zero-shot) · 공유 임베딩 공간(Shared Embedding Space) · 프롬프트(Prompt)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

이제 귀로 넘어갑니다. 소리는 1초에 16,000개나 되는 숫자가 한 줄로 늘어선 아주 긴 배열입니다. 소리를 트랜스포머가 읽을 수 있는 토큰으로 만들려면 먼저 소리가 무엇인지부터 알아야 합니다.

→ 다음: [2.5 소리를 숫자로 — 디지털 오디오와 스펙트로그램](../../part2-speech/ch05-audio-as-numbers/README.md)
