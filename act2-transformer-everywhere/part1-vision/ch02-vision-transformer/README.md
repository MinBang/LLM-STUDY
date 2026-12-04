# 2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [1부 이미지](../README.md) › 2.2  
> 이전: [2.1 이미지를 숫자로 — 픽셀, 합성곱, ResNet](../ch01-images-as-numbers/README.md) · 다음: [2.3 가려진 그림 맞히기 — 비전 자기지도 학습](../ch03-self-supervised-vision/README.md)

**한 줄 요약** — 이미지를 작은 정사각형 조각(패치)으로 잘라 단어처럼 나열하면, 1막의 트랜스포머 인코더를 거의 그대로 이미지에 쓸 수 있습니다. ViT를 직접 만들고 CNN과 비교합니다.

**비유로 먼저 보기** — 사진을 퍼즐 조각으로 잘라 한 줄로 늘어놓고, 각 조각이 다른 모든 조각과 회의(셀프 어텐션)를 하며 '우리가 함께 무엇을 그리고 있는지' 알아내는 방식입니다.

**1막과의 연결** — 토큰과 위치 임베딩(1.2, 1.10), 트랜스포머 인코더(1.10), [CLS] 토큰(1.11)

## 이 장에서 던지는 질문

- 이미지를 '문장'으로 바꾸려면 무엇을 '단어'로 삼아야 할까요?
- CNN의 가정(지역성)을 버리면 무엇을 얻고 무엇을 잃을까요?
- ViT는 왜 데이터가 아주 많아야 CNN을 이길까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 패치 분할 → 선형 투영 → [CLS] 토큰 → 위치 임베딩으로 이어지는 ViT의 입력 과정을 설명할 수 있습니다.
- 1.10의 트랜스포머 인코더를 재사용해 ViT를 구현할 수 있습니다.
- 데이터 양과 귀납 편향의 관계(작은 데이터는 CNN, 큰 데이터는 ViT)를 실험으로 설명할 수 있습니다.
- DeiT와 Swin Transformer가 ViT의 약점을 어떻게 보완했는지 설명할 수 있습니다.
- 어텐션 롤아웃으로 모델이 어디를 보는지 시각화할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.1 이미지를 숫자로 — 픽셀, 합성곱, ResNet](../ch01-images-as-numbers/README.md), [1.10 어텐션만 있으면 된다 — 트랜스포머 조립하기](../../../act1-nlp-to-transformer/ch10-transformer/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 텐서와 shape, 선형 변환(투영), 합성곱

## 이야기 흐름

1. 이미지를 문장처럼: 패치 = 단어
2. 패치 임베딩: 선형 투영(= 스트라이드가 패치 크기인 합성곱)
3. [CLS] 토큰과 위치 임베딩: BERT에서 빌려 온 아이디어
4. 트랜스포머 인코더: 1막 코드 재사용
5. 결과: 대규모 데이터에서 CNN을 넘어서다
6. 귀납 편향과 데이터 양의 줄다리기
7. DeiT: 적은 데이터로 학습하는 요령(강한 증강, 지식 증류)
8. Swin Transformer: CNN의 장점(지역 창, 계층 구조)을 다시 데려오기
9. 모델은 어디를 볼까: 어텐션 롤아웃
10. 더 나아가: 객체 탐지(DETR)와 분할(SAM)

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① ViT의 입력**

```math
\mathbf{z}_0 = [\mathbf{x}_{\text{cls}};\; \mathbf{x}_p^1E;\; \mathbf{x}_p^2E;\; \dots;\; \mathbf{x}_p^NE] + E_{\text{pos}}, \qquad E \in \mathbb{R}^{(P^2 C) \times D}
```

패치를 한 줄로 편 벡터에 행렬 E를 곱해 D차원 토큰으로 만들고, 맨 앞에 [CLS] 토큰을 붙인 뒤 위치 임베딩을 더합니다.

**② 인코더 블록(Pre-LN)**

```math
\mathbf{z}'_\ell = \mathrm{MSA}(\mathrm{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}, \qquad \mathbf{z}_\ell = \mathrm{MLP}(\mathrm{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell
```

1.10에서 만든 인코더 블록을 Pre-LN 배치로 쓴 것과 같습니다.

**③ 분류**

```math
\mathbf{y} = \mathrm{LN}(\mathbf{z}_L^0)
```

마지막 층의 [CLS] 토큰(0번 자리)을 이미지 전체의 요약으로 보고 분류합니다.

## 핵심 논문과 자료

- **Abnar & Zuidema (2020)**. [Quantifying Attention Flow in Transformers](https://arxiv.org/abs/2005.00928). *ACL 2020*. — 어텐션 롤아웃: 여러 층의 어텐션을 이어 붙여 보기
- **Carion et al. (2020)**. [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872). *ECCV 2020*. — DETR. 트랜스포머로 객체 탐지
- **Dosovitskiy et al. (2020)**. [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929). *ICLR 2021*. — ViT. 이미지 패치를 토큰으로 삼은 순수 트랜스포머
- **Touvron et al. (2020)**. [Training data-efficient image transformers & distillation through attention](https://arxiv.org/abs/2012.12877). *ICML 2021*. — DeiT. 적은 데이터로 ViT 학습하기
- **Liu et al. (2021)**. [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030). *ICCV 2021*. — 지역 창과 계층 구조로 CNN의 장점을 되살린 ViT
- **Kirillov et al. (2023)**. [Segment Anything](https://arxiv.org/abs/2304.02643). *ICCV 2023*. — SAM. 무엇이든 분할하는 범용 분할 모델

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_vit.ipynb](01_build_vit.ipynb) | 만들기 | **ViT 직접 만들기** — 이미지를 패치로 자르고 펼치기 / 패치 임베딩, [CLS] 토큰, 위치 임베딩 구현 / 1.10 인코더를 재사용해 ViT 조립 / CIFAR-10 학습과 2.1 CNN과의 비교 / 학습된 위치 임베딩 시각화 |
| [02_use_pretrained_vit.ipynb](02_use_pretrained_vit.ipynb) | 가져다 쓰기 | **사전학습 ViT 미세조정과 시각화** — 사전학습 ViT 불러오기 / 적은 데이터로 미세조정 / 어텐션 롤아웃으로 모델이 보는 곳 시각화 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 퍼즐 조각처럼 잘라 한 줄로 늘어놓은 이미지
- 패치 분할 → 일렬 배치 → 임베딩
- ViT와 BERT 구조를 나란히 놓은 그림
- 데이터 양에 따라 CNN과 ViT의 성능이 역전되는 그래프
- 어텐션 롤아웃 히트맵

## 새로 나오는 용어

비전 트랜스포머(Vision Transformer, ViT) · 패치 임베딩(Patch Embedding) · 위치 임베딩(Position Embedding) · 지식 증류(Knowledge Distillation) · 어텐션 롤아웃(Attention Rollout)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

ViT는 레이블이 달린 거대한 데이터가 있어야 빛을 봅니다. 레이블 없이 이미지만으로 배울 수는 없을까요? BERT가 빈칸 채우기로 그랬던 것처럼요.

→ 다음: [2.3 가려진 그림 맞히기 — 비전 자기지도 학습](../ch03-self-supervised-vision/README.md)
