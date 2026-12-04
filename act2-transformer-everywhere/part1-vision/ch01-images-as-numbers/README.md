# 2.1 이미지를 숫자로 — 픽셀, 합성곱, ResNet

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [1부 이미지](../README.md) › 2.1  
> 이전: [2.0 프롤로그 — 모든 것은 토큰이다](../../ch00-prologue-everything-is-a-token/README.md) · 다음: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../ch02-vision-transformer/README.md)

**한 줄 요약** — 이미지가 숫자 격자라는 사실에서 출발해 합성곱 신경망(CNN)의 원리를 배우고, 트랜스포머 이전 비전 분야의 강자였던 ResNet까지 살펴봅니다. ViT를 이해하기 위한 비교 기준을 세우는 장입니다.

**비유로 먼저 보기** — 합성곱 필터는 손전등입니다. 작은 손전등으로 그림을 한 칸씩 비추며 '여기 세로줄이 있나?', '여기 동그라미가 있나?'를 찾습니다. 층이 깊어질수록 선 → 모양 → 물체처럼 점점 큰 것을 알아봅니다.

**1막과의 연결** — 신경망과 역전파(1.3), 잔차 연결(1.10)

## 이 장에서 던지는 질문

- 컴퓨터에게 사진은 어떻게 보일까요?
- 고양이가 사진 왼쪽에 있든 오른쪽에 있든 같은 고양이라는 것을 어떻게 알까요?
- 층을 깊게 쌓으면 왜 오히려 학습이 잘 안 될까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 이미지를 (채널, 높이, 너비) 텐서로 다룰 수 있습니다.
- 합성곱, 스트라이드, 패딩, 풀링, 수용 영역을 설명하고 출력 크기를 계산할 수 있습니다.
- CNN의 귀납 편향(지역성, 가중치 공유)을 설명할 수 있습니다.
- LeNet → AlexNet → ResNet의 흐름과 잔차 연결이 깊은 학습을 가능하게 한 이유를 설명할 수 있습니다.
- CIFAR-10 분류 CNN을 만들고, 사전학습 ResNet으로 전이 학습을 할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.0 프롤로그 — 모든 것은 토큰이다](../../ch00-prologue-everything-is-a-token/README.md), [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../../../act1-nlp-to-transformer/ch03-neural-network-basics/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 합성곱, 텐서와 shape, 행렬과 행렬 곱

## 이야기 흐름

1. 픽셀과 채널: 이미지는 숫자 격자
2. 완전 연결 층으로 이미지를 보면 생기는 문제: 파라미터 폭발과 위치 민감성
3. 합성곱: 작은 필터로 훑기(3×3 손 계산)
4. 패딩, 스트라이드, 풀링, 출력 크기 계산
5. 수용 영역: 깊이 갈수록 넓게 본다
6. 계보: LeNet(1998) → AlexNet(2012, 딥러닝 붐의 시작) → VGG → ResNet(2015)
7. 잔차 연결: 1.10에서 본 그 아이디어의 원조
8. 데이터 증강
9. 실전: CIFAR-10 CNN과 사전학습 ResNet 미세조정

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 합성곱(정확히는 교차 상관)**

```math
(X * K)[i, j] = \sum_{m}\sum_{n} X[i+m,\, j+n]\; K[m, n]
```

필터 K를 이미지 위에 겹쳐 놓고, 겹친 칸끼리 곱해서 모두 더합니다. 필터를 한 칸씩 옮기며 반복합니다.

**② 출력 크기**

```math
H_{\text{out}} = \left\lfloor \frac{H + 2P - K}{S} \right\rfloor + 1
```

입력 크기 H, 패딩 P, 필터 크기 K, 스트라이드 S로 출력 크기를 계산합니다.

**③ 잔차 블록**

```math
\mathbf{y} = F(\mathbf{x}) + \mathbf{x}
```

층이 '전체'를 배우는 대신 '입력에서 고칠 부분(잔차)'만 배우게 합니다. 필요 없으면 F를 0에 가깝게 배워 입력을 그대로 넘기기 쉬우므로, 깊게 쌓아도 성능이 잘 떨어지지 않습니다.

## 핵심 논문과 자료

- **LeCun, Bottou, Bengio & Haffner (1998)**. Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*. — LeNet. 합성곱 신경망의 원형
- **Deng et al. (2009)**. ImageNet: A Large-Scale Hierarchical Image Database. *CVPR 2009*. — 딥러닝 붐의 연료가 된 대규모 이미지 데이터셋
- **Krizhevsky, Sutskever & Hinton (2012)**. ImageNet Classification with Deep Convolutional Neural Networks. *NeurIPS 2012*. — AlexNet. GPU로 학습한 CNN이 ImageNet을 압도하며 딥러닝 시대를 엶
- **Zeiler & Fergus (2013)**. [Visualizing and Understanding Convolutional Networks](https://arxiv.org/abs/1311.2901). *ECCV 2014*. — CNN의 층별 특징을 시각화
- **Simonyan & Zisserman (2014)**. [Very Deep Convolutional Networks for Large-Scale Image Recognition](https://arxiv.org/abs/1409.1556). *ICLR 2015*. — VGG. 작은 3×3 필터를 깊게 쌓기
- **He, Zhang, Ren & Sun (2015)**. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR 2016*. — 잔차 연결로 아주 깊은 신경망 학습을 가능하게 한 ResNet

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_cnn.ipynb](01_build_cnn.ipynb) | 만들기 | **합성곱 신경망 직접 만들기** — 이미지를 텐서로 불러오고 채널별로 보기 / 합성곱을 반복문으로 직접 구현하고 nn.Conv2d와 비교 / CIFAR-10 분류 CNN 학습 / 필터와 특징 맵 시각화 / 잔차 블록 추가 전후 비교 |
| [02_use_pretrained_resnet.ipynb](02_use_pretrained_resnet.ipynb) | 가져다 쓰기 | **사전학습 ResNet 써 보기** — torchvision 사전학습 ResNet으로 이미지 분류 / 적은 데이터로 전이 학습(마지막 층만 바꾸기) |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 숫자 격자로 본 사진
- 손전등 필터가 이미지를 훑는 단계별 그림
- 층별로 배운 특징: 선 → 모양 → 물체
- 층이 깊어질수록 넓어지는 수용 영역
- 잔차 블록의 '지름길'

## 새로 나오는 용어

픽셀(Pixel) · 채널(Channel) · 합성곱(Convolution) · 필터(Filter, Kernel) · 특징 맵(Feature Map) · 스트라이드(Stride) · 풀링(Pooling) · 수용 영역(Receptive Field) · 지역성(Locality) · 데이터 증강(Data Augmentation)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

CNN은 '가까운 픽셀끼리 관련 있다'는 가정 덕분에 적은 데이터로도 잘 배웁니다. 이 가정을 버리고 이미지를 단어처럼 나열하면 어떻게 될까요?

→ 다음: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../ch02-vision-transformer/README.md)
