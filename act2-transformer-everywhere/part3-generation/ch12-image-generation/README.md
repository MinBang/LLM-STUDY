# 2.12 그림을 그리는 트랜스포머 — 확산 모델과 DiT

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [3부 생성](../README.md) › 2.12  
> 이전: [2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG](../ch11-lora-and-rag/README.md) · 다음: [2.13 에필로그 — 하나의 모델, 모든 감각: 멀티모달](../../ch13-epilogue-multimodal/README.md)

**한 줄 요약** — 노이즈에서 출발해 조금씩 노이즈를 걷어 내며 그림을 완성하는 확산 모델을 배우고, 그 심장부를 U-Net에서 트랜스포머로 바꾼 DiT를 직접 만들어 작은 이미지를 생성합니다.

**비유로 먼저 보기** — 확산 모델은 김 서린 유리창을 닦아 바깥 풍경을 드러내는 일과 같습니다. 학습할 때는 깨끗한 사진에 김이 조금씩 서리는 과정을 보여 주고, 생성할 때는 완전히 김 서린 창을 한 단계에 조금씩 닦아 냅니다. 다만 실제 유리창과 달리 창 너머에 정해진 풍경은 없습니다. 모델은 닦아 내면서 그럴듯한 풍경을 새로 지어냅니다. 텍스트 조건은 '어떤 풍경이 나와야 하는지' 적어 둔 주문서입니다.

**1막과의 연결** — ViT(2.2), CLIP(2.4), 층 정규화(1.10), 크로스 어텐션(1.10)

## 이 장에서 던지는 질문

- 그림을 '생성'한다는 것은 확률로 보면 무슨 뜻일까요?
- 노이즈를 걷어 내는 법만 배웠는데 어떻게 새로운 그림이 나올까요?
- "우주복을 입은 고양이" 같은 문장을 어떻게 그림에 반영할까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 생성 모델의 큰 갈래(VAE, GAN, 자기회귀, 확산)를 비교할 수 있습니다.
- DDPM의 순방향 과정(노이즈 추가)과 역방향 과정(노이즈 제거), 노이즈 예측 손실을 설명할 수 있습니다.
- 잠재 확산이 계산량을 줄이는 방법을 설명할 수 있습니다.
- 크로스 어텐션과 분류기 없는 가이던스(CFG)로 조건부 생성을 설명할 수 있습니다.
- DiT의 구조(패치화, 트랜스포머, adaLN 조건)를 설명하고 미니 DiT를 학습시킬 수 있습니다.
- 플로 매칭의 핵심 아이디어를 설명할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.2 16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](../../part1-vision/ch02-vision-transformer/README.md), [2.4 그림과 말을 잇다 — CLIP](../../part1-vision/ch04-clip/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): 정규 분포, 확률 분포와 샘플링, 기댓값과 분산, KL 발산

## 이야기 흐름

1. 생성 모델이란: 데이터 분포를 배우고 거기서 샘플 뽑기
2. 생성 모델 계보: VAE(2013), GAN(2014), 자기회귀(VQ-VAE + PixelCNN, DALL·E), 확산(2015년 제안, 2020년 DDPM으로 도약)
3. DDPM의 순방향 과정: 노이즈 더하기
4. 역방향 과정: 노이즈 예측 신경망
5. 샘플링 알고리즘
6. 잠재 확산(Stable Diffusion): 압축된 공간에서 그리기
7. 텍스트 조건: 텍스트 인코더와 크로스 어텐션(2.4와 연결)
8. 분류기 없는 가이던스(CFG)
9. DiT: U-Net을 트랜스포머로 — 2.2 ViT의 귀환
10. 플로 매칭과 최신 흐름
11. 실전: 미니 DiT로 Fashion-MNIST 생성, 사전학습 모델로 텍스트-이미지 생성

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① 순방향 과정(한 걸음)**

```math
q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}\left(\mathbf{x}_t;\; \sqrt{1 - \beta_t}\,\mathbf{x}_{t-1},\; \beta_t I\right)
```

이전 이미지를 살짝 줄이고 작은 노이즈를 섞습니다. 이것을 수백~수천 번 반복하면 순수한 노이즈가 됩니다.

**② 순방향 과정(한 번에)**

```math
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, I), \quad \bar{\alpha}_t = \prod_{s=1}^{t}(1 - \beta_s)
```

t번째 단계의 노이즈 낀 이미지를 원본에서 곧바로 만들 수 있어, 학습이 간단해집니다.

**③ 노이즈 예측 손실**

```math
L = \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\left[\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \rVert^2\right]
```

노이즈 낀 이미지를 보고 '섞인 노이즈가 무엇이었는지' 맞히도록 학습합니다.

**④ 분류기 없는 가이던스(CFG)**

```math
\tilde{\boldsymbol{\epsilon}} = \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing) + w\left(\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, c) - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, \varnothing)\right)
```

조건이 있을 때와 없을 때 예측의 차이를 w배로 키워, 조건(문장)을 더 강하게 따르게 합니다.

**⑤ adaLN: 조건으로 정규화 조절하기**

```math
\mathrm{adaLN}(\mathbf{h}, \mathbf{c}) = \boldsymbol{\gamma}(\mathbf{c}) \odot \mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}(\mathbf{c})
```

층 정규화의 γ, β를 고정값 대신 '시간 단계와 클래스'에서 계산해, 조건 정보를 모든 블록에 스며들게 합니다.

**⑥ 플로 매칭(직선 경로)**

```math
\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad \mathbf{v}_\theta(\mathbf{x}_t, t) \approx \mathbf{x}_1 - \mathbf{x}_0
```

노이즈(x_0)에서 데이터(x_1)로 곧게 가는 길 위에서 '어느 방향으로 얼마나 빨리 가야 하는지(속도)'를 학습합니다.

## 핵심 논문과 자료

- **Kingma & Welling (2013)**. [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114). *ICLR 2014*. — VAE. 잠재 공간을 확률적으로 배우는 생성 모델
- **Goodfellow et al. (2014)**. [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661). *NeurIPS 2014*. — GAN. 생성자와 판별자의 경쟁
- **Sohl-Dickstein, Weiss, Maheswaranathan & Ganguli (2015)**. [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585). *ICML 2015*. — 확산 모델의 원형
- **van den Oord, Vinyals & Kavukcuoglu (2017)**. [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937). *NeurIPS 2017*. — VQ-VAE. 이미지를 이산 토큰으로
- **Ho, Jain & Abbeel (2020)**. [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). *NeurIPS 2020*. — DDPM. 노이즈 예측으로 단순해진 확산 모델
- **Song et al. (2020)**. [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456). *ICLR 2021*. — 확산을 연속 시간 확률 미분 방정식으로 통합
- **Ho & Salimans (2021)**. [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598). *NeurIPS 2021 Workshop*. — 분류기 없는 가이던스(CFG)
- **Ramesh et al. (2021)**. [Zero-Shot Text-to-Image Generation](https://arxiv.org/abs/2102.12092). *ICML 2021*. — DALL·E. 이미지 토큰을 GPT처럼 생성
- **Rombach, Blattmann, Lorenz, Esser & Ommer (2021)**. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752). *CVPR 2022*. — 잠재 확산(Stable Diffusion의 기반)
- **Lipman, Chen, Ben-Hamu, Nickel & Le (2022)**. [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). *ICLR 2023*. — 플로 매칭. 노이즈에서 데이터로 가는 속도장을 학습
- **Peebles & Xie (2022)**. [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748). *ICCV 2023*. — DiT. 확산 모델의 U-Net을 트랜스포머로 교체
- **Esser et al. (2024)**. [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206). *ICML 2024*. — Stable Diffusion 3. 플로 매칭 + 트랜스포머

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_mini_dit.ipynb](01_build_mini_dit.ipynb) | 만들기 | **미니 DiT 직접 만들기** — 노이즈 스케줄과 순방향 과정 시각화 / 2.2 ViT를 고쳐 미니 DiT 만들기(adaLN 조건) / Fashion-MNIST로 노이즈 예측 학습 / 샘플링 알고리즘 구현과 생성 과정 시각화 / 클래스 조건과 CFG로 원하는 옷 종류 생성 |
| [02_use_diffusers.ipynb](02_use_diffusers.ipynb) | 가져다 쓰기 | **사전학습 텍스트-이미지 모델 써 보기** — diffusers로 사전학습 모델 불러오기(GPU 권장) / 프롬프트로 이미지 생성 / 단계 수와 가이던스 크기에 따른 결과 비교 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 김 서린 유리창 닦기
- 생성 모델 네 갈래 비교도
- 순방향 과정: 점점 노이즈로 덮이는 이미지
- 역방향 과정: 노이즈에서 그림이 드러나는 과정
- 잠재 확산 구조
- CFG 크기에 따른 결과
- DiT 블록 구조

## 새로 나오는 용어

생성 모델(Generative Model) · 데이터 분포(Data Distribution) · 샘플링(Sampling) · 오토인코더(Autoencoder) · 잠재 공간(Latent Space) · VAE(Variational Autoencoder) · GAN(Generative Adversarial Network) · 확산 모델(Diffusion Model) · 노이즈 스케줄(Noise Schedule) · 잠재 확산(Latent Diffusion) · 분류기 없는 가이던스(Classifier-Free Guidance, CFG) · DiT(Diffusion Transformer) · 플로 매칭(Flow Matching)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

이미지를 보는 눈, 소리를 듣는 귀, 글을 쓰는 손을 모두 갖췄습니다. 마지막으로 이것들을 하나로 이어 봅니다.

→ 다음: [2.13 에필로그 — 하나의 모델, 모든 감각: 멀티모달](../../ch13-epilogue-multimodal/README.md)
