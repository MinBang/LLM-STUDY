# 1부 이미지 — 트랜스포머, 눈을 뜨다

> [2막](../README.md) › 1부 이미지

이미지가 숫자 격자라는 사실에서 출발해 CNN을 이해하고, 이미지를 단어처럼 다루는 ViT, 정답 없이 배우는 MAE와 DINO, 이미지와 말을 같은 공간에 놓는 CLIP까지 나아갑니다.

## 장 목록

| 장 | 제목 | 실습 노트북 | 1막과의 연결 |
|---|---|---|---|
| 2.1 | [이미지를 숫자로 — 픽셀, 합성곱, ResNet](ch01-images-as-numbers/README.md) | [01_build_cnn.ipynb](ch01-images-as-numbers/01_build_cnn.ipynb)<br>[02_lab_residual_depth.ipynb](ch01-images-as-numbers/02_lab_residual_depth.ipynb)<br>[03_use_pretrained_resnet.ipynb](ch01-images-as-numbers/03_use_pretrained_resnet.ipynb) | 신경망과 역전파(1.3), 잔차 연결(1.10) |
| 2.2 | [16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](ch02-vision-transformer/README.md) | [01_build_vit.ipynb](ch02-vision-transformer/01_build_vit.ipynb)<br>[02_lab_data_vs_bias.ipynb](ch02-vision-transformer/02_lab_data_vs_bias.ipynb)<br>[03_use_pretrained_vit.ipynb](ch02-vision-transformer/03_use_pretrained_vit.ipynb) | 토큰과 위치 임베딩(1.2, 1.10), 트랜스포머 인코더(1.10), [CLS] 토큰(1.11), 합성곱과 관통 과제 도구(2.1) |
| 2.3 | [가려진 그림 맞히기 — 비전 자기지도 학습](ch03-self-supervised-vision/README.md) | [01_build_mini_mae.ipynb](ch03-self-supervised-vision/01_build_mini_mae.ipynb)<br>[02_lab_mask_ratio.ipynb](ch03-self-supervised-vision/02_lab_mask_ratio.ipynb)<br>[03_use_dinov2_features.ipynb](ch03-self-supervised-vision/03_use_dinov2_features.ipynb) | 자기지도 학습과 마스크 언어 모델링(1.11), 미세조정(1.11), ViT와 관통 과제 2회차(2.2), 지식 증류(2.2) |
| 2.4 | [그림과 말을 잇다 — CLIP](ch04-clip/README.md) | [01_build_mini_clip.ipynb](ch04-clip/01_build_mini_clip.ipynb)<br>[02_lab_temperature.ipynb](ch04-clip/02_lab_temperature.ipynb)<br>[03_use_pretrained_clip.ipynb](ch04-clip/03_use_pretrained_clip.ipynb) | 임베딩 공간과 코사인 유사도(1.4), 소프트맥스와 교차 엔트로피(1.3), 온도(1.5), [CLS]와 인코더 블록(1.10, 1.11), ViT(2.2), 대조 학습(2.3) |

## 이 부를 마치면

- 이미지를 텐서로 다루고 CNN과 ViT를 직접 구현해 비교할 수 있습니다.
- 정답 없이 그림만으로 배우는 자기지도 학습을 MAE로 구현하고, DINO의 원리를 설명할 수 있습니다.
- CLIP으로 제로샷 분류와 이미지 검색을 할 수 있습니다.
