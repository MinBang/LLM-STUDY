# 2막. 트랜스포머, 언어를 넘어서

> **2막의 목표**: 트랜스포머가 이미지·음성·생성 분야에서 어떻게 쓰이는지 이해하고, 1막에서 만든 부품으로 각 분야의 대표 모델을 직접 조립하는 것.

## 2막의 이야기

트랜스포머는 '토큰의 나열'을 다루는 기계입니다. 그렇다면 토큰이 꼭 단어일 필요가 있을까요? 2020년, 이미지를 16×16 픽셀 크기의 조각으로 잘라 단어처럼 나열한 ViT가 등장했고, 같은 해 소리를 가리고 맞히는 wav2vec 2.0이 나왔습니다. 다음 토큰 예측을 극한까지 키운 GPT는 대화하는 AI가 되었고, 그림을 그리는 확산 모델의 심장도 트랜스포머로 바뀌었습니다. 2막은 이 흐름을 **이미지, 음성, 생성**의 세 부로 나눠 따라가고, 마지막에 모두를 하나로 잇습니다.

## 구성

- **프롤로그** [2.0 프롤로그 — 모든 것은 토큰이다](ch00-prologue-everything-is-a-token/README.md)
- **[1부 이미지](part1-vision/README.md)** — 2.1 ~ 2.4: CNN에서 ViT로, 자기지도 학습, 이미지와 언어의 만남
- **[2부 음성](part2-speech/README.md)** — 2.5 ~ 2.7: 소리를 숫자로, 듣는 트랜스포머, 말하는 트랜스포머
- **[3부 생성](part3-generation/README.md)** — 2.8 ~ 2.12: GPT, 현대 LLM, AI 정렬, 효율적 미세조정과 RAG, 이미지 생성
- **에필로그** [2.13 에필로그 — 하나의 모델, 모든 감각: 멀티모달](ch13-epilogue-multimodal/README.md)

## 장 목록

| 장 | 제목 | 실습 노트북 | 1막과의 연결 |
|---|---|---|---|
| 2.0 | [프롤로그 — 모든 것은 토큰이다](ch00-prologue-everything-is-a-token/README.md) | [01_lab_everything_is_a_token.ipynb](ch00-prologue-everything-is-a-token/01_lab_everything_is_a_token.ipynb) | 토큰화(1.2), 트랜스포머 인코더(1.10), 사전학습(1.11) |
| 2.1 | [이미지를 숫자로 — 픽셀, 합성곱, ResNet](part1-vision/ch01-images-as-numbers/README.md) | [01_build_cnn.ipynb](part1-vision/ch01-images-as-numbers/01_build_cnn.ipynb)<br>[02_use_pretrained_resnet.ipynb](part1-vision/ch01-images-as-numbers/02_use_pretrained_resnet.ipynb) | 신경망과 역전파(1.3), 잔차 연결(1.10) |
| 2.2 | [16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](part1-vision/ch02-vision-transformer/README.md) | [01_build_vit.ipynb](part1-vision/ch02-vision-transformer/01_build_vit.ipynb)<br>[02_use_pretrained_vit.ipynb](part1-vision/ch02-vision-transformer/02_use_pretrained_vit.ipynb) | 토큰과 위치 임베딩(1.2, 1.10), 트랜스포머 인코더(1.10), [CLS] 토큰(1.11) |
| 2.3 | [가려진 그림 맞히기 — 비전 자기지도 학습](part1-vision/ch03-self-supervised-vision/README.md) | [01_build_mini_mae.ipynb](part1-vision/ch03-self-supervised-vision/01_build_mini_mae.ipynb)<br>[02_use_dinov2_features.ipynb](part1-vision/ch03-self-supervised-vision/02_use_dinov2_features.ipynb) | 마스크 언어 모델링(1.11), ViT(2.2) |
| 2.4 | [그림과 말을 잇다 — CLIP](part1-vision/ch04-clip/README.md) | [01_build_mini_clip.ipynb](part1-vision/ch04-clip/01_build_mini_clip.ipynb)<br>[02_use_pretrained_clip.ipynb](part1-vision/ch04-clip/02_use_pretrained_clip.ipynb) | 임베딩 공간과 코사인 유사도(1.2, 1.4), 소프트맥스와 교차 엔트로피(1.3), ViT(2.2) |
| 2.5 | [소리를 숫자로 — 디지털 오디오와 스펙트로그램](part2-speech/ch05-audio-as-numbers/README.md) | [01_build_spectrogram.ipynb](part2-speech/ch05-audio-as-numbers/01_build_spectrogram.ipynb)<br>[02_build_keyword_spotting.ipynb](part2-speech/ch05-audio-as-numbers/02_build_keyword_spotting.ipynb) | 벡터와 행렬(1.3), 사인·코사인(1.10 위치 인코딩), 패치 토큰화(2.2) |
| 2.6 | [듣는 트랜스포머 — 음성 인식(ASR)](part2-speech/ch06-speech-recognition/README.md) | [01_build_ctc_asr.ipynb](part2-speech/ch06-speech-recognition/01_build_ctc_asr.ipynb)<br>[02_use_whisper.ipynb](part2-speech/ch06-speech-recognition/02_use_whisper.ipynb) | Seq2Seq와 인코더-디코더(1.7, 1.10), 마스크 언어 모델링(1.11), 대조 학습(2.4) |
| 2.7 | [말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](part2-speech/ch07-speech-synthesis/README.md) | [01_build_vector_quantization.ipynb](part2-speech/ch07-speech-synthesis/01_build_vector_quantization.ipynb)<br>[02_use_tts_and_codec.ipynb](part2-speech/ch07-speech-synthesis/02_use_tts_and_codec.ipynb) | 자기회귀 생성(1.7), 트랜스포머(1.10), 멜 스펙트로그램(2.5), GPT(2.8 예고) |
| 2.8 | [다음 토큰을 맞혀라 — GPT와 언어 생성](part3-generation/ch08-gpt/README.md) | [01_build_mini_gpt.ipynb](part3-generation/ch08-gpt/01_build_mini_gpt.ipynb)<br>[02_use_pretrained_llm.ipynb](part3-generation/ch08-gpt/02_use_pretrained_llm.ipynb) | 언어 모델(1.1), 인과 마스크(1.9), 디코더 블록(1.10), GPT-1(1.11) |
| 2.9 | [오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](part3-generation/ch09-modern-llm-architecture/README.md) | [01_build_modern_llm.ipynb](part3-generation/ch09-modern-llm-architecture/01_build_modern_llm.ipynb)<br>[02_use_model_configs.ipynb](part3-generation/ch09-modern-llm-architecture/02_use_model_configs.ipynb) | 트랜스포머 부품 전체(1.9, 1.10), 미니 GPT(2.8) |
| 2.10 | [사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](part3-generation/ch10-instruction-tuning-and-alignment/README.md) | [01_build_sft_and_dpo.ipynb](part3-generation/ch10-instruction-tuning-and-alignment/01_build_sft_and_dpo.ipynb)<br>[02_use_trl.ipynb](part3-generation/ch10-instruction-tuning-and-alignment/02_use_trl.ipynb) | 미세조정(1.11), 교차 엔트로피(1.3), 미니 GPT(2.8) |
| 2.11 | [적은 자원으로 고쳐 쓰기 — LoRA와 RAG](part3-generation/ch11-lora-and-rag/README.md) | [01_build_lora.ipynb](part3-generation/ch11-lora-and-rag/01_build_lora.ipynb)<br>[02_use_peft_and_rag.ipynb](part3-generation/ch11-lora-and-rag/02_use_peft_and_rag.ipynb) | 행렬 곱(1.3), 임베딩과 코사인 유사도(1.4), 대조 학습(2.4), 미니 GPT(2.8) |
| 2.12 | [그림을 그리는 트랜스포머 — 확산 모델과 DiT](part3-generation/ch12-image-generation/README.md) | [01_build_mini_dit.ipynb](part3-generation/ch12-image-generation/01_build_mini_dit.ipynb)<br>[02_use_diffusers.ipynb](part3-generation/ch12-image-generation/02_use_diffusers.ipynb) | ViT(2.2), CLIP(2.4), 층 정규화(1.10), 크로스 어텐션(1.10) |
| 2.13 | [에필로그 — 하나의 모델, 모든 감각: 멀티모달](ch13-epilogue-multimodal/README.md) | [01_build_mini_vlm.ipynb](ch13-epilogue-multimodal/01_build_mini_vlm.ipynb)<br>[02_use_pretrained_vlm.ipynb](ch13-epilogue-multimodal/02_use_pretrained_vlm.ipynb) | 강의 전체: 토큰(1.2), 트랜스포머(1.10), ViT(2.2), CLIP(2.4), GPT(2.8), AI 정렬(2.10) |

## 부품 재사용 지도

2막에서는 새로 만들기보다 **이미 만든 부품을 다시 조립**하는 일이 많습니다. 완성한 부품은 저장소의 `llmstudy/` 패키지에 모아 두고 뒤 장에서 불러다 씁니다.

| 부품 | 만든 곳 | 다시 쓰는 곳 |
|---|---|---|
| BPE 토크나이저 | [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [2.8](part3-generation/ch08-gpt/README.md) |
| 학습 루프 | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 이후 모든 장 |
| 멀티헤드 어텐션 | [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md) | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md), 이후 모든 트랜스포머 |
| 트랜스포머 인코더 | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md) | [2.0](ch00-prologue-everything-is-a-token/README.md), [2.2](part1-vision/ch02-vision-transformer/README.md), [2.5](part2-speech/ch05-audio-as-numbers/README.md), [2.6](part2-speech/ch06-speech-recognition/README.md) |
| 트랜스포머 디코더 블록 | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md) | [2.8](part3-generation/ch08-gpt/README.md) |
| ViT | [2.2](part1-vision/ch02-vision-transformer/README.md) | [2.3](part1-vision/ch03-self-supervised-vision/README.md), [2.4](part1-vision/ch04-clip/README.md), [2.12](part3-generation/ch12-image-generation/README.md) |
| CLIP | [2.4](part1-vision/ch04-clip/README.md) | [2.12](part3-generation/ch12-image-generation/README.md), [2.13](ch13-epilogue-multimodal/README.md) |
| 미니 GPT | [2.8](part3-generation/ch08-gpt/README.md) | [2.9](part3-generation/ch09-modern-llm-architecture/README.md), [2.11](part3-generation/ch11-lora-and-rag/README.md), [2.13](ch13-epilogue-multimodal/README.md) |

## 실행 환경 안내

- **만들기** 노트북은 작은 데이터로 설계해 CPU 또는 Colab 무료 GPU에서 돌아가도록 합니다.
- **가져다 쓰기** 노트북 중 대형 모델을 쓰는 장(2.10 AI 정렬, 2.11 LoRA·RAG, 2.12 이미지 생성, 2.13 멀티모달)은 GPU를 권장합니다.

← 이전: [1막. 단어에서 트랜스포머까지](../act1-nlp-to-transformer/README.md)
