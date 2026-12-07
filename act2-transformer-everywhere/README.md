# 2막. 트랜스포머, 언어를 넘어서

> **2막의 목표**: 트랜스포머가 이미지·음성·생성 분야에서 어떻게 쓰이는지 이해하고, 1막에서 만든 부품으로 각 분야의 대표 모델을 직접 조립하는 것.

## 2막의 이야기

트랜스포머는 '토큰의 나열'을 다루는 기계입니다. 그렇다면 토큰이 꼭 단어일 필요가 있을까요? 2020년, 이미지를 16×16 픽셀 크기의 조각으로 잘라 단어처럼 나열한 ViT가 등장했고, 같은 해 소리를 가리고 맞히는 wav2vec 2.0이 나왔습니다. 다음 토큰 예측을 극한까지 키운 GPT는 대화하는 AI가 되었고, 그림을 그리는 확산 모델의 심장도 트랜스포머로 바뀌었습니다. 2막은 이 흐름을 **이미지, 음성, 생성**의 세 부로 나눠 따라가고, 마지막에 모두를 하나로 잇습니다.

## 2막을 꿰는 숫자 하나 — 7

1막에 두 문장이 있었다면, 2막에는 숫자 하나가 있습니다.

> 손으로 쓴 **7**, 누군가 소리 내어 말한 **"seven"**, 그리고 글자 **'7'**

사람은 셋이 같은 것임을 단번에 압니다. 그런데 컴퓨터가 받는 것은 전혀 다른 숫자 묶음입니다. 손글씨 7은 밝기를 나타내는 숫자 784개(28×28)가 놓인 격자이고, "seven"은 1초 동안 공기의 떨림을 잰 숫자 16,000개의 줄이며, 글자 '7'은 어휘집 속 번호 하나입니다. 모양도, 길이도, 숫자가 뜻하는 것도 다릅니다. 2막은 트랜스포머가 이 셋을 어떻게 받아들이고, 마침내 어떻게 하나로 잇는지를 세 가닥의 실로 따라갑니다.

| 실 | 질문 | 따라가는 장 |
|---|---|---|
| ① 토큰 | 이 감각을 무엇으로 잘라 트랜스포머에 넣을까? | [2.0](ch00-prologue-everything-is-a-token/README.md) 글은 서브워드로, 그림은 조각으로, 소리는 짧은 시간 조각으로 → [2.2](part1-vision/ch02-vision-transformer/README.md) 손글씨 7을 픽셀 조각 16개의 '문장'으로 → [2.5](part2-speech/ch05-audio-as-numbers/README.md) "seven"을 10ms 간격의 프레임 98개로, 다시 4개씩 묶어 40ms 조각 토큰 24개로 → [2.7](part2-speech/ch07-speech-synthesis/README.md) 소리를 낱말처럼 번호가 붙은 토큰으로 → [2.12](part3-generation/ch12-image-generation/README.md) 그림을 그리는 모델도 조각 단위로 → [2.13](ch13-epilogue-multimodal/README.md) 그림·소리·글 토큰이 한 줄에 |
| ② 목표 | 무엇을 맞히게 할까? | 1.11에서 본 대로, 같은 몸통도 무엇을 맞히게 하느냐에 따라 다른 것을 배웁니다. [2.1](part1-vision/ch01-images-as-numbers/README.md)·[2.2](part1-vision/ch02-vision-transformer/README.md) 사람이 단 정답 → [2.3](part1-vision/ch03-self-supervised-vision/README.md) 가린 조각 맞히기(그림판 BERT) → [2.4](part1-vision/ch04-clip/README.md) 그림과 글의 짝 맞히기 → [2.6](part2-speech/ch06-speech-recognition/README.md) 소리에 맞는 글자 맞히기 → [2.8](part3-generation/ch08-gpt/README.md) 다음 토큰 맞히기 → [2.10](part3-generation/ch10-instruction-tuning-and-alignment/README.md) 사람이 더 좋아한 답 맞히기 → [2.12](part3-generation/ch12-image-generation/README.md) 그림에 섞인 노이즈 맞히기(같은 정보라도 원본을 맞히게 하면 작은 모델이 훨씬 잘 배운다) → [2.13](ch13-epilogue-multimodal/README.md) 그림과 소리 뒤에 오는 답 맞히기 |
| ③ 만남 | 그림 7, 소리 "seven", 글자 '7'이 같은 것임을 알 수 있을까? | [2.4](part1-vision/ch04-clip/README.md) 그림과 글을 한 공간에 놓기 → [2.6](part2-speech/ch06-speech-recognition/README.md) 소리를 글로 → [2.7](part2-speech/ch07-speech-synthesis/README.md) 글을 소리로 → [2.12](part3-generation/ch12-image-generation/README.md) 글로 그림을 → [2.13](ch13-epilogue-multimodal/README.md) 하나의 모델이 보고, 듣고, 답하기 |

장마다 끝부분의 '7로 돌아가기'에서 그 장의 모델이 7을 어떻게 다루는지 확인합니다.

## 구성

- **프롤로그** [2.0 프롤로그 — 모든 것은 토큰이다](ch00-prologue-everything-is-a-token/README.md)
- **[1부 이미지](part1-vision/README.md)** — 2.1 ~ 2.4: CNN에서 ViT로, 자기지도 학습, 이미지와 언어의 만남
- **[2부 음성](part2-speech/README.md)** — 2.5 ~ 2.7: 소리를 숫자로, 듣는 트랜스포머, 말하는 트랜스포머
- **[3부 생성](part3-generation/README.md)** — 2.8 ~ 2.12: GPT, 현대 LLM, AI 정렬, 효율적 미세조정과 RAG, 이미지 생성
- **에필로그** [2.13 에필로그 — 하나의 모델, 모든 감각: 멀티모달](ch13-epilogue-multimodal/README.md)

## 장 목록

| 장 | 제목 | 실습 노트북 | 1막과의 연결 |
|---|---|---|---|
| 2.0 | [프롤로그 — 모든 것은 토큰이다](ch00-prologue-everything-is-a-token/README.md) | [01_lab_everything_is_a_token.ipynb](ch00-prologue-everything-is-a-token/01_lab_everything_is_a_token.ipynb)<br>[02_lab_scaling_law.ipynb](ch00-prologue-everything-is-a-token/02_lab_scaling_law.ipynb) | 토큰화(1.2), 글자 언어 모델(1.5), 트랜스포머 인코더(1.10), 사전학습(1.11) |
| 2.1 | [이미지를 숫자로 — 픽셀, 합성곱, ResNet](part1-vision/ch01-images-as-numbers/README.md) | [01_build_cnn.ipynb](part1-vision/ch01-images-as-numbers/01_build_cnn.ipynb)<br>[02_lab_residual_depth.ipynb](part1-vision/ch01-images-as-numbers/02_lab_residual_depth.ipynb)<br>[03_use_pretrained_resnet.ipynb](part1-vision/ch01-images-as-numbers/03_use_pretrained_resnet.ipynb) | 신경망과 역전파(1.3), 잔차 연결(1.10) |
| 2.2 | [16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](part1-vision/ch02-vision-transformer/README.md) | [01_build_vit.ipynb](part1-vision/ch02-vision-transformer/01_build_vit.ipynb)<br>[02_lab_data_vs_bias.ipynb](part1-vision/ch02-vision-transformer/02_lab_data_vs_bias.ipynb)<br>[03_use_pretrained_vit.ipynb](part1-vision/ch02-vision-transformer/03_use_pretrained_vit.ipynb) | 토큰과 위치 임베딩(1.2, 1.10), 트랜스포머 인코더(1.10), [CLS] 토큰(1.11), 합성곱과 관통 과제 도구(2.1) |
| 2.3 | [가려진 그림 맞히기 — 비전 자기지도 학습](part1-vision/ch03-self-supervised-vision/README.md) | [01_build_mini_mae.ipynb](part1-vision/ch03-self-supervised-vision/01_build_mini_mae.ipynb)<br>[02_lab_mask_ratio.ipynb](part1-vision/ch03-self-supervised-vision/02_lab_mask_ratio.ipynb)<br>[03_use_dinov2_features.ipynb](part1-vision/ch03-self-supervised-vision/03_use_dinov2_features.ipynb) | 자기지도 학습과 마스크 언어 모델링(1.11), 미세조정(1.11), ViT와 관통 과제 2회차(2.2), 지식 증류(2.2) |
| 2.4 | [그림과 말을 잇다 — CLIP](part1-vision/ch04-clip/README.md) | [01_build_mini_clip.ipynb](part1-vision/ch04-clip/01_build_mini_clip.ipynb)<br>[02_lab_temperature.ipynb](part1-vision/ch04-clip/02_lab_temperature.ipynb)<br>[03_use_pretrained_clip.ipynb](part1-vision/ch04-clip/03_use_pretrained_clip.ipynb) | 임베딩 공간과 코사인 유사도(1.4), 소프트맥스와 교차 엔트로피(1.3), 온도(1.5), [CLS]와 인코더 블록(1.10, 1.11), ViT(2.2), 대조 학습(2.3) |
| 2.5 | [소리를 숫자로 — 디지털 오디오와 스펙트로그램](part2-speech/ch05-audio-as-numbers/README.md) | [01_build_spectrogram.ipynb](part2-speech/ch05-audio-as-numbers/01_build_spectrogram.ipynb)<br>[02_build_keyword_spotting.ipynb](part2-speech/ch05-audio-as-numbers/02_build_keyword_spotting.ipynb)<br>[03_lab_audio_inputs.ipynb](part2-speech/ch05-audio-as-numbers/03_lab_audio_inputs.ipynb)<br>[04_use_ast.ipynb](part2-speech/ch05-audio-as-numbers/04_use_ast.ipynb) | 내적과 코사인 유사도(1.4), 사인·코사인(1.10 위치 인코딩), 인코더 블록(1.10), 샘플링 레이트와 프레임(2.0), 조각 토큰과 ViT(2.2), 데이터 증강(2.1) |
| 2.6 | [듣는 트랜스포머 — 음성 인식(ASR)](part2-speech/ch06-speech-recognition/README.md) | [01_build_ctc_asr.ipynb](part2-speech/ch06-speech-recognition/01_build_ctc_asr.ipynb)<br>[02_lab_ctc_token_length.ipynb](part2-speech/ch06-speech-recognition/02_lab_ctc_token_length.ipynb)<br>[03_use_wav2vec2.ipynb](part2-speech/ch06-speech-recognition/03_use_wav2vec2.ipynb)<br>[04_use_whisper.ipynb](part2-speech/ch06-speech-recognition/04_use_whisper.ipynb) | Seq2Seq와 인코더-디코더(1.7, 1.10), 그리디 디코딩(1.7), 마스크 언어 모델링과 미세조정(1.11), 로그 멜 스펙트로그램과 시간 조각 토큰(2.5), 대조 학습과 InfoNCE(2.4), 관통 과제 '말한 숫자' 1회차(2.5) |
| 2.7 | [말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](part2-speech/ch07-speech-synthesis/README.md) | [01_build_vector_quantization.ipynb](part2-speech/ch07-speech-synthesis/01_build_vector_quantization.ipynb)<br>[02_build_codec_lm.ipynb](part2-speech/ch07-speech-synthesis/02_build_codec_lm.ipynb)<br>[03_use_tts_and_codec.ipynb](part2-speech/ch07-speech-synthesis/03_use_tts_and_codec.ipynb) | 자기회귀 생성(1.5, 1.7), 인과 마스크(1.9), 트랜스포머(1.10), 멜 스펙트로그램(2.5), 벡터 양자화와 Whisper(2.6), 관통 과제 '말한 숫자' 3회차, GPT(2.8 예고) |
| 2.8 | [다음 토큰을 맞혀라 — GPT와 언어 생성](part3-generation/ch08-gpt/README.md) | [01_build_mini_gpt.ipynb](part3-generation/ch08-gpt/01_build_mini_gpt.ipynb)<br>[02_lab_scaling_law.ipynb](part3-generation/ch08-gpt/02_lab_scaling_law.ipynb)<br>[03_use_pretrained_llm.ipynb](part3-generation/ch08-gpt/03_use_pretrained_llm.ipynb) | 언어 모델(1.1), 인과 마스크(1.9), 디코더 블록(1.10), GPT-1(1.11) |
| 2.9 | [오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](part3-generation/ch09-modern-llm-architecture/README.md) | [01_build_modern_llm.ipynb](part3-generation/ch09-modern-llm-architecture/01_build_modern_llm.ipynb)<br>[02_lab_parts_ablation.ipynb](part3-generation/ch09-modern-llm-architecture/02_lab_parts_ablation.ipynb)<br>[03_use_model_configs.ipynb](part3-generation/ch09-modern-llm-architecture/03_use_model_configs.ipynb) | 트랜스포머 부품 전체(1.9, 1.10), 미니 GPT(2.8) |
| 2.10 | [사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](part3-generation/ch10-instruction-tuning-and-alignment/README.md) | [01_build_sft_and_dpo.ipynb](part3-generation/ch10-instruction-tuning-and-alignment/01_build_sft_and_dpo.ipynb)<br>[02_use_trl.ipynb](part3-generation/ch10-instruction-tuning-and-alignment/02_use_trl.ipynb) | 미세조정(1.11), 교차 엔트로피(1.3), 미니 GPT(2.8) |
| 2.11 | [적은 자원으로 고쳐 쓰기 — LoRA와 RAG](part3-generation/ch11-lora-and-rag/README.md) | [01_build_lora.ipynb](part3-generation/ch11-lora-and-rag/01_build_lora.ipynb)<br>[02_use_peft_and_rag.ipynb](part3-generation/ch11-lora-and-rag/02_use_peft_and_rag.ipynb) | 행렬 곱(1.3), 임베딩과 코사인 유사도(1.4), 대조 학습(2.4), 미니 GPT(2.8) |
| 2.12 | [그림을 그리는 트랜스포머 — 확산 모델과 DiT](part3-generation/ch12-image-generation/README.md) | [01_build_mini_dit.ipynb](part3-generation/ch12-image-generation/01_build_mini_dit.ipynb)<br>[02_use_diffusers.ipynb](part3-generation/ch12-image-generation/02_use_diffusers.ipynb) | ViT(2.2), CLIP(2.4), 층 정규화(1.10), 크로스 어텐션(1.10) |
| 2.13 | [에필로그 — 하나의 모델, 모든 감각: 멀티모달](ch13-epilogue-multimodal/README.md) | [01_build_mini_vlm.ipynb](ch13-epilogue-multimodal/01_build_mini_vlm.ipynb)<br>[02_use_pretrained_vlm.ipynb](ch13-epilogue-multimodal/02_use_pretrained_vlm.ipynb) | 강의 전체: 토큰(1.2), 트랜스포머(1.10), ViT(2.2), CLIP(2.4), 소리 트랜스포머(2.5), GPT(2.8), 지시 학습(2.10) |

## 관통 과제: 같은 문제를 다른 도구로 다시 풀기

1막처럼 2막에서도 같은 과제를 장이 바뀔 때마다 새 도구로 다시 풉니다. 이미지와 음성의 과제는 모두 '7'의 실과 같은 데이터(손글씨 숫자 MNIST, 말한 숫자 Speech Commands)를 씁니다.

| 과제 | 1회차 | 2회차 | 3회차 |
|---|---|---|---|
| 손글씨 숫자 알아보기(MNIST) | [2.1](part1-vision/ch01-images-as-numbers/README.md) 합성곱 신경망(CNN) | [2.2](part1-vision/ch02-vision-transformer/README.md) 비전 트랜스포머(ViT) | [2.3](part1-vision/ch03-self-supervised-vision/README.md) 가린 조각 맞히기로 사전학습한 ViT |
| 말한 숫자 알아듣기(Speech Commands) | [2.5](part2-speech/ch05-audio-as-numbers/README.md) 로그 멜 스펙트로그램 + 작은 트랜스포머(낱말 하나) | [2.6](part2-speech/ch06-speech-recognition/README.md) 숫자 여러 개를 이어 말한 소리 받아쓰기 | [2.7](part2-speech/ch07-speech-synthesis/README.md) 거꾸로, 숫자를 소리로 말하기(코덱 토큰 언어 모델) |
| 언어 모델과 글 생성(1막에서 이어짐) | [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) n-gram | [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md) 글자 단위 RNN | [2.8](part3-generation/ch08-gpt/README.md) 미니 GPT |

회차마다의 기록은 다음과 같습니다.

**손글씨 숫자 알아보기**(시험 그림 10,000장의 정확도. 학습 그림 55,000장의 정답을 모두 쓴 경우 / 숫자마다 100장씩 고른 정답 1,000개만 쓴 경우. 데이터 증강 없이)

- 1회차 [2.1](part1-vision/ch01-images-as-numbers/README.md) 작은 CNN(매개변수 72,666개): **99.51% / 96.89%**. 같은 조건의 완전 연결 신경망(MLP, 269,322개)은 97.80% / 90.02%였습니다. 매개변수가 4분의 1 남짓인데도 틀린 그림이 220장에서 49장으로 줄었고, 정답이 적을수록 차이가 더 벌어집니다. '가까운 픽셀끼리 관련이 깊다'는 가정(귀납 편향)의 힘입니다.
- 2회차 [2.2](part1-vision/ch02-vision-transformer/README.md) 작은 ViT(매개변수 139,018개): **97.32% / 88.20%**. 같은 규칙에서 CNN에, MLP에게도 졌습니다. 그림에 대한 가정이 없어 모든 것을 데이터에서 배워야 하기 때문입니다. 정답이 많을수록, 오래 학습할수록 차이가 줄고(정답 55,000개, 3,900걸음에서 98.50%), 정답 1,000개에서도 데이터 증강과 CNN 선생님이 정답 없는 그림 54,000장에 달아 준 답(의사 레이블)을 보태면 **98.02%**까지 오릅니다.
- 3회차 [2.3](part1-vision/ch03-self-supervised-vision/README.md) MAE로 사전학습한 ViT(2.2와 같은 ViT. 먼저 학습 그림 55,000장으로 정답 없이 가린 조각 맞히기를 학습): **98.36% / 95.15%**. 구조도 정답도 학습 규칙도 그대로이고 출발점만 바뀌었는데, 정답 1,000개에서 7%p 가까이 올랐습니다. 데이터 증강과 긴 학습을 더하면 정답 1,000개로 **97.79%**입니다. 선생님 없이 그림만으로, CNN 선생님의 답을 빌린 2.2의 98.02%에 다가섰습니다.

**말한 숫자 알아듣기**(Speech Commands의 'zero'~'nine', 학습 31,158개. 시험 4,107개는 학습에 없는 241명의 목소리)

- 1회차 [2.5](part2-speech/ch05-audio-as-numbers/README.md) 로그 멜 스펙트로그램 + 작은 트랜스포머(40ms 시간 조각을 토큰으로, 매개변수 146,634개): **96.69%**. 많이 헷갈린 것은 'nine'과 'five', 'one'과 'nine'처럼 모음이나 끝소리가 닮은 낱말끼리였습니다. 같은 시험 데이터로 사전학습 AST(8,540만 개)는 99.25%입니다.
- 2회차 [2.6](part2-speech/ch06-speech-recognition/README.md) 숫자 2~5개를 이어 말한 4초짜리 소리 받아쓰기(시험 문제 1,000개, 학습에 없는 241명의 목소리). 로그 멜 + 작은 트랜스포머 + CTC(40ms 토큰, 매개변수 317,500개): **CER 2.61%, WER 6.29%**, 문제 전체를 맞힌 비율 85.0%. 정렬을 알려 주지 않았는데도 낱말이 들리는 동안에만 글자를 차례로 냈고, 실수는 대부분 'sevn'처럼 글자 한두 개의 철자와 띄어쓰기였습니다. 오디오북으로 미세조정한 wav2vec 2.0(9,440만 개)은 'four'를 'for'로 적는 등 CER 9.41%로 오히려 못했습니다. Whisper base(7,260만 개)는 92.6%를 통째로 맞혔지만, 10개에서 같은 토큰을 끝없이 되풀이해 CER이 72.64%로 치솟았습니다(그 10개를 빼면 2.72%).
- 3회차 [2.7](part2-speech/ch07-speech-synthesis/README.md) 거꾸로, 숫자를 소리로 말하기. 숫자 토큰 다음에 EnCodec 토큰(코드북 2개)을 이어 쓰는 미니 코덱 언어 모델(매개변수 1,077,120개, 녹음 10,000개로 CPU 15분 학습)이 말한 소리 500개를, 사전학습 AST가 **73.2%** 그 숫자로 알아들었습니다(아무렇게나 고르면 10%. 진짜 녹음을 같은 토큰으로 되살린 소리는 97.0%). 온도를 0.6으로 낮추면 대부분 무음을 만들어 27.5%로 떨어졌습니다. 문장을 읽은 녹음으로 배운 영어 MMS-TTS는 숫자 낱말 하나만 읽히면 Whisper가 12.0%만 알아들었지만, 문장 속에서 읽히면 90.0%였습니다.

**언어 모델과 글 생성**(1막에서 이어짐. NSMC 영화 리뷰, 시험 데이터의 글자당 퍼플렉서티, 낮을수록 좋음. 1회차 [1.1](../act1-nlp-to-transformer/ch01-history-of-nlp/README.md) 글자 5-gram 16.89, 2회차 [1.5](../act1-nlp-to-transformer/ch05-rnn/README.md) RNN 17.73)

- 3회차 [2.8](part3-generation/ch08-gpt/README.md) 미니 GPT(블록 4층, 매개변수 1,044,224개, 문맥 길이 128글자, CPU 19분 학습): **14.55**. 1막의 모든 기록을 넘었고, 실제로 쓰는 과거가 RNN의 10~15글자에서 32~64글자로 늘었습니다. 같은 시험 데이터의 첫 1,000개 리뷰로 재면 미니 GPT 14.01, 공개 LLM Qwen2.5-0.5B(매개변수 4억 9,400만 개, 18조 토큰으로 사전학습) 19.47입니다. 470배 넘게 큰 모델도, 영화 리뷰만 배운 작은 모델을 이 데이터에서는 이기지 못했습니다.
- 덤 [2.9](part3-generation/ch09-modern-llm-architecture/README.md) LLaMA식 미니 GPT(RMSNorm, RoPE, SwiGLU, 그룹쿼리 어텐션. 매개변수 960,640개): **13.74**. 2.8과 데이터, 모델 크기, 학습 조건을 모두 같게 두고 부품만 바꿨더니, 매개변수를 8% 덜 쓰고도 0.81 낮아졌습니다.

## 부품 재사용 지도

2막에서는 새로 만들기보다 **이미 만든 부품을 다시 조립**하는 일이 많습니다. 완성한 부품은 저장소의 `llmstudy/` 패키지에 모아 두고 뒤 장에서 불러다 씁니다.

| 부품 | 만든 곳 | 다시 쓰는 곳 |
|---|---|---|
| BPE 토크나이저 | [1.2](../act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [2.0](ch00-prologue-everything-is-a-token/README.md) |
| 학습 루프 | [1.3](../act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | 이후 모든 장 |
| 작은 CNN, MNIST 텐서와 관통 과제 도구(`llmstudy.vision`) | [2.1](part1-vision/ch01-images-as-numbers/README.md) | [2.2](part1-vision/ch02-vision-transformer/README.md), [2.3](part1-vision/ch03-self-supervised-vision/README.md), [2.12](part3-generation/ch12-image-generation/README.md)(그린 숫자를 채점하는 심사위원) |
| 멀티헤드 어텐션 | [1.9](../act1-nlp-to-transformer/ch09-self-attention/README.md) | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md), 이후 모든 트랜스포머 |
| 트랜스포머 인코더 | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md) | [2.0](ch00-prologue-everything-is-a-token/README.md), [2.2](part1-vision/ch02-vision-transformer/README.md), [2.5](part2-speech/ch05-audio-as-numbers/README.md), [2.6](part2-speech/ch06-speech-recognition/README.md) |
| 트랜스포머 디코더 블록 | [1.10](../act1-nlp-to-transformer/ch10-transformer/README.md) | [2.8](part3-generation/ch08-gpt/README.md) |
| ViT, 어텐션 롤아웃(`llmstudy.vit`) | [2.2](part1-vision/ch02-vision-transformer/README.md) | [2.3](part1-vision/ch03-self-supervised-vision/README.md), [2.4](part1-vision/ch04-clip/README.md), [2.12](part3-generation/ch12-image-generation/README.md)(조각 토큰 구조를 미니 DiT로) |
| 미니 CLIP(`llmstudy.clip`) | [2.4](part1-vision/ch04-clip/README.md) | [2.13](ch13-epilogue-multimodal/README.md)(미니 멀티모달 모델의 눈) |
| 로그 멜 스펙트로그램, 시간 조각 트랜스포머(`llmstudy.audio`) | [2.5](part2-speech/ch05-audio-as-numbers/README.md) | [2.6](part2-speech/ch06-speech-recognition/README.md), [2.7](part2-speech/ch07-speech-synthesis/README.md), [2.13](ch13-epilogue-multimodal/README.md)(미니 멀티모달 모델의 귀) |
| 숫자를 이어 말한 소리, CTC 받아쓰기 모델, CER과 WER(`llmstudy.asr`) | [2.6](part2-speech/ch06-speech-recognition/README.md) | [2.7](part2-speech/ch07-speech-synthesis/README.md)(만든 소리를 받아써 CER로 확인하기) |
| 벡터 양자화와 RVQ, 미니 코덱 언어 모델(`llmstudy.codec`) | [2.7](part2-speech/ch07-speech-synthesis/README.md) | [2.13](ch13-epilogue-multimodal/README.md) 5절(소리를 토큰으로 읽고 쓰는 네이티브 멀티모달, 개념으로) |
| 미니 GPT | [2.8](part3-generation/ch08-gpt/README.md) | [2.9](part3-generation/ch09-modern-llm-architecture/README.md), [2.10](part3-generation/ch10-instruction-tuning-and-alignment/README.md), [2.11](part3-generation/ch11-lora-and-rag/README.md), [2.13](ch13-epilogue-multimodal/README.md)(미니 멀티모달 모델의 뇌) |

## 실행 환경 안내

- **만들기** 노트북은 데이터와 모델을 작게 잡아, CPU나 Colab 무료 GPU에서 끝까지 돌아갑니다.
- **가져다 쓰기** 노트북 중 대형 모델을 쓰는 장(2.10 AI 정렬, 2.11 LoRA·RAG, 2.12 이미지 생성, 2.13 멀티모달)은 GPU를 권장합니다.

← 이전: [1막. 단어에서 트랜스포머까지](../act1-nlp-to-transformer/README.md)
