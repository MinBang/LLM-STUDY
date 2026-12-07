# 2부 음성 — 트랜스포머, 귀를 열고 입을 떼다

> [2막](../README.md) › 2부 음성

소리가 숫자가 되고 스펙트로그램이 되는 과정을 배우고, 소리를 글자로 바꾸는 음성 인식(CTC, wav2vec 2.0, Whisper)과 글자를 소리로 바꾸는 음성 합성(Tacotron, FastSpeech, VALL-E)을 차례로 살펴봅니다.

## 장 목록

| 장 | 제목 | 실습 노트북 | 1막과의 연결 |
|---|---|---|---|
| 2.5 | [소리를 숫자로 — 디지털 오디오와 스펙트로그램](ch05-audio-as-numbers/README.md) | [01_build_spectrogram.ipynb](ch05-audio-as-numbers/01_build_spectrogram.ipynb)<br>[02_build_keyword_spotting.ipynb](ch05-audio-as-numbers/02_build_keyword_spotting.ipynb)<br>[03_lab_audio_inputs.ipynb](ch05-audio-as-numbers/03_lab_audio_inputs.ipynb)<br>[04_use_ast.ipynb](ch05-audio-as-numbers/04_use_ast.ipynb) | 내적과 코사인 유사도(1.4), 사인·코사인(1.10 위치 인코딩), 인코더 블록(1.10), 샘플링 레이트와 프레임(2.0), 조각 토큰과 ViT(2.2), 데이터 증강(2.1) |
| 2.6 | [듣는 트랜스포머 — 음성 인식(ASR)](ch06-speech-recognition/README.md) | [01_build_ctc_asr.ipynb](ch06-speech-recognition/01_build_ctc_asr.ipynb)<br>[02_lab_ctc_token_length.ipynb](ch06-speech-recognition/02_lab_ctc_token_length.ipynb)<br>[03_use_wav2vec2.ipynb](ch06-speech-recognition/03_use_wav2vec2.ipynb)<br>[04_use_whisper.ipynb](ch06-speech-recognition/04_use_whisper.ipynb) | Seq2Seq와 인코더-디코더(1.7, 1.10), 그리디 디코딩(1.7), 마스크 언어 모델링과 미세조정(1.11), 로그 멜 스펙트로그램과 시간 조각 토큰(2.5), 대조 학습과 InfoNCE(2.4), 관통 과제 '말한 숫자' 1회차(2.5) |
| 2.7 | [말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](ch07-speech-synthesis/README.md) | [01_build_vector_quantization.ipynb](ch07-speech-synthesis/01_build_vector_quantization.ipynb)<br>[02_build_codec_lm.ipynb](ch07-speech-synthesis/02_build_codec_lm.ipynb)<br>[03_use_tts_and_codec.ipynb](ch07-speech-synthesis/03_use_tts_and_codec.ipynb) | 자기회귀 생성(1.5, 1.7), 인과 마스크(1.9), 트랜스포머(1.10), 멜 스펙트로그램(2.5), 벡터 양자화와 Whisper(2.6), 관통 과제 '말한 숫자' 3회차, GPT(2.8 예고) |

## 이 부를 마치면

- 파형, 스펙트로그램, 멜 스펙트로그램을 직접 계산할 수 있습니다.
- CTC로 정렬 문제를 푸는 원리를 설명하고 구현할 수 있습니다.
- 소리를 코덱 토큰으로 바꿔 언어 모델처럼 다루는 흐름을 설명할 수 있습니다.
