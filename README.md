# 딥러닝으로 배우는 자연어 처리

**중학교 수학에서 트랜스포머까지, 그리고 그 너머** — 기계학습을 처음 접하는 분이 단어를 세는 n-gram에서 출발해, 트랜스포머를 밑바닥부터 직접 만들고, 그림을 보고 소리를 듣고 글로 답하는 멀티모달 모델까지 이해하도록 돕는 한국어 강의 자료입니다. 각 장은 **설명**(README.md)과 **실습 코드**(Jupyter Notebook, PyTorch)가 한 쌍입니다.

> **웹사이트로 읽기** → **[minbang.github.io/LLM-STUDY](https://minbang.github.io/LLM-STUDY/)**  
> 왼쪽 목차, 검색, 수식이 갖춰진 읽기용 사이트입니다. 노트북 페이지마다 'Colab에서 열기' 버튼이 있어 설치 없이 바로 실행해 볼 수 있습니다.

> **공공의 목적으로 공개합니다.** 누구나 무료로 읽고, 실습하고, 수업과 스터디에 쓸 수 있도록 공개한 자료입니다. 이 자료는 **Anthropic의 AI인 Claude**(Claude Code)로 만들었습니다. 자세한 내용은 아래 [공공의 목적으로 공개합니다](#공공의-목적으로-공개합니다)와 [Claude로 만들었습니다](#claude로-만들었습니다)에 적었습니다.

![강의 전체 지도. 맨 위 '0막. 그림으로 이해하는 수학'에는 점선 상자 여덟 개(0.1 벡터, 0.2 내적, 0.3 행렬, 0.4 지수·로그, 0.5 미분, 0.6 확률, 0.7 정보이론, 0.8 파동·회전)가 있고, '중학교 수학(좌표평면, 기울기, 삼각비, 확률)에서 출발해, 1·2막의 수식을 그림과 공간 감각으로 미리 만나는 도구 상자'라고 적혀 있다. 점선 화살표가 아래의 '1막. 단어에서 트랜스포머까지'로 이어지고, 1막에는 1.1 n-gram부터 1.11 BERT·GPT까지 열한 상자가 화살표로 이어진다(1.10 트랜스포머와 1.11은 보라색). 1.11에서 보라 곡선 화살표가 '2막. 트랜스포머, 언어를 넘어서'의 '2.0 프롤로그 — 모든 것은 토큰이다'로 이어지고, 거기서 '1부 이미지'(2.1 CNN, 2.2 ViT, 2.3 MAE·DINO, 2.4 CLIP, 주황), '2부 음성'(2.5 스펙트로그램, 2.6 음성 인식, 2.7 음성 합성, 초록), '3부 생성'(2.8 GPT, 2.9 현대 LLM, 2.10 정렬, 2.11 LoRA·RAG, 2.12 확산·DiT, 보라)으로 갈라졌다가 '2.13 에필로그 — 하나의 모델, 모든 감각'으로 모인다. 아래에 '2막을 꿰는 세 가닥의 실: ① 토큰(무엇으로 잘라 넣을까) · ② 목표(무엇을 맞히게 할까) · ③ 만남(그림 7, 소리 seven, 글자 7이 같은 것임을 알까)'과 '33장 · 실습 노트북 72개 · 장마다 비유 그림, 풀어 쓴 수식, 직접 만들기와 가져다 쓰기'.](images/fig01_course_map.png)

| 3막 33장 | 실습 노트북 72개 | 그림 323장 | 용어 489개 | 논문 214편 |
|---|---|---|---|---|
| 중학교 수학에서 멀티모달까지 | 직접 만들기 · 가져다 쓰기 · 실험 | 장마다 비유 그림과 실험 그림 | [용어 사전](GLOSSARY.md) | [논문 계보](PAPERS.md) |

## 이 강의는 이런 이야기입니다

**0막은 도구 상자입니다.** 1·2막에 나오는 수학(벡터, 행렬, 로그, 미분, 확률, 정보이론, 삼각함수)을 중학교 수학에서 출발해 그림으로 미리 만납니다. 벡터는 보물 지도의 지시문, 미분은 안개 낀 산에서 발밑의 기울기, 엔트로피는 스무고개의 질문 수, 사인파는 관람차의 높이로 시작합니다.

**1막은 '문제 → 해결'의 사슬입니다.** 모델을 나열하지 않고, 앞 모델이 무엇을 못 했고 다음 모델이 그것을 어떻게 풀었는지를 따라갑니다. 화살표 위의 글이 앞 모델이 남긴 문제, 곧 다음 모델이 등장한 이유입니다.

```mermaid
flowchart TD
    A["규칙 기반<br>1950~1980년대"] -->|"규칙을 다 적을 수 없다"| B["통계 기반 n-gram<br>1990년대~"]
    B -->|"처음 보는 조합에 약하다<br>(희소성)"| C["신경망 언어 모델·Word2Vec<br>2003·2013"]
    C -->|"단어 순서와 문맥을 모른다"| D["RNN<br>1990·2010"]
    D -->|"긴 문장의 앞부분을 잊는다<br>(기울기 소실)"| E["LSTM·GRU<br>1997·2014"]
    E -->|"길이가 다른 문장으로<br>바꿀 수 없다"| F["Seq2Seq<br>2014"]
    F -->|"문장 전체를 벡터 하나에<br>담기 벅차다(병목)"| G["어텐션<br>2014"]
    G -->|"RNN이라 느리고<br>병렬화가 어렵다"| H["트랜스포머<br>2017"]
    H -->|"과제마다<br>처음부터 학습한다"| I["사전학습 ELMo·GPT·BERT<br>2018"]
    I --> J["2막: 이미지 · 음성 · 생성<br>· 멀티모달 (2020~)"]
```

> 연도는 대표 논문의 최초 공개 연도입니다. RNN과 LSTM처럼 아이디어가 먼저 나오고 나중에 널리 쓰인 경우도 있어, 이 그림은 엄밀한 연표가 아니라 '문제가 해결된 순서'를 따른 이야기 지도입니다.

1막에서는 **같은 문제를 장마다 더 좋은 도구로 다시 풉니다**(관통 과제). 숫자가 오르는 것을 직접 확인하면 '왜 다음 모델이 필요했는지'가 몸으로 이해됩니다. 아래는 모두 노트북을 실제로 실행해 얻은 기록입니다.

| 관통 과제 | 1회차 | 2회차 | 3회차 |
|---|---|---|---|
| 영화 리뷰 감성 분류(정확도) | [1.3](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) TF-IDF + 다층 퍼셉트론 85.24% | [1.6](act1-nlp-to-transformer/ch06-lstm-gru/README.md) 양방향 LSTM 86.93% | [1.11](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) 미니 BERT 86.26% |
| 한영 번역(BLEU) | [1.7](act1-nlp-to-transformer/ch07-seq2seq/README.md) Seq2Seq 85.49 | [1.8](act1-nlp-to-transformer/ch08-attention/README.md) + 어텐션 99.77 | [1.10](act1-nlp-to-transformer/ch10-transformer/README.md) 트랜스포머 99.68 |
| 글 생성(글자당 퍼플렉서티, 낮을수록 좋음) | [1.1](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) n-gram(글자 5-gram) 16.89 | [1.5](act1-nlp-to-transformer/ch05-rnn/README.md) 글자 단위 RNN 17.73 | [2.8](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) 미니 GPT 14.55 |

**2막은 숫자 하나, 7로 꿰입니다.** 손으로 쓴 7, "seven"이라고 말한 소리, 문장 속의 글자 '7'. 사람은 셋이 같은 것임을 단번에 알지만, 컴퓨터가 받는 것은 숫자 784개의 격자, 16,000개의 줄, 어휘집 번호 하나로 전혀 다릅니다. 2막은 트랜스포머가 이 셋을 어떻게 받아들이고(토큰), 무엇을 맞히게 해서 배우고(목표), 마침내 어떻게 하나로 잇는지(만남)를 따라가, 2.13에서 그림을 보고 "7"이라고 답하는 작은 멀티모달 모델을 직접 만듭니다.

![같은 7의 세 얼굴. 위 줄 '사람이 보는 것'은 손으로 쓴 숫자 7 그림(주황 상자로 일부를 표시), 1초 동안 'seven'이라고 말한 소리의 청록색 파형, 그리고 문장 "손으로 쓴 7을 읽어 줘"이다. 아래 줄 '컴퓨터가 받는 것'은 주황 상자 안 8×8칸의 밝기 숫자(0, 60, 254 등, 전체는 784개), 파형의 회색 선 자리의 숫자 40개를 이은 그래프(전체는 16,000개), 그리고 문장을 자른 토큰 7개(_손, 으로, _쓴, _7, 을, _읽어, _줘)와 그 아래의 어휘집 번호(3150, 2609, 4362, 3054, 1744, 7103, 4692)이다.](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/images/fig02_three_sevens.png)

## 그림으로 둘러보기

장마다 처음 보는 개념은 일상의 비유와 그림으로 먼저 감을 잡고, 그다음 수식과 코드로 다집니다. 323장의 그림 가운데 몇 장입니다. 그림을 누르면 그 장으로 갑니다.

| | |
|---|---|
| [![벡터는 보물 지도의 지시문: 출발점에서 동쪽으로 3, 북쪽으로 2 가는 보라 화살표 (3, 2)와, 이어서 (2, 1.5) 가는 주황 화살표](act0-math/ch01-vectors/images/fig01_treasure_map.png)](act0-math/ch01-vectors/README.md) **0.1 벡터** — 숫자 목록은 보물 지도의 지시문 | [![안개 낀 산: 손실을 높이로 한 3차원 언덕과 위에서 본 등고선. 출발점 A는 가장 깊은 골짜기로, 출발점 B는 얕은 골짜기로 내려간다](act0-math/ch05-derivatives/images/fig01_hill.png)](act0-math/ch05-derivatives/README.md) **0.5 미분과 경사 하강법** — 안개 낀 산에서 발밑의 기울기만 보고 내려가기 |
| [![영화 리뷰로 배운 단어의 지도: 배우 이름, 장르, 가족, 칭찬, 혹평 낱말들이 무리 지어 모여 있는 2차원 지도](act1-nlp-to-transformer/ch04-word-embedding/images/fig01_word_map.png)](act1-nlp-to-transformer/ch04-word-embedding/README.md) **1.4 단어 임베딩** — 뜻이 비슷한 단어는 가까이 | [![회의실 비유: '먹었다'가 쿼리로 '무엇을 먹었지?'라고 묻고, 고양이가·생선을·먹었다의 키(명찰)와 맞춰 보아 0.25, 0.50, 0.25의 비율로 값(건넬 말)을 모은다](act1-nlp-to-transformer/ch09-self-attention/images/fig01_meeting_room.png)](act1-nlp-to-transformer/ch09-self-attention/README.md) **1.9 셀프 어텐션** — 단어들이 서로 묻고 답하는 회의실 |
| [![비전 트랜스포머: 28×28 손글씨 7을 7×7 조각 16개로 자르고, 한 줄로 늘어놓은 조각들이 셀프 어텐션으로 서로 회의한다](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/images/fig01_puzzle_meeting.png)](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) **2.2 비전 트랜스포머** — 그림 조각이 단어가 된다 | [![스펙트로그램 만들기: 'seven'의 파형을 25ms 창으로 잘라 10ms씩 옮기며, 창마다 푸리에 변환한 세기를 세로줄로 쌓는다](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/images/fig04_stft.png)](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) **2.5 스펙트로그램** — 소리를 그림으로 |
| [![이어 쓰기 장인 GPT: '이 영화 진짜' 다음 낱말의 확률을 매기고(재밌다 0.41, 최고 0.22, 별로 0.14), 하나를 골라 붙인 뒤 다시 읽는다](act2-transformer-everywhere/part3-generation/ch08-gpt/images/fig01_continuation.png)](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) **2.8 GPT** — 다음 낱말을 골라 붙이고 다시 읽기 | [![확산 모델의 앞 과정: 손글씨 7에 노이즈를 단계마다 더해 가면, 7이 점점 흐려지다 끝에는 노이즈만 남는다](act2-transformer-everywhere/part3-generation/ch12-image-generation/images/fig06_forward.png)](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) **2.12 확산 모델** — 노이즈를 걷어 내며 그림 그리기 |

## 이 강의가 지향하는 것

- **문제 → 해결의 이야기**: 모델을 나열하지 않습니다. "앞 모델은 무엇을 못 했고, 다음 모델은 그것을 어떻게 풀었나"를 따라가며 계보를 이해합니다.
- **만들고, 가져다 쓰기**: 먼저 PyTorch로 모델을 직접 쌓아 작은 데이터로 학습해 보고, 그다음 잘 학습된(사전학습) 모델을 가져와 실제 문제에 써 봅니다.
- **수식은 풀어서**: 핵심 수식은 기호 하나하나의 뜻, 말로 읽는 법, 숫자 예시, 대응하는 코드 한 줄까지 풀어 설명합니다.
- **그림과 비유로**: 처음 보는 개념은 일상의 비유와 그림으로 먼저 감을 잡고, 그다음 수식과 코드로 정확히 다집니다.
- **숫자는 실제로 돌려서**: 본문의 성능과 실험 숫자는 모두 실습 노트북을 실제로 실행한 결과에서 옮겼습니다. 여러분도 같은 노트북으로 다시 확인할 수 있습니다.

## 누구를 위한 강의인가요?

- 기계학습·딥러닝을 잘 모르지만 **원리까지 깊이** 알고 싶은 분
- 파이썬 기초 문법(변수, 함수, 반복문, 리스트)을 아는 분
- 중학교 수학까지 익힌 분 — 그 너머의 수학(벡터, 행렬, 로그, 미분, 확률, 정보이론)은 0막에서 그림으로 채웁니다

## 전체 구성

| 막 | 제목 | 다루는 내용 |
|---|---|---|
| [0막](act0-math/README.md) | 그림으로 이해하는 자연어 처리를 위한 수학 | 벡터와 행렬, 지수와 로그, 미분, 확률, 정보이론, 푸리에 변환 — 중학교 수학에서 출발해 그림으로 |
| [1막](act1-nlp-to-transformer/README.md) | 단어에서 트랜스포머까지 — 자연어 처리의 계보 | 규칙 기반 → 통계 → 임베딩 → RNN·LSTM → Seq2Seq → 어텐션 → 트랜스포머 → 사전학습 |
| [2막](act2-transformer-everywhere/README.md) | 트랜스포머, 언어를 넘어서 | 이미지(ViT, MAE, CLIP) · 음성(Whisper, TTS) · 생성(GPT, AI 정렬, LoRA·RAG, 확산 모델) · 멀티모달 |

수학이 익숙하다면 1막부터, 수식이 낯설다면 0막부터 시작하세요. 1·2막의 각 장은 '미리 알아 둘 것'에 그 장에 필요한 0막의 장을 적어 두었습니다.

## 0막. 그림으로 이해하는 자연어 처리를 위한 수학

1막과 2막에서 쓰는 수학을 중학교 수학에서 출발해 그림과 공간 감각으로 익히는 8장입니다. 장마다 숫자를 바꿔 가며 그림을 직접 보는 실험 노트북이 있습니다. → [0막 README](act0-math/README.md)

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 0.1 | [숫자 목록을 화살표로 — 벡터](act0-math/ch01-vectors/README.md) | [01_lab_vectors.ipynb](act0-math/ch01-vectors/01_lab_vectors.ipynb) |
| 0.2 | [얼마나 닮았나 — 내적과 코사인 유사도](act0-math/ch02-dot-product/README.md) | [01_lab_dot_product.ipynb](act0-math/ch02-dot-product/01_lab_dot_product.ipynb) |
| 0.3 | [공간을 바꾸는 기계 — 행렬](act0-math/ch03-matrices/README.md) | [01_lab_matrices.ipynb](act0-math/ch03-matrices/01_lab_matrices.ipynb) |
| 0.4 | [곱셈을 세는 법 — 지수와 로그](act0-math/ch04-exponents-and-logs/README.md) | [01_lab_exp_log.ipynb](act0-math/ch04-exponents-and-logs/01_lab_exp_log.ipynb) |
| 0.5 | [언덕을 내려가는 법 — 미분과 경사 하강법](act0-math/ch05-derivatives/README.md) | [01_lab_derivatives.ipynb](act0-math/ch05-derivatives/01_lab_derivatives.ipynb) |
| 0.6 | [가능성을 세는 법 — 확률과 통계](act0-math/ch06-probability/README.md) | [01_lab_probability.ipynb](act0-math/ch06-probability/01_lab_probability.ipynb) |
| 0.7 | [놀람을 재는 법 — 정보이론](act0-math/ch07-information/README.md) | [01_lab_information.ipynb](act0-math/ch07-information/01_lab_information.ipynb) |
| 0.8 | [돌고 도는 수 — 삼각함수, 복소수, 푸리에 변환](act0-math/ch08-waves-and-rotation/README.md) | [01_lab_waves.ipynb](act0-math/ch08-waves-and-rotation/01_lab_waves.ipynb) |

## 1막. 단어에서 트랜스포머까지 — [자세히](act1-nlp-to-transformer/README.md)

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 1.1 | [자연어 처리의 긴 여정 — 규칙에서 통계까지](act1-nlp-to-transformer/ch01-history-of-nlp/README.md) | [01_build_ngram_lm.ipynb](act1-nlp-to-transformer/ch01-history-of-nlp/01_build_ngram_lm.ipynb)<br>[02_use_nlp_pipelines.ipynb](act1-nlp-to-transformer/ch01-history-of-nlp/02_use_nlp_pipelines.ipynb) |
| 1.2 | [텍스트를 숫자로 — 토큰화와 단어 표현](act1-nlp-to-transformer/ch02-text-to-numbers/README.md) | [01_build_bpe_and_tfidf.ipynb](act1-nlp-to-transformer/ch02-text-to-numbers/01_build_bpe_and_tfidf.ipynb)<br>[02_use_pretrained_tokenizers.ipynb](act1-nlp-to-transformer/ch02-text-to-numbers/02_use_pretrained_tokenizers.ipynb) |
| 1.3 | [기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](act1-nlp-to-transformer/ch03-neural-network-basics/README.md) | [01_build_neural_net_numpy.ipynb](act1-nlp-to-transformer/ch03-neural-network-basics/01_build_neural_net_numpy.ipynb)<br>[02_build_pytorch_basics.ipynb](act1-nlp-to-transformer/ch03-neural-network-basics/02_build_pytorch_basics.ipynb)<br>[03_build_sentiment_mlp.ipynb](act1-nlp-to-transformer/ch03-neural-network-basics/03_build_sentiment_mlp.ipynb) |
| 1.4 | [단어의 뜻을 벡터로 — 단어 임베딩](act1-nlp-to-transformer/ch04-word-embedding/README.md) | [01_build_word2vec.ipynb](act1-nlp-to-transformer/ch04-word-embedding/01_build_word2vec.ipynb)<br>[02_use_pretrained_embeddings.ipynb](act1-nlp-to-transformer/ch04-word-embedding/02_use_pretrained_embeddings.ipynb) |
| 1.5 | [순서를 기억하는 신경망 — RNN](act1-nlp-to-transformer/ch05-rnn/README.md) | [01_build_char_rnn.ipynb](act1-nlp-to-transformer/ch05-rnn/01_build_char_rnn.ipynb)<br>[02_lab_vanishing_gradient.ipynb](act1-nlp-to-transformer/ch05-rnn/02_lab_vanishing_gradient.ipynb) |
| 1.6 | [오래 기억하는 법 — LSTM과 GRU](act1-nlp-to-transformer/ch06-lstm-gru/README.md) | [01_build_lstm_gru.ipynb](act1-nlp-to-transformer/ch06-lstm-gru/01_build_lstm_gru.ipynb)<br>[02_lab_char_lstm.ipynb](act1-nlp-to-transformer/ch06-lstm-gru/02_lab_char_lstm.ipynb)<br>[03_build_sentiment_lstm.ipynb](act1-nlp-to-transformer/ch06-lstm-gru/03_build_sentiment_lstm.ipynb) |
| 1.7 | [문장을 문장으로 — Seq2Seq](act1-nlp-to-transformer/ch07-seq2seq/README.md) | [01_build_seq2seq.ipynb](act1-nlp-to-transformer/ch07-seq2seq/01_build_seq2seq.ipynb)<br>[02_lab_bottleneck.ipynb](act1-nlp-to-transformer/ch07-seq2seq/02_lab_bottleneck.ipynb) |
| 1.8 | [어디를 볼 것인가 — 어텐션](act1-nlp-to-transformer/ch08-attention/README.md) | [01_build_seq2seq_attention.ipynb](act1-nlp-to-transformer/ch08-attention/01_build_seq2seq_attention.ipynb) |
| 1.9 | [스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](act1-nlp-to-transformer/ch09-self-attention/README.md) | [01_build_self_attention.ipynb](act1-nlp-to-transformer/ch09-self-attention/01_build_self_attention.ipynb) |
| 1.10 | [어텐션만 있으면 된다 — 트랜스포머 조립하기](act1-nlp-to-transformer/ch10-transformer/README.md) | [01_build_transformer.ipynb](act1-nlp-to-transformer/ch10-transformer/01_build_transformer.ipynb)<br>[02_lab_transformer.ipynb](act1-nlp-to-transformer/ch10-transformer/02_lab_transformer.ipynb)<br>[03_use_pretrained_translator.ipynb](act1-nlp-to-transformer/ch10-transformer/03_use_pretrained_translator.ipynb) |
| 1.11 | [사전학습의 시대 — ELMo, GPT, BERT](act1-nlp-to-transformer/ch11-pretrained-language-models/README.md) | [01_build_mini_bert.ipynb](act1-nlp-to-transformer/ch11-pretrained-language-models/01_build_mini_bert.ipynb)<br>[02_lab_pretraining.ipynb](act1-nlp-to-transformer/ch11-pretrained-language-models/02_lab_pretraining.ipynb)<br>[03_use_bert_finetuning.ipynb](act1-nlp-to-transformer/ch11-pretrained-language-models/03_use_bert_finetuning.ipynb) |

## 2막. 트랜스포머, 언어를 넘어서 — [자세히](act2-transformer-everywhere/README.md)

**프롤로그**

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 2.0 | [프롤로그 — 모든 것은 토큰이다](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/README.md) | [01_lab_everything_is_a_token.ipynb](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/01_lab_everything_is_a_token.ipynb)<br>[02_lab_scaling_law.ipynb](act2-transformer-everywhere/ch00-prologue-everything-is-a-token/02_lab_scaling_law.ipynb) |

**1부 이미지**

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 2.1 | [이미지를 숫자로 — 픽셀, 합성곱, ResNet](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/README.md) | [01_build_cnn.ipynb](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/01_build_cnn.ipynb)<br>[02_lab_residual_depth.ipynb](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/02_lab_residual_depth.ipynb)<br>[03_use_pretrained_resnet.ipynb](act2-transformer-everywhere/part1-vision/ch01-images-as-numbers/03_use_pretrained_resnet.ipynb) |
| 2.2 | [16×16 픽셀 조각이 단어가 된다 — 비전 트랜스포머(ViT)](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/README.md) | [01_build_vit.ipynb](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/01_build_vit.ipynb)<br>[02_lab_data_vs_bias.ipynb](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/02_lab_data_vs_bias.ipynb)<br>[03_use_pretrained_vit.ipynb](act2-transformer-everywhere/part1-vision/ch02-vision-transformer/03_use_pretrained_vit.ipynb) |
| 2.3 | [가려진 그림 맞히기 — 비전 자기지도 학습](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/README.md) | [01_build_mini_mae.ipynb](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/01_build_mini_mae.ipynb)<br>[02_lab_mask_ratio.ipynb](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/02_lab_mask_ratio.ipynb)<br>[03_use_dinov2_features.ipynb](act2-transformer-everywhere/part1-vision/ch03-self-supervised-vision/03_use_dinov2_features.ipynb) |
| 2.4 | [그림과 말을 잇다 — CLIP](act2-transformer-everywhere/part1-vision/ch04-clip/README.md) | [01_build_mini_clip.ipynb](act2-transformer-everywhere/part1-vision/ch04-clip/01_build_mini_clip.ipynb)<br>[02_lab_temperature.ipynb](act2-transformer-everywhere/part1-vision/ch04-clip/02_lab_temperature.ipynb)<br>[03_use_pretrained_clip.ipynb](act2-transformer-everywhere/part1-vision/ch04-clip/03_use_pretrained_clip.ipynb) |

**2부 음성**

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 2.5 | [소리를 숫자로 — 디지털 오디오와 스펙트로그램](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/README.md) | [01_build_spectrogram.ipynb](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/01_build_spectrogram.ipynb)<br>[02_build_keyword_spotting.ipynb](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/02_build_keyword_spotting.ipynb)<br>[03_lab_audio_inputs.ipynb](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/03_lab_audio_inputs.ipynb)<br>[04_use_ast.ipynb](act2-transformer-everywhere/part2-speech/ch05-audio-as-numbers/04_use_ast.ipynb) |
| 2.6 | [듣는 트랜스포머 — 음성 인식(ASR)](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/README.md) | [01_build_ctc_asr.ipynb](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/01_build_ctc_asr.ipynb)<br>[02_lab_ctc_token_length.ipynb](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/02_lab_ctc_token_length.ipynb)<br>[03_use_wav2vec2.ipynb](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/03_use_wav2vec2.ipynb)<br>[04_use_whisper.ipynb](act2-transformer-everywhere/part2-speech/ch06-speech-recognition/04_use_whisper.ipynb) |
| 2.7 | [말하는 트랜스포머 — 음성 합성(TTS)과 오디오 토큰](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/README.md) | [01_build_vector_quantization.ipynb](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/01_build_vector_quantization.ipynb)<br>[02_build_codec_lm.ipynb](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/02_build_codec_lm.ipynb)<br>[03_use_tts_and_codec.ipynb](act2-transformer-everywhere/part2-speech/ch07-speech-synthesis/03_use_tts_and_codec.ipynb) |

**3부 생성**

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 2.8 | [다음 토큰을 맞혀라 — GPT와 언어 생성](act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) | [01_build_mini_gpt.ipynb](act2-transformer-everywhere/part3-generation/ch08-gpt/01_build_mini_gpt.ipynb)<br>[02_lab_scaling_law.ipynb](act2-transformer-everywhere/part3-generation/ch08-gpt/02_lab_scaling_law.ipynb)<br>[03_use_pretrained_llm.ipynb](act2-transformer-everywhere/part3-generation/ch08-gpt/03_use_pretrained_llm.ipynb) |
| 2.9 | [오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) | [01_build_modern_llm.ipynb](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/01_build_modern_llm.ipynb)<br>[02_lab_parts_ablation.ipynb](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/02_lab_parts_ablation.ipynb)<br>[03_use_model_configs.ipynb](act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/03_use_model_configs.ipynb) |
| 2.10 | [사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/README.md) | [01_build_sft_and_dpo.ipynb](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/01_build_sft_and_dpo.ipynb)<br>[02_use_trl.ipynb](act2-transformer-everywhere/part3-generation/ch10-instruction-tuning-and-alignment/02_use_trl.ipynb) |
| 2.11 | [적은 자원으로 고쳐 쓰기 — LoRA와 RAG](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/README.md) | [01_build_lora.ipynb](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/01_build_lora.ipynb)<br>[02_use_peft_and_rag.ipynb](act2-transformer-everywhere/part3-generation/ch11-lora-and-rag/02_use_peft_and_rag.ipynb) |
| 2.12 | [그림을 그리는 트랜스포머 — 확산 모델과 DiT](act2-transformer-everywhere/part3-generation/ch12-image-generation/README.md) | [01_build_mini_dit.ipynb](act2-transformer-everywhere/part3-generation/ch12-image-generation/01_build_mini_dit.ipynb)<br>[02_use_diffusers.ipynb](act2-transformer-everywhere/part3-generation/ch12-image-generation/02_use_diffusers.ipynb) |

**에필로그**

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 2.13 | [에필로그 — 하나의 모델, 모든 감각: 멀티모달](act2-transformer-everywhere/ch13-epilogue-multimodal/README.md) | [01_build_mini_vlm.ipynb](act2-transformer-everywhere/ch13-epilogue-multimodal/01_build_mini_vlm.ipynb)<br>[02_use_pretrained_vlm.ipynb](act2-transformer-everywhere/ch13-epilogue-multimodal/02_use_pretrained_vlm.ipynb) |

## 공부하는 방법

1. 장의 **README.md**를 읽으며 질문과 비유로 감을 잡고, 개념과 수식을 이해합니다.
2. **`*_build_*.ipynb`**(만들기) 노트북에서 모델을 직접 만들고 학습합니다.
3. **`*_use_*.ipynb`**(가져다 쓰기) 노트북에서 사전학습 모델을 불러와 씁니다. **`*_lab_*.ipynb`**(실험) 노트북은 현상을 눈으로 확인하는 짧은 실험입니다.
4. 모르는 용어는 [용어 사전](GLOSSARY.md)에서, 논문은 [논문 계보](PAPERS.md)에서 찾아봅니다.

## 실행 환경

- Python 3.10 이상, PyTorch 2.x
- 0막과 1막은 대부분 CPU로도 충분합니다. 2막의 일부(특히 대형 사전학습 모델을 쓰는 장)는 GPU를 권장합니다. GPU가 없다면 Google Colab의 무료 GPU를 쓰면 됩니다. [웹사이트](https://minbang.github.io/LLM-STUDY/)의 노트북 페이지마다 'Colab에서 열기' 버튼이 있습니다.

```bash
git clone https://github.com/minbang/LLM-STUDY.git
cd LLM-STUDY
pip install -r requirements.txt
pip install -e .   # 장마다 완성한 부품(llmstudy 패키지)을 다른 장에서 불러다 쓰기 위해
```

## 공공의 목적으로 공개합니다

이 강의는 **누구나 무료로** 딥러닝과 자연어 처리를 원리부터 배울 수 있도록, 공공의 목적으로 공개한 자료입니다.

- 학생, 개발자, 연구자, 교사 누구든 자유롭게 읽고 실습할 수 있습니다.
- 학교 수업, 사내 교육, 스터디 모임의 교재로 써도 좋습니다. 다른 곳에 옮기거나 고쳐 쓸 때는 이 저장소(https://github.com/MinBang/LLM-STUDY)를 출처로 밝혀 주세요.
- 실습에 쓰는 데이터셋(NSMC 영화 리뷰, 한영 뉴스 병렬 말뭉치, MNIST, Speech Commands, Zeroth-Korean 등)과 내려받아 쓰는 사전학습 모델은 이 자료와 별개로 **각자의 라이선스**를 따릅니다. 노트북과 `llmstudy/data.py`에 출처와 라이선스를 적어 두었습니다.

## Claude로 만들었습니다

이 강의는 **Anthropic의 AI인 Claude**를 개발 도구 **Claude Code**에서 써서 만들었습니다. 저장소 운영자가 대상 독자, 장 구성, 문체와 형식 같은 방향을 정하고 결과를 검토했으며, 장 설계, 본문, 비유와 그림(장마다 `images/make_figures.py`), 실습 노트북과 `llmstudy` 패키지, 용어 사전과 논문 계보, 이 웹사이트를 만드는 도구까지 Claude가 썼습니다.

- **어떻게 확인했나**: 72개 노트북을 모두 실제로 실행했고, 본문의 숫자는 그 출력에서 옮겼습니다. 사전학습 모델을 내려받는 '가져다 쓰기' 노트북도 실제 가중치로 실행했습니다(GPU가 있어야 도는 일부 셀은 건너뛰었습니다). 수식이 제대로 그려지는지, 링크가 끊기지 않았는지, 노트북에 오류가 없는지는 도구로 자동 검사했습니다.
- **한계**: AI가 쓴 자료에는 틀린 설명, 어색한 문장, 시간이 지나 낡은 정보가 남아 있을 수 있습니다. 이상한 곳을 발견하면 [이슈](https://github.com/MinBang/LLM-STUDY/issues)로 알려 주세요. 함께 고쳐 나가겠습니다.

## 저장소 구조

```text
LLM-STUDY/
├── README.md                ← 지금 보고 있는 문서
├── GLOSSARY.md              ← 용어 사전 (처음 나오는 장 순서)
├── PAPERS.md                ← 논문 계보 (연도순)
├── STYLE_GUIDE.md           ← 집필 가이드 (문체, 용어 표기, 수식 풀이 형식)
├── requirements.txt
├── pyproject.toml
├── images/                  ← 이 첫 화면의 그림
├── llmstudy/                ← 장마다 완성한 부품을 모아 두는 파이썬 패키지
├── act0-math/               ← 0막 (수학 8장, 장마다 실험 노트북)
├── act1-nlp-to-transformer/
│   ├── README.md
│   ├── ch01-history-of-nlp/
│   │   ├── README.md        ← 설명
│   │   ├── images/          ← 그림과, 그림을 그리는 make_figures.py
│   │   ├── 01_build_ngram_lm.ipynb
│   │   └── 02_use_nlp_pipelines.ipynb
│   └── ...                  ← ch02 ~ ch11
├── act2-transformer-everywhere/
│   ├── README.md
│   ├── ch00-prologue-everything-is-a-token/
│   ├── part1-vision/        ← ch01 ~ ch04
│   ├── part2-speech/        ← ch05 ~ ch07
│   ├── part3-generation/    ← ch08 ~ ch12
│   └── ch13-epilogue-multimodal/
├── tools/                   ← 웹사이트를 만드는 도구(build_site.py)
└── docs/                    ← 만들어진 웹사이트(GitHub Pages가 여기를 보여 줍니다)
```

## 진행 상황

- [x] 0막·1막·2막 장 구성 설계 (학습 목표, 목차, 핵심 수식, 논문, 실습 계획)
- [x] 용어 사전, 논문 계보, 집필 가이드
- [x] 장별 본문 집필과 그림 제작 (33/33: 0막 0.1~0.8, 1막 1.1~1.11, 2막 2.0~2.13)
- [x] 장별 노트북 구현과 실행 검증 (72/72: 0막 8개, 1막과 2막 64개)
- [x] GitHub Pages 웹사이트 공개: [minbang.github.io/LLM-STUDY](https://minbang.github.io/LLM-STUDY/)
- [ ] 데이터셋과 사전학습 모델 확정, 라이브러리 버전 고정
