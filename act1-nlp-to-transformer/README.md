# 1막. 단어에서 트랜스포머까지 — 자연어 처리의 계보

> **1막의 목표**: "트랜스포머는 왜 이렇게 생겼을까?"라는 질문에 스스로 답할 수 있게 되는 것.

## 1막의 이야기

1950년대 사람들은 문법 규칙을 하나하나 적어 컴퓨터에게 말을 가르치려 했습니다. 규칙은 끝없이 늘어났고, 1990년대에는 데이터에서 단어가 나온 횟수를 세어 확률을 구하는 통계적 방법이 그 자리를 차지했습니다. 하지만 확률표는 처음 보는 단어 조합 앞에서 무력했습니다. 2000년대에 신경망은 단어를 의미가 담긴 벡터로 바꾸어 이 문제를 풀었고, RNN과 LSTM은 문장의 순서를 읽기 시작했습니다. 번역을 위해 등장한 Seq2Seq는 문장 전체를 벡터 하나에 담아야 하는 병목에 부딪혔고, 어텐션이 이를 풀었습니다. 그리고 2017년, "어텐션만 있으면 된다"는 트랜스포머가 순환 구조를 걷어 내며 오늘날 AI의 뼈대가 되었습니다.

1막은 이 70년을 '**앞 모델이 남긴 문제를 다음 모델이 어떻게 풀었는가**'라는 한 줄의 사슬로 따라갑니다. 모든 모델은 PyTorch로 직접 만들어 봅니다.

## 1막을 꿰는 두 문장

1막에는 처음부터 끝까지 따라다니는 문장 두 개가 있습니다.

> **문장 A** 철수는 영희에게 사과를 건넸다. 그녀는 그것을 맛있게 먹었다.
>
> **문장 B** 철수는 영희에게 사과를 했다. 그녀는 웃으며 받아 주었다.

사람은 읽자마자 압니다. A의 '그녀'는 영희이고 '그것'은 사과입니다. A의 사과는 먹는 과일이고, B의 사과는 잘못을 비는 말입니다. 그리고 '철수는 영희에게'를 '영희는 철수에게'로 바꾸면 건넨 사람과 받은 사람이 뒤바뀝니다. 너무 당연해서 따져 본 적도 없는 이 세 가지가 컴퓨터에게는 수십 년짜리 숙제였습니다. 1막의 모델들은 이 숙제를 하나씩 풀어 갑니다. 그 과정을 세 가닥의 실로 따라가 봅니다.

| 실 | 질문 | 따라가는 장 |
|---|---|---|
| ① 멀리 있는 단어 잇기 | '그것'은 무엇을 가리킬까? | [1.1](ch01-history-of-nlp/README.md) n-gram은 바로 앞 한두 단어만 보므로 '사과'까지 닿지 못합니다 → [1.5](ch05-rnn/README.md) RNN은 앞 내용을 들고 가지만 문장이 길어지면 잊습니다 → [1.6](ch06-lstm-gru/README.md) LSTM은 더 오래 기억합니다 → [1.8](ch08-attention/README.md) 어텐션은 필요한 단어를 직접 다시 봅니다 → [1.9](ch09-self-attention/README.md) 셀프 어텐션은 문장 안의 모든 단어를 한 걸음에 잇습니다 |
| ② 같은 말, 다른 뜻 | 이 '사과'는 과일일까, 사죄일까? | [1.2](ch02-text-to-numbers/README.md) 원-핫 벡터에는 뜻이 없습니다 → [1.4](ch04-word-embedding/README.md) Word2Vec은 뜻을 담지만 단어 하나에 벡터가 하나뿐이라 두 '사과'가 같은 벡터를 받습니다 → [1.7](ch07-seq2seq/README.md) 번역기는 apple과 apology 가운데 하나를 골라야 합니다 → [1.11](ch11-pretrained-language-models/README.md) BERT는 문맥에 따라 다른 벡터를 줍니다 |
| ③ 순서 | 누가 누구에게 건넸을까? | [1.2](ch02-text-to-numbers/README.md) 단어 주머니는 순서를 버립니다 → [1.5](ch05-rnn/README.md) RNN은 차례대로 읽어 순서를 지킵니다 → [1.9](ch09-self-attention/README.md) 셀프 어텐션은 다시 순서를 잃습니다 → [1.10](ch10-transformer/README.md) 위치 인코딩이 순서를 돌려줍니다 |

장마다 끝부분의 '두 문장으로 돌아가기'에서 그 장의 모델이 이 문장들을 어디까지 이해하는지 확인합니다. 이야기와 맞지 않는 장에서는 억지로 끼워 넣지 않고 건너뜁니다.

## 문제와 해결의 사슬

| 장 | 시대·모델 | 풀어낸 문제 | 남긴 문제 |
|---|---|---|---|
| [1.1](ch01-history-of-nlp/README.md) | 규칙 기반 → 통계 기반(n-gram) | 사람이 규칙을 일일이 적는 대신, 데이터에서 단어의 확률을 배운다 | 처음 보는 단어 조합에 약하고(희소성), 바로 앞 몇 단어밖에 보지 못한다 |
| [1.2](ch02-text-to-numbers/README.md) | 토큰화, 원-핫 벡터, TF-IDF | 글을 계산할 수 있는 숫자와 벡터로 바꾼다 | 원-핫 벡터끼리는 모두 똑같이 떨어져 있어, 단어 사이의 의미 거리를 담지 못한다 |
| [1.3](ch03-neural-network-basics/README.md) | 퍼셉트론 → 다층 신경망과 역전파 | 직선 하나로 나눌 수 없는 문제(XOR)를 풀고, 수많은 가중치를 데이터에서 자동으로 조정한다 | (도구를 갖추는 장) 이제 이 학습 방법으로 단어의 의미 자체를 배울 차례 |
| [1.4](ch04-word-embedding/README.md) | 신경망 언어 모델(NNLM), Word2Vec | 비슷한 단어를 비슷한 벡터로 표현해, 처음 보는 조합에도 일반화한다(희소성 완화) | 단어 순서와 문맥을 모르고, 뜻이 여럿인 단어도 벡터가 하나뿐이다 |
| [1.5](ch05-rnn/README.md) | 순환 신경망(RNN) | 길이가 제각각인 순서 데이터를 같은 가중치로 처리하고, 앞 내용을 은닉 상태로 이어 간다 | 문장이 길어지면 기울기가 소실되어 먼 앞부분을 학습하지 못한다(장기 의존성 문제) |
| [1.6](ch06-lstm-gru/README.md) | LSTM, GRU | 게이트와 덧셈 경로로 기울기 소실을 줄여 긴 문맥을 기억한다 | 문장 하나에 답 하나는 잘하지만, 번역처럼 길이가 다른 문장으로 바꾸는 일은 아직 못 한다 |
| [1.7](ch07-seq2seq/README.md) | Seq2Seq(인코더-디코더) | 입력과 출력의 길이가 다른 '문장 → 문장' 변환을 하나의 신경망으로 학습한다 | 입력 전체를 고정 길이 벡터 하나에 눌러 담아야 해서, 문장이 길어질수록 성능이 떨어진다(병목) |
| [1.8](ch08-attention/README.md) | 어텐션(Bahdanau, Luong) | 매 순간 입력 전체를 다시 보며 필요한 부분만 골라 써서, 고정 길이 벡터 병목을 없앤다 | 여전히 RNN이 단어를 하나씩 차례로 읽어야 해서 느리고, 병렬 계산이 어렵다 |
| [1.9](ch09-self-attention/README.md) | 셀프 어텐션, 멀티헤드 어텐션 | 순환 없이 모든 단어 쌍의 관계를 한 번에(병렬로) 계산하고, 먼 단어도 한 걸음에 연결한다 | 단어의 순서를 모르고, 이것만으로는 깊게 쌓았을 때 학습이 불안정하다 |
| [1.10](ch10-transformer/README.md) | 트랜스포머 | 순환을 완전히 없애 병렬로 학습하고, 위치 인코딩·잔차 연결·층 정규화로 깊게 쌓아도 안정적으로 학습한다 | 과제마다 데이터를 모아 처음부터 학습하기엔 비싸다. 문장 길이의 제곱으로 늘어나는 계산량도 숙제로 남는다 |
| [1.11](ch11-pretrained-language-models/README.md) | 사전학습 언어 모델(ELMo, GPT, BERT) | 레이블 없는 대량의 글로 언어를 먼저 배워 적은 데이터로도 여러 과제를 잘 풀고, 같은 단어라도 문맥에 따라 다른 벡터를 준다 | (2막으로) 토큰이라면 글자가 아니어도 되지 않을까? 다음 토큰 예측을 끝까지 키우면 무엇이 될까? |

## 장 목록

| 장 | 제목 | 실습 노트북 |
|---|---|---|
| 1.1 | [자연어 처리의 긴 여정 — 규칙에서 통계까지](ch01-history-of-nlp/README.md) | [01_build_ngram_lm.ipynb](ch01-history-of-nlp/01_build_ngram_lm.ipynb)<br>[02_use_nlp_pipelines.ipynb](ch01-history-of-nlp/02_use_nlp_pipelines.ipynb) |
| 1.2 | [텍스트를 숫자로 — 토큰화와 단어 표현](ch02-text-to-numbers/README.md) | [01_build_bpe_and_tfidf.ipynb](ch02-text-to-numbers/01_build_bpe_and_tfidf.ipynb)<br>[02_use_pretrained_tokenizers.ipynb](ch02-text-to-numbers/02_use_pretrained_tokenizers.ipynb) |
| 1.3 | [기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](ch03-neural-network-basics/README.md) | [01_build_neural_net_numpy.ipynb](ch03-neural-network-basics/01_build_neural_net_numpy.ipynb)<br>[02_build_pytorch_basics.ipynb](ch03-neural-network-basics/02_build_pytorch_basics.ipynb)<br>[03_build_sentiment_mlp.ipynb](ch03-neural-network-basics/03_build_sentiment_mlp.ipynb) |
| 1.4 | [단어의 뜻을 벡터로 — 단어 임베딩](ch04-word-embedding/README.md) | [01_build_word2vec.ipynb](ch04-word-embedding/01_build_word2vec.ipynb)<br>[02_use_pretrained_embeddings.ipynb](ch04-word-embedding/02_use_pretrained_embeddings.ipynb) |
| 1.5 | [순서를 기억하는 신경망 — RNN](ch05-rnn/README.md) | [01_build_char_rnn.ipynb](ch05-rnn/01_build_char_rnn.ipynb)<br>[02_lab_vanishing_gradient.ipynb](ch05-rnn/02_lab_vanishing_gradient.ipynb) |
| 1.6 | [오래 기억하는 법 — LSTM과 GRU](ch06-lstm-gru/README.md) | [01_build_lstm_gru.ipynb](ch06-lstm-gru/01_build_lstm_gru.ipynb)<br>[02_lab_char_lstm.ipynb](ch06-lstm-gru/02_lab_char_lstm.ipynb)<br>[03_build_sentiment_lstm.ipynb](ch06-lstm-gru/03_build_sentiment_lstm.ipynb) |
| 1.7 | [문장을 문장으로 — Seq2Seq](ch07-seq2seq/README.md) | [01_build_seq2seq.ipynb](ch07-seq2seq/01_build_seq2seq.ipynb)<br>[02_lab_bottleneck.ipynb](ch07-seq2seq/02_lab_bottleneck.ipynb) |
| 1.8 | [어디를 볼 것인가 — 어텐션](ch08-attention/README.md) | [01_build_seq2seq_attention.ipynb](ch08-attention/01_build_seq2seq_attention.ipynb)<br>[02_lab_attention.ipynb](ch08-attention/02_lab_attention.ipynb) |
| 1.9 | [스스로를 바라보는 어텐션 — 셀프 어텐션과 멀티헤드 어텐션](ch09-self-attention/README.md) | [01_build_self_attention.ipynb](ch09-self-attention/01_build_self_attention.ipynb) |
| 1.10 | [어텐션만 있으면 된다 — 트랜스포머 조립하기](ch10-transformer/README.md) | [01_build_transformer.ipynb](ch10-transformer/01_build_transformer.ipynb)<br>[02_lab_transformer.ipynb](ch10-transformer/02_lab_transformer.ipynb)<br>[03_use_pretrained_translator.ipynb](ch10-transformer/03_use_pretrained_translator.ipynb) |
| 1.11 | [사전학습의 시대 — ELMo, GPT, BERT](ch11-pretrained-language-models/README.md) | [01_build_mini_bert.ipynb](ch11-pretrained-language-models/01_build_mini_bert.ipynb)<br>[02_lab_pretraining.ipynb](ch11-pretrained-language-models/02_lab_pretraining.ipynb)<br>[03_use_bert_finetuning.ipynb](ch11-pretrained-language-models/03_use_bert_finetuning.ipynb) |

## 관통 과제: 같은 문제를 더 좋은 도구로 다시 풀기

1막에서는 같은 과제를 장이 바뀔 때마다 새 도구로 다시 풉니다. 성능 숫자가 오르는 것을 직접 확인하면 '왜 다음 모델이 필요했는지'가 몸으로 이해됩니다.

| 과제 | 1회차 | 2회차 | 3회차 |
|---|---|---|---|
| 영화 리뷰 감성 분류(NSMC) | [1.3](ch03-neural-network-basics/README.md) TF-IDF + 다층 퍼셉트론 | [1.6](ch06-lstm-gru/README.md) 양방향 LSTM | [1.11](ch11-pretrained-language-models/README.md) 미니 BERT 사전학습 + 미세조정 |
| 한영 번역 | [1.7](ch07-seq2seq/README.md) Seq2Seq | [1.8](ch08-attention/README.md) Seq2Seq + 어텐션 | [1.10](ch10-transformer/README.md) 트랜스포머 |
| 언어 모델과 글 생성 | [1.1](ch01-history-of-nlp/README.md) n-gram | [1.5](ch05-rnn/README.md) 글자 단위 RNN | [2.8](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) 미니 GPT (2막) |

**지금까지의 기록** (영화 리뷰 감성 분류, 시험 데이터 정확도)

- 1회차 [1.3](ch03-neural-network-basics/README.md) TF-IDF + 다층 퍼셉트론: **85.24%**. 늘 '부정'으로 찍기만 해도 49.66%가 나오므로, 그 위의 약 35%포인트가 모델이 배운 몫입니다.
- 덤 [1.4](ch04-word-embedding/README.md) 단어 벡터 평균 + 선형 모델: 81.23%. 단어의 뜻을 담아도 순서를 버리면 TF-IDF + 선형 모델(85.23%)을 넘지 못합니다. 그래서 기록으로 남기지 않고, 순서를 읽는 모델로 넘어갑니다.
- 2회차 [1.6](ch06-lstm-gru/README.md) 양방향 LSTM + Word2Vec: **86.93%**. 순서를 읽는 모델이 처음으로 TF-IDF를 넘었습니다. 틀리던 리뷰가 약 11% 줄었고, 단방향 LSTM만으로도 86.61%였습니다.
- 3회차 [1.11](ch11-pretrained-language-models/README.md) 미니 BERT 사전학습 + 미세조정: **86.26%**. 학습용 리뷰를 정답 없이 읽혀 빈칸 채우기로 사전학습한 뒤 미세조정했습니다. 같은 구조를 처음부터 학습하면 85.57%이므로 사전학습이 0.69%포인트를 보탰지만, 1.6에는 못 미쳤습니다. 사전학습한 글이 미세조정의 데이터와 같은 200만 토큰뿐이었기 때문입니다. 사전학습의 진짜 힘은 정답이 적을 때 드러납니다. 정답이 1,000개뿐이면 처음부터 학습한 몸통은 66.85%, 사전학습한 몸통은 73.49%입니다(검증 정확도). 큰 말뭉치로 사전학습한 한국어 BERT는 실습 03에서 직접 미세조정해 볼 수 있습니다.

**지금까지의 기록** (영화 리뷰 언어 모델, 시험 데이터의 글자당 퍼플렉서티, 낮을수록 좋음)

- 1회차 [1.1](ch01-history-of-nlp/README.md) n-gram: 1.1에서 잰 단어 단위 퍼플렉서티는 잣대가 달라 RNN과 바로 비교할 수 없습니다. 그래서 1.5에서 같은 방법을 글자 단위로 다시 쟀습니다. 글자 5-gram **16.89**.
- 2회차 [1.5](ch05-rnn/README.md) 글자 단위 RNN(메모 256칸): **17.73**. 외우는 숫자가 5-gram의 약 7.5분의 1인데도 5-gram에 거의 다가갔고, 둘을 섞으면 15.38로 둘 다보다 낫습니다. 그러나 실제로 쓰는 과거가 열몇 글자뿐입니다.
- 덤 [1.6](ch06-lstm-gru/README.md) 글자 단위 LSTM(메모 256칸): 17.03. 5-gram과의 차이를 0.14로 좁혔고, 실제로 쓰는 과거가 30~50글자로 늘었습니다. 3회차는 2막의 미니 GPT입니다.
- 3회차 [2.8](../act2-transformer-everywhere/part3-generation/ch08-gpt/README.md) 미니 GPT(디코더 전용 트랜스포머, 블록 4층, 매개변수 1,044,224개, 문맥 길이 128글자): **14.55**. 같은 데이터·어휘집·잣대로 5-gram, RNN, LSTM을 모두 넘었고, 둘을 섞은 15.38보다도 낮습니다. 실제로 쓰는 과거는 32~64글자였습니다. 어텐션이 문맥 안의 어느 자리든 한 번에 보기 때문입니다.
- 덤 [2.9](../act2-transformer-everywhere/part3-generation/ch09-modern-llm-architecture/README.md) LLaMA식 미니 GPT(RMSNorm, RoPE, SwiGLU, 그룹쿼리 어텐션): **13.74**. 2.8과 같은 조건에서 부품만 오늘날의 것으로 바꿨습니다.

**지금까지의 기록** (한영 번역, 연습용 말뭉치 시험 데이터 4,000문장의 BLEU, 높을수록 좋음)

- 1회차 [1.7](ch07-seq2seq/README.md) Seq2Seq(GRU, 문맥 벡터 256칸): 그리디 디코딩 84.15, 빔 서치 **85.49**. 절이 하나인 짧은 문장은 BLEU 99.9로 거의 완벽하지만, 절이 넷인 문장은 73.5로 떨어집니다. 원문 전체를 벡터 하나에 담아야 하는 병목 때문입니다.
- 2회차 [1.8](ch08-attention/README.md) Seq2Seq + 어텐션(루옹 방식, 내적 점수): 그리디 디코딩 99.76, 빔 서치 **99.77**. 매개변수는 1.7보다 적은데, 절이 넷인 문장도 BLEU 99.5로 길이에 따른 하락이 사라졌습니다. 디코더가 단어를 쓸 때마다 원문의 모든 메모를 다시 보기 때문입니다. 다만 '사과를 했다'를 '했다'만 보고 옮기는 지름길도 함께 배웠습니다.
- 3회차 [1.10](ch10-transformer/README.md) 트랜스포머(블록 2개씩, 헤드 4개): 그리디 디코딩 99.68, 빔 서치 **99.68**. 순환 없이 어텐션만으로 1.8과 어깨를 나란히 했고, 절이 넷인 문장도 99.3입니다. 이 과제는 이미 천장에 닿아 있어 점수로는 더 오를 곳이 없습니다. 트랜스포머의 진짜 이점은 점수가 아니라, GPU처럼 계산을 나눠 동시에 하는 장치에서 학습이 훨씬 빨라진다는 데 있습니다(1.10 11절). '했다' 지름길은 그대로 남았습니다. 구조가 아니라 데이터에서 온 버릇이기 때문입니다.

## 1막을 마치면

- 자연어 처리 70년의 흐름을 '문제 → 해결'의 사슬로 설명할 수 있습니다.
- 셀프 어텐션과 트랜스포머를 PyTorch로 밑바닥부터 구현할 수 있습니다.
- 사전학습 모델을 불러와 미세조정하고, 그 안의 구조를 직접 만든 코드와 대응시켜 읽을 수 있습니다.

→ 다음: [2막. 트랜스포머, 언어를 넘어서](../act2-transformer-everywhere/README.md)
