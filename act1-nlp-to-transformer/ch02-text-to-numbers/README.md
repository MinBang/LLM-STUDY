# 1.2 텍스트를 숫자로 — 토큰화와 단어 표현

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.2  
> 이전: [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../ch01-history-of-nlp/README.md) · 다음: [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../ch03-neural-network-basics/README.md)

**한 줄 요약** — 컴퓨터는 숫자만 계산할 수 있습니다. 문장을 조각(토큰)으로 자르고, 조각마다 번호를 붙이고, 번호를 벡터로 바꾸는 방법을 배웁니다.

**비유로 먼저 보기** — 토큰화는 레고 작품을 블록으로 나누는 일입니다. 너무 크게 나누면(단어) 처음 보는 모양을 만들 수 없고, 너무 잘게 나누면(글자) 조립이 한없이 길어집니다. 서브워드는 그 사이의 '알맞은 크기 블록'입니다.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 토큰화, 원-핫 벡터, TF-IDF |
| 풀어낸 문제 | 글자를 계산할 수 있는 숫자와 벡터로 바꾼다 |
| 남긴 문제 | 원-핫 벡터끼리는 모두 똑같이 떨어져 있어, 단어 사이의 의미 거리를 담지 못한다 |

## 이 장에서 던지는 질문

- 문장을 어디서 잘라야 할까요? 띄어쓰기? 글자? 한국어의 '먹었다', '먹었고', '먹었으니'는 어떻게 다뤄야 할까요?
- 사전에 없는 단어(신조어, 오타)는 어떻게 처리할까요?
- 단어를 벡터로 바꾸는 가장 단순한 방법은 무엇이고, 무엇이 부족할까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 문장 → 토큰 → 정수 번호 → 벡터로 이어지는 흐름을 설명할 수 있습니다.
- 단어, 형태소, 글자, 서브워드 단위 토큰화의 장단점을 비교하고, 한국어(교착어)의 특성을 설명할 수 있습니다.
- BPE 알고리즘을 직접 구현할 수 있습니다.
- 원-핫 벡터, BoW, TF-IDF로 문서를 벡터로 만들고 코사인 유사도로 비교할 수 있습니다.
- 원-핫 표현이 왜 단어의 의미를 담지 못하는지 설명할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지](../ch01-history-of-nlp/README.md)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 벡터와 벡터 공간, 내적과 코사인 유사도, 직교, 지수와 로그

## 이야기 흐름

1. 컴퓨터는 왜 숫자만 알까
2. 토큰화의 여러 방법: 공백, 글자, 형태소, 서브워드
3. 한국어의 사정: 조사와 어미가 붙는 교착어, 들쭉날쭉한 띄어쓰기
4. 서브워드 토큰화: BPE, WordPiece, 유니그램 언어 모델, 그리고 이를 묶은 도구 SentencePiece
5. 어휘집과 정수 인코딩, 특수 토큰([PAD], [UNK], [BOS], [EOS])
6. 원-핫 벡터: 단어 하나에 축 하나
7. 문서를 벡터로: BoW와 TF-IDF
8. 코사인 유사도로 비슷한 문서 찾기
9. 한계: 모든 원-핫 벡터는 서로 직각 — 의미 거리가 없다

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 원-핫 벡터와 직교성**

```math
\mathbf{e}_i \in \{0, 1\}^{|V|}, \qquad \mathbf{e}_i \cdot \mathbf{e}_j = 0 \quad (i \neq j)
```

어휘집 크기만큼 긴 벡터에서 자기 자리만 1입니다. 서로 다른 두 단어의 내적은 언제나 0이라, '비슷함'을 표현할 수 없습니다.

**② TF-IDF**

```math
\text{tf-idf}(t, d) = \text{tf}(t, d) \times \log\frac{N}{\text{df}(t)}
```

한 문서에 자주 나오지만(tf) 다른 문서에는 드문(idf) 단어일수록 그 문서를 잘 대표한다고 봅니다. 구현마다 분모에 1을 더하는 등 변형이 있습니다.

**③ 코사인 유사도**

```math
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
```

두 벡터의 길이는 무시하고 '방향이 얼마나 같은지'만 잽니다. 1이면 같은 방향, 0이면 직각입니다.

## 핵심 논문과 자료

- **Spärck Jones (1972)**. A Statistical Interpretation of Term Specificity and Its Application in Retrieval. *Journal of Documentation*. — IDF(역문서 빈도) 개념의 출발점
- **Schuster & Nakajima (2012)**. Japanese and Korean Voice Search. *ICASSP 2012*. — WordPiece 토큰화의 원조. 일본어·한국어 음성 검색을 위해 고안
- **Sennrich, Haddow & Birch (2015)**. [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). *ACL 2016*. — BPE를 자연어 처리에 도입해 처음 보는 단어(OOV) 문제를 완화
- **Kudo (2018)**. [Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959). *ACL 2018*. — 유니그램 언어 모델 기반 서브워드 토큰화
- **Kudo & Richardson (2018)**. [SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing](https://arxiv.org/abs/1808.06226). *EMNLP 2018 (Demo)*. — 공백 없는 언어까지 다루는 언어 독립적 토크나이저

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_bpe_and_tfidf.ipynb](01_build_bpe_and_tfidf.ipynb) | 만들기 | **BPE 토크나이저와 TF-IDF 직접 만들기** — 공백·글자 단위 토큰화와 그 한계 / BPE 알고리즘 직접 구현하기 / 한국어 문장에 BPE 적용하고 어휘집 크기에 따른 변화 관찰하기 / 원-핫, BoW, TF-IDF 벡터 만들기 / 코사인 유사도로 비슷한 문서 찾기 |
| [02_use_pretrained_tokenizers.ipynb](02_use_pretrained_tokenizers.ipynb) | 가져다 쓰기 | **사전학습 토크나이저 비교하기** — 같은 한국어 문장을 여러 모델의 토크나이저로 잘라 보기 / 형태소 분석기(kiwipiepy)와 서브워드 토크나이저 비교 / 토큰 수가 비용과 속도에 미치는 영향 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 레고 블록 비유: 단어 / 서브워드 / 글자 단위
- BPE가 가장 자주 붙어 나오는 쌍을 하나씩 합쳐 가는 과정
- 원-핫 벡터 공간: 단어마다 축 하나, 모두 서로 직각
- 문서×단어 TF-IDF 히트맵

## 새로 나오는 용어

토큰(Token) · 토큰화(Tokenization) · 어휘집(Vocabulary) · 정수 인코딩(Integer Encoding) · 형태소(Morpheme) · 교착어(Agglutinative Language) · 서브워드(Subword) · BPE(Byte Pair Encoding) · OOV(Out-Of-Vocabulary) · 특수 토큰(Special Token) · 원-핫 벡터(One-hot Vector) · BoW(Bag of Words) · TF-IDF(Term Frequency-Inverse Document Frequency) · 코사인 유사도(Cosine Similarity)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

원-핫 벡터에서 '강아지'와 '개' 사이의 거리는 '강아지'와 '냉장고' 사이의 거리와 똑같습니다. 의미를 담은 벡터를 데이터에서 '학습'으로 얻을 수는 없을까요? 그러려면 먼저 기계가 어떻게 배우는지 알아야 합니다.

→ 다음: [1.3 기계는 어떻게 배우는가 — 신경망과 PyTorch 첫걸음](../ch03-neural-network-basics/README.md)
