# 1.1 자연어 처리의 긴 여정 — 규칙에서 통계까지

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [1막](../README.md) › 1.1  
> 이전: — · 다음: [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../ch02-text-to-numbers/README.md)

**한 줄 요약** — 컴퓨터에게 말을 가르치려던 70여 년의 시도를 훑어보고, 이 강의 전체를 꿰뚫는 '언어 모델'을 n-gram으로 직접 만들어 봅니다.

**비유로 먼저 보기** — 언어 모델은 '다음 단어 맞히기 게임'을 하는 기계입니다. 스마트폰 키보드가 "오늘 저녁에" 다음에 "뭐", "같이", "시간"을 추천하는 자동 완성을 떠올려 보세요.

| 계보 속 위치 | 내용 |
|---|---|
| 시대·모델 | 규칙 기반 → 통계 기반(n-gram) |
| 풀어낸 문제 | 사람이 규칙을 일일이 적는 대신, 데이터에서 단어의 확률을 배운다 |
| 남긴 문제 | 처음 보는 단어 조합에 약하고(희소성), 바로 앞 몇 단어밖에 보지 못한다 |

## 이 장에서 던지는 질문

- 컴퓨터가 사람의 말을 '이해한다'는 것은 무슨 뜻일까요?
- 문법 규칙을 하나하나 적어 주는 방식은 왜 한계에 부딪혔을까요?
- 문장에 '확률'을 매긴다는 것은 어떤 발상일까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 자연어 처리의 세 시대(규칙 기반, 통계 기반, 신경망 기반)를 구분하고 각 시대의 한계를 설명할 수 있습니다.
- 언어 모델이 무엇이고 왜 자연어 처리의 중심 문제인지 설명할 수 있습니다.
- n-gram 언어 모델을 직접 만들고 퍼플렉서티로 성능을 잴 수 있습니다.
- n-gram의 한계(희소성, 짧은 문맥)를 실험으로 확인할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: 파이썬 기초(리스트, 딕셔너리, 반복문)
- **수학** ([0막](../../act0-math/README.md), 구성 예정): 확률과 조건부 확률, 확률의 연쇄 법칙, 최대우도 추정, 지수와 로그

## 이야기 흐름

1. 자연어 처리란? — 번역, 검색, 챗봇, 요약처럼 우리가 매일 쓰는 기술
2. 규칙 기반 시대(1950~1980년대): 튜링 테스트, 조지타운-IBM 번역 실험, ELIZA, 그리고 끝없이 늘어나는 규칙
3. 통계 기반 시대(1990~2000년대): "언어학자를 한 명 내보낼 때마다 성능이 오른다"는 농담이 나온 이유
4. 언어 모델: 문장에 확률을 매기는 기계
5. n-gram: '바로 앞 몇 단어만 본다'는 가정(마르코프 가정)으로 계산 가능하게 만들기
6. 성능 재기: 퍼플렉서티(헷갈리는 정도)
7. 한계: 처음 보는 조합은 확률 0 — 희소성 문제와 스무딩
8. 자연어 처리 과제 지도: 분류, 태깅, 번역, 생성 — 이 강의에서 만날 과제들

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../STYLE_GUIDE.md)를 따릅니다.

**① 문장 확률과 확률의 연쇄 법칙**

```math
P(w_1, w_2, \dots, w_n) = \prod_{t=1}^{n} P(w_t \mid w_1, \dots, w_{t-1})
```

문장 전체의 확률은 '앞 단어들이 주어졌을 때 다음 단어가 나올 확률'을 차례로 곱한 것입니다.

**② 마르코프 가정(바이그램)**

```math
P(w_t \mid w_1, \dots, w_{t-1}) \approx P(w_t \mid w_{t-1})
```

먼 과거는 잊고 바로 앞 단어 하나만 보고 다음 단어를 맞힌다고 가정합니다.

**③ 최대우도 추정: 세어서 나누기**

```math
P(w_t \mid w_{t-1}) = \frac{C(w_{t-1}, w_t)}{C(w_{t-1})}
```

'오늘' 뒤에 '저녁'이 나온 횟수를 '오늘'이 나온 횟수로 나누면 확률이 됩니다.

**④ 퍼플렉서티**

```math
\mathrm{PPL} = P(w_1, \dots, w_N)^{-\frac{1}{N}} = \exp\left(-\frac{1}{N}\sum_{t=1}^{N}\log P(w_t \mid w_{<t})\right)
```

모델이 매 순간 평균 몇 개의 후보 사이에서 헷갈리는지를 뜻합니다. 낮을수록 좋습니다.

**⑤ 라플라스(더하기 1) 스무딩**

```math
P(w_t \mid w_{t-1}) = \frac{C(w_{t-1}, w_t) + 1}{C(w_{t-1}) + |V|}
```

한 번도 못 본 조합에도 작은 확률을 나눠 주어 확률 0을 피합니다.

## 핵심 논문과 자료

- **Shannon (1948)**. A Mathematical Theory of Communication. *Bell System Technical Journal*. — 정보이론의 출발점. 영어 글자·단어의 n-gram 근사로 '그럴듯한 문장'을 만들어 보인 최초의 언어 모델 실험
- **Turing (1950)**. Computing Machinery and Intelligence. *Mind*. — '기계가 생각할 수 있는가'를 대화로 판정하자는 튜링 테스트 제안
- **Weizenbaum (1966)**. ELIZA — A Computer Program for the Study of Natural Language Communication between Man and Machine. *Communications of the ACM*. — 규칙(패턴 매칭)만으로 상담사를 흉내 낸 최초의 챗봇
- **Brown, Della Pietra, Della Pietra & Mercer (1993)**. The Mathematics of Statistical Machine Translation: Parameter Estimation. *Computational Linguistics*. — IBM 모델. 번역을 확률 문제로 바꾼 통계적 기계 번역의 기초
- **Chen & Goodman (1999)**. An Empirical Study of Smoothing Techniques for Language Modeling. *Computer Speech & Language*. — n-gram 스무딩 기법을 체계적으로 비교한 고전
- Jurafsky & Martin, 『Speech and Language Processing』 3판 초안 — 3장 N-gram Language Models

> 전체 논문을 연도순으로 보려면 [논문 계보](../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_ngram_lm.ipynb](01_build_ngram_lm.ipynb) | 만들기 | **n-gram 언어 모델 직접 만들기** — 한국어 문장 말뭉치 준비와 단어 세기 / 바이그램·트라이그램 확률표 만들기 / 언어 모델로 문장 생성하기 / 퍼플렉서티 계산하기 / 희소성 문제 확인과 스무딩 비교 |
| [02_use_nlp_pipelines.ipynb](02_use_nlp_pipelines.ipynb) | 가져다 쓰기 | **사전학습 모델로 자연어 처리 맛보기** — Hugging Face pipeline 소개 / 감성 분석, 번역, 요약, 문장 생성 실행해 보기 / 이 강의를 마치면 이 상자 안을 알게 됩니다: 강의 지도 미리 보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 자연어 처리 70년 연표(규칙 → 통계 → 신경망 → 트랜스포머)
- 스마트폰 자동 완성으로 보는 '다음 단어 맞히기'
- 바이그램 횟수표가 확률표로 바뀌는 과정
- 희소성: 거대한 표의 대부분이 0으로 비어 있는 모습

## 새로 나오는 용어

자연어 처리(Natural Language Processing, NLP) · 말뭉치(Corpus) · 언어 모델(Language Model) · n-gram(n-gram) · 마르코프 가정(Markov Assumption) · 최대우도 추정(Maximum Likelihood Estimation, MLE) · 퍼플렉서티(Perplexity, PPL) · 희소성(Sparsity) · 스무딩(Smoothing)

> 쉬운 설명은 [용어 사전](../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

n-gram은 '강아지'와 '개'가 비슷하다는 사실을 모릅니다. 단어를 그저 서로 다른 기호로만 다루기 때문입니다. 그렇다면 단어를 숫자로 어떻게 표현해야 할까요?

→ 다음: [1.2 텍스트를 숫자로 — 토큰화와 단어 표현](../ch02-text-to-numbers/README.md)
