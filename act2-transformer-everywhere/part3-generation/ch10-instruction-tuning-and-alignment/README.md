# 2.10 사람의 뜻에 맞추기 — 지시 학습과 AI 정렬

> **상태**: 설계 완료 · 본문 집필 예정  
> **위치**: [2막](../../README.md) › [3부 생성](../README.md) › 2.10  
> 이전: [2.9 오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](../ch09-modern-llm-architecture/README.md) · 다음: [2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG](../ch11-lora-and-rag/README.md)

**한 줄 요약** — 글을 이어 쓰기만 하던 언어 모델이 어떻게 질문에 답하고 지시를 따르는 어시스턴트가 될까요? 지도 미세조정(SFT), 인간 피드백 기반 강화학습(RLHF), DPO, 그리고 추론(reasoning) 모델까지 AI 정렬(alignment)의 흐름을 배웁니다.

**비유로 먼저 보기** — 사전학습만 마친 모델은 '아는 것은 많지만 일하는 법은 모르는 신입'입니다. SFT는 모범 답안을 보여 주며 일을 가르치는 실무 교육이고, RLHF와 DPO는 '이 답보다 저 답이 낫다'는 선배의 피드백으로 감각을 다듬는 과정입니다.

**1막과의 연결** — 미세조정(1.11), 교차 엔트로피(1.3), 미니 GPT(2.8)

## 이 장에서 던지는 질문

- "대한민국의 수도는?"이라고 물으면 사전학습 모델은 왜 답 대신 "일본의 수도는?"처럼 비슷한 질문을 이어 쓸까요?
- '좋은 답'을 어떻게 숫자로 정의할까요?
- 강화학습 없이도 사람의 선호를 배울 수 있을까요?

## 학습 목표

이 장을 마치면 다음을 할 수 있습니다.

- 사전학습 → SFT → 선호 학습으로 이어지는 3단계를 설명할 수 있습니다.
- 채팅 템플릿과 손실 마스킹(답변 부분만 학습)을 구현할 수 있습니다.
- 보상 모델(브래들리-테리 모형)과 PPO 기반 RLHF의 흐름, KL 페널티의 역할을 설명할 수 있습니다.
- DPO 손실을 이해하고 직접 구현할 수 있습니다.
- 생각의 사슬과 추론 모델(검증 가능한 보상을 쓰는 강화학습)의 핵심을 설명할 수 있습니다.
- AI 정렬의 한계(보상 해킹, 아첨, 환각)를 설명할 수 있습니다.

## 미리 알아 둘 것

- **앞선 내용**: [2.8 다음 토큰을 맞혀라 — GPT와 언어 생성](../ch08-gpt/README.md)
- **수학** ([0막](../../../act0-math/README.md), 구성 예정): KL 발산, 시그모이드·tanh·소프트맥스, 기댓값과 분산, 지수와 로그

## 이야기 흐름

1. 이어 쓰기 기계와 어시스턴트의 차이
2. 지도 미세조정(SFT): 지시-응답 데이터, 채팅 템플릿, 손실 마스킹
3. 선호 데이터: 두 답 중 어느 쪽이 나은가
4. 보상 모델: 브래들리-테리 모형
5. RLHF: PPO로 보상을 높이되, KL 페널티로 원래 모델에서 너무 멀어지지 않게
6. DPO(2023): 보상 모델 없이 선호를 바로 학습
7. AI 피드백과 원칙 기반 AI 정렬(Constitutional AI)
8. 생각의 사슬과 추론 모델: 검증 가능한 보상으로 '생각하는 법' 강화하기
9. AI 정렬의 한계: 보상 해킹, 아첨, 환각

## 핵심 수식 미리 보기

> 본문에서는 수식마다 **기호 풀이 → 말로 읽기 → 숫자 예시 → 코드 한 줄** 순서로 풀어 설명합니다. 형식은 [집필 가이드](../../../STYLE_GUIDE.md)를 따릅니다.

**① SFT 손실(답변만 학습)**

```math
L_{\text{SFT}} = -\sum_{t \in \text{response}} \log \pi_\theta(y_t \mid \mathbf{x}, y_{<t})
```

질문 부분은 손실에서 빼고, 답변 토큰만 맞히도록 학습합니다.

**② 보상 모델(브래들리-테리)**

```math
P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big), \qquad L_{\text{RM}} = -\log \sigma\big(r(x, y_w) - r(x, y_l)\big)
```

사람이 고른 답(y_w)의 점수가 버린 답(y_l)보다 높아지도록 보상 모델을 학습합니다.

**③ RLHF의 목표**

```math
\max_{\pi_\theta} \; \mathbb{E}_{x,\, y \sim \pi_\theta}\big[r(x, y)\big] - \beta\, \mathrm{KL}\big(\pi_\theta(\cdot \mid x) \,\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big)
```

보상은 높이되, 원래 모델(π_ref)에서 너무 멀어지면 벌점을 줍니다. 고무줄에 묶인 채 앞으로 나아가는 모습입니다.

**④ DPO 손실**

```math
L_{\text{DPO}} = -\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
```

좋은 답의 확률은 기준 모델보다 올리고, 나쁜 답의 확률은 내리도록 직접 학습합니다. 보상 모델과 강화학습 없이 RLHF와 같은 목표에 다가갑니다.

## 핵심 논문과 자료

- **Bradley & Terry (1952)**. Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. *Biometrika*. — 두 대상 중 어느 쪽이 나은지를 확률로 모델링(브래들리-테리 모형)
- **Christiano et al. (2017)**. [Deep Reinforcement Learning from Human Preferences](https://arxiv.org/abs/1706.03741). *NeurIPS 2017*. — 사람의 선호 비교로 보상을 학습하는 RLHF의 원형
- **Schulman, Wolski, Dhariwal, Radford & Klimov (2017)**. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). *arXiv*. — PPO. 안정적인 정책 최적화 알고리즘
- **Stiennon et al. (2020)**. [Learning to Summarize from Human Feedback](https://arxiv.org/abs/2009.01325). *NeurIPS 2020*. — 언어 모델에 RLHF를 적용한 요약 연구
- **Bai et al. (2022)**. [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073). *arXiv*. — 원칙(헌법)과 AI 피드백을 쓰는 AI 정렬 방법
- **Ouyang et al. (2022)**. [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155). *NeurIPS 2022*. — InstructGPT. SFT → 보상 모델 → PPO 3단계 레시피
- **Wei et al. (2022)**. [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903). *NeurIPS 2022*. — 생각의 사슬(CoT) 프롬프팅
- **Rafailov et al. (2023)**. [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290). *NeurIPS 2023*. — DPO. 보상 모델과 강화학습 없이 선호를 직접 학습
- **DeepSeek-AI (2025)**. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). *arXiv*. — 검증 가능한 보상의 강화학습으로 추론 능력을 끌어올림

> 전체 논문을 연도순으로 보려면 [논문 계보](../../../PAPERS.md)를 참고하세요.

## 실습 노트북

| 노트북 | 종류 | 내용 |
|---|---|---|
| [01_build_sft_and_dpo.ipynb](01_build_sft_and_dpo.ipynb) | 만들기 | **SFT와 DPO 직접 구현하기** — 채팅 템플릿 만들기 / 손실 마스킹을 적용한 SFT 구현 / 작은 선호 데이터 준비 / DPO 손실 직접 구현과 학습 / 학습 전후 응답 비교 |
| [02_use_trl.ipynb](02_use_trl.ipynb) | 가져다 쓰기 | **TRL 라이브러리로 SFT와 DPO 하기** — TRL로 SFT 재현 / TRL로 DPO 재현 / 공개 모델의 채팅 템플릿 살펴보기 |

> 종류: **만들기**(직접 구현하고 학습) · **가져다 쓰기**(사전학습 모델 활용) · **실험**(현상을 관찰하는 짧은 실험)

## 그림 계획

- 아는 것은 많지만 일하는 법은 모르는 신입
- 사전학습 → SFT → 선호 학습 3단계 파이프라인
- 손실 마스킹: 질문은 회색, 답변만 색칠
- 보상 모델의 쌍 비교
- KL 페널티를 고무줄로 표현한 그림
- RLHF와 DPO 구조 비교

## 새로 나오는 용어

AI 정렬(AI Alignment) · 지시 학습(Instruction Tuning) · 지도 미세조정(Supervised Fine-Tuning, SFT) · 채팅 템플릿(Chat Template) · 손실 마스킹(Loss Masking) · 선호 데이터(Preference Data) · 보상 모델(Reward Model) · 강화학습(Reinforcement Learning, RL) · 정책(Policy) · RLHF(Reinforcement Learning from Human Feedback) · KL 발산(Kullback-Leibler Divergence) · DPO(Direct Preference Optimization) · 생각의 사슬(Chain-of-Thought, CoT) · 추론 모델(Reasoning Model) · 보상 해킹(Reward Hacking) · 환각(Hallucination)

> 쉬운 설명은 [용어 사전](../../../GLOSSARY.md)에 있습니다.

## 남은 문제, 그리고 다음 장

이 모든 과정을 수십억 개 파라미터를 모두 고쳐 가며 하려면 GPU가 너무 많이 듭니다. 그리고 모델이 학습한 뒤에 생긴 지식은 어떻게 알려 줄까요?

→ 다음: [2.11 적은 자원으로 고쳐 쓰기 — LoRA와 RAG](../ch11-lora-and-rag/README.md)
