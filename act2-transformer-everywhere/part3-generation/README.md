# 3부 생성 — 트랜스포머, 만들어 내다

> [2막](../README.md) › 3부 생성

다음 토큰 예측을 끝까지 키운 GPT를 직접 만들고, 현대 LLM의 부품, 사람의 뜻에 맞추는 AI 정렬, 적은 자원으로 고쳐 쓰는 LoRA와 RAG, 그리고 그림을 그리는 확산 모델과 DiT까지 다룹니다.

## 장 목록

| 장 | 제목 | 실습 노트북 | 1막과의 연결 |
|---|---|---|---|
| 2.8 | [다음 토큰을 맞혀라 — GPT와 언어 생성](ch08-gpt/README.md) | [01_build_mini_gpt.ipynb](ch08-gpt/01_build_mini_gpt.ipynb)<br>[02_lab_scaling_law.ipynb](ch08-gpt/02_lab_scaling_law.ipynb)<br>[03_use_pretrained_llm.ipynb](ch08-gpt/03_use_pretrained_llm.ipynb) | 언어 모델(1.1), 인과 마스크(1.9), 디코더 블록(1.10), GPT-1(1.11) |
| 2.9 | [오늘날의 LLM은 어떻게 생겼나 — 현대 트랜스포머 해부](ch09-modern-llm-architecture/README.md) | [01_build_modern_llm.ipynb](ch09-modern-llm-architecture/01_build_modern_llm.ipynb)<br>[02_lab_parts_ablation.ipynb](ch09-modern-llm-architecture/02_lab_parts_ablation.ipynb)<br>[03_use_model_configs.ipynb](ch09-modern-llm-architecture/03_use_model_configs.ipynb) | 트랜스포머 부품 전체(1.9, 1.10), 미니 GPT(2.8) |
| 2.10 | [사람의 뜻에 맞추기 — 지시 학습과 AI 정렬](ch10-instruction-tuning-and-alignment/README.md) | [01_build_sft_and_dpo.ipynb](ch10-instruction-tuning-and-alignment/01_build_sft_and_dpo.ipynb)<br>[02_use_trl.ipynb](ch10-instruction-tuning-and-alignment/02_use_trl.ipynb) | 미세조정(1.11), 교차 엔트로피(1.3), 미니 GPT(2.8) |
| 2.11 | [적은 자원으로 고쳐 쓰기 — LoRA와 RAG](ch11-lora-and-rag/README.md) | [01_build_lora.ipynb](ch11-lora-and-rag/01_build_lora.ipynb)<br>[02_use_peft_and_rag.ipynb](ch11-lora-and-rag/02_use_peft_and_rag.ipynb) | 행렬 곱(1.3), 임베딩과 코사인 유사도(1.4), 대조 학습(2.4), 미니 GPT(2.8) |
| 2.12 | [그림을 그리는 트랜스포머 — 확산 모델과 DiT](ch12-image-generation/README.md) | [01_build_mini_dit.ipynb](ch12-image-generation/01_build_mini_dit.ipynb)<br>[02_use_diffusers.ipynb](ch12-image-generation/02_use_diffusers.ipynb) | ViT(2.2), CLIP(2.4), 층 정규화(1.10), 크로스 어텐션(1.10) |

## 이 부를 마치면

- 미니 GPT를 만들고 현대식 부품(RoPE, RMSNorm, KV 캐시 등)으로 업그레이드할 수 있습니다.
- SFT, RLHF, DPO의 원리를 설명하고, SFT와 DPO를 작은 모델에 적용할 수 있습니다.
- LoRA와 RAG로 LLM을 내 문제에 맞춰 쓸 수 있습니다.
- 확산 모델의 원리를 설명하고 미니 DiT로 이미지를 생성할 수 있습니다.
