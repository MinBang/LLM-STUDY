"""llmstudy: 강의에서 완성한 부품을 모아 두는 패키지.

각 장의 노트북에서 한 단계씩 만든 모듈 가운데 뒤 장에서 다시 쓰는 것은
이 패키지로 옮겨 둡니다. 예를 들어 1.9에서 완성한 멀티헤드 어텐션은
2막의 ViT(2.2)와 미니 GPT(2.8)에서 그대로 불러다 씁니다.

설치(저장소 최상위 폴더에서):
    pip install -e .

완성된 모듈:
    llmstudy.data         여러 장이 함께 쓰는 데이터셋 불러오기 (NSMC, 한영 뉴스 병렬 말뭉치, MNIST, Speech Commands, Zeroth-Korean)
    llmstudy.tokenizer    BPE 토크나이저 (1.2), 형태소 분석 도우미 (1.4)
    llmstudy.embedding    Skip-gram과 네거티브 샘플링, 이웃 단어와 유추 (1.4)
    llmstudy.charlm       글자 단위 언어 모델: 글자 어휘집, 배치, RNN·LSTM·GRU, 퍼플렉서티, 글 생성 (1.5)
    llmstudy.minikoen     연습용 한영 병렬 말뭉치 생성기 (1.7, 1.8, 1.10)
    llmstudy.seq2seq      GRU 인코더-디코더, 티처 포싱 학습, 그리디 디코딩, 빔 서치, BLEU (1.7), 어텐션 번역기 (1.8)
    llmstudy.attention    스케일드 닷-프로덕트 어텐션, 멀티헤드 어텐션, 마스크 (1.9)
    llmstudy.transformer  위치 인코딩, 인코더·디코더 블록, 트랜스포머 번역기 (1.10)
    llmstudy.bert         미니 BERT, 마스킹, 문장 분류 헤드 (1.11)
    llmstudy.vision       MNIST 텐서와 관통 과제 도구, 데이터 증강, 분류기 학습, 작은 CNN (2.1)
    llmstudy.vit          조각 자르기, 패치 임베딩, 비전 트랜스포머, 어텐션 롤아웃과 어텐션 거리 (2.2)
    llmstudy.mae          무작위 조각 가리기, 마스크 오토인코더(MAE) 사전학습, MAE 인코더로 ViT 만들기 (2.3)
    llmstudy.clip         손글씨 그림의 설명 글 짓기, 글자 단위 글 인코더, 미니 CLIP과 InfoNCE 학습 (2.4)
    llmstudy.audio        스펙트로그램, 멜 필터뱅크, MFCC, SpecAugment, 말한 숫자를 알아듣는 작은 트랜스포머 (2.5)
    llmstudy.asr          숫자를 이어 말한 소리 만들기, CTC 축약 규칙과 손실, 받아쓰기 트랜스포머, CER과 WER (2.6)
    llmstudy.codec        k-평균 코드북, 벡터 양자화와 RVQ, EnCodec 토큰 변환, 숫자를 말하는 미니 코덱 언어 모델 (2.7)
    llmstudy.gpt          미니 GPT, 다음 토큰 맞히기 학습, 창을 밀며 재는 퍼플렉서티, 온도·top-k·top-p 생성 (2.8)
    llmstudy.modern       RMSNorm, RoPE, SwiGLU, 그룹쿼리 어텐션과 KV 캐시, 전문가 혼합, 부품을 골라 끼우는 미니 GPT (2.9)
    llmstudy.align        채팅 템플릿과 손실 마스킹 SFT, 보상 모델(브래들리-테리), DPO, 감정 판정기 (2.10)
    llmstudy.lora         학습 메모리 계산, LoRA 층, absmax 양자화, RAG용 문서 쪼개기와 문장 임베딩 검색 (2.11)
    llmstudy.diffusion    노이즈 스케줄과 순방향 과정, 미니 DiT(adaLN-Zero), 노이즈·원본 예측 학습, DDPM·DDIM 샘플링과 분류기 없는 가이던스 (2.12)
    llmstudy.vlm          숫자 세상의 글, 글자 토크나이저, 프로젝터, 그림·소리를 미니 GPT에 잇는 미니 멀티모달 모델과 두 단계 학습 (2.13)
"""
