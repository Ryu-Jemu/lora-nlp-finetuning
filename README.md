# lora-nlp-finetuning

- **한 줄 요약**: BERT CoLA 문장 분류 미세조정 및 mBART 불-영 기계번역 LoRA 경량 파인튜닝 실습
- **수행 시기 / 형태**: `2025.12` · 딥러닝 정규 교과 개인 실습 (과목 제공 베이스라인 스켈레톤 기반 파인튜닝·평가 파이프라인 구현)
- **핵심 스택**: `PyTorch` · `Transformers` · `PEFT`

## 실험 실행 결과 요약

<img src="docs/images/lora-nlp-results.svg" width="840" alt="BERT CoLA 분류 및 mBART Rank-8 LoRA 번역 실제 노트북 실행 결과" />

## 내 역할 및 수행 작업
- **역할**: 문장 문법성 분류(BERT)와 다국어 신경망 기계번역 경량 미세조정(mBART + PEFT LoRA) 2종 학습·평가 노트북 개인 단독 구현 및 실행 검증
- **수행 작업**
  - **BERT GLUE CoLA 미세조정 파이프라인(`bert_cola_classification.ipynb`)**: `bert-base-uncased` 토크나이징, 학습 데이터 `90:10` 고정 시드(`seed=42`) 분할, `3에폭` 학습·검증 루프 및 분리 시험셋 평가 구현
  - **mBART-large-50 Rank-8 LoRA 기계번역 파이프라인(`mbart_lora_translation.ipynb`)**: `en_XX` 타깃 BOS 토큰 강제 설정, 어텐션 `q_proj`·`v_proj` 대상 LoRA(`r=8`, `lora_alpha=32`, `lora_dropout=0.1`) 주입 및 `sacrebleu` 생성 디코딩 평가 구현

## 핵심 기능
- **시퀀스 분류 전체 미세조정 vs Seq2Seq PEFT 경량 미세조정 대조**: `110M` 규모 인코더 모델의 전체 미세조정과 `611M` 규모 다국어 생성 모델의 어댑터 기반 메모리 절감 학습을 각각 구현·검증
- **실행 출력 로그 보존**: 전 에폭 학습 손실과 최종 평가 지표 셀 출력을 노트북 내부에 그대로 보존해 즉시 대조 가능

## 문제 해결 과정 및 성과
- **`datasets` 원격 로더 스크립트 차단으로 인한 데이터 적재 중단 해결**
  - **문제 및 원인**: 최신 `datasets` 버전에서 `iwslt2017` 원격 Python 로더 스크립트 실행이 차단되어 불-영 병렬 코퍼스 로드 실패 발생
  - **해결 과정 및 성과**: 호환 버전(`datasets==2.21.0`) 고정 및 전처리 콜레이터(`pad_to_multiple_of=8`, `label_pad_token_id=-100`) 구성을 통해 학습 `5,000`·검증 `890`·시험 `100문장` 파이프라인 정상 복구
- **단일 Colab GPU 환경의 `mBART-large-50`(`~611M`) 메모리 초과 해소**
  - **문제 및 원인**: `611M` 다국어 생성 모델을 단일 Colab GPU에서 전체 가중치 파인튜닝할 경우 VRAM 한계 초과(OOM) 발생
  - **해결 과정**: PEFT Rank-8 LoRA(`q_proj`·`v_proj`)에 `fp16` 혼합정밀도와 배치 `4` × `gradient_accumulation_steps=4`(실효 배치 `16`)를 결합
  - **검증 및 성과**: 단일 GPU VRAM 한도 내에서 OOM 없이 1에폭 학습 및 `sacrebleu` 생성 추론을 완주해 부분집합 **`BLEU 38.716`** 달성, BERT CoLA 과제 분할 **`3에폭 손실 0.4897 → 0.2085` 및 정확도 `80.15%`** 확인
  - **평가 경계**: 과제 커스텀 분할(원본 GLUE `validation` 분리 활용) 및 부분집합(`100문장`) 기준 수치로 긍정 약 `70%` 불균형 분포에 따른 공식 GLUE MCC 지표·전체 벤치마크 성적과 구분

## 빠른 실행
```bash
pip install torch transformers "datasets==2.21.0" evaluate sacrebleu sentencepiece accelerate peft
jupyter notebook
```

## 디렉터리 구조
```text
├── bert_cola_classification.ipynb   # BERT-base GLUE CoLA 90:10 분할 미세조정 및 실행 출력
├── mbart_lora_translation.ipynb     # mBART-large-50 IWSLT2017 부분집합 Rank-8 LoRA 학습 및 출력
└── docs/images/                     # 노트북 실측 손실·정확도·BLEU 요약 차트
```
