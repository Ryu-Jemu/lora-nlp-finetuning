# lora-nlp-finetuning

- **한 줄 요약**: BERT CoLA 문장 분류 미세조정 및 mBART 불-영 기계번역 LoRA 경량 파인튜닝 실습
- **수행 시기 / 형태**: `2025.12` · 딥러닝 정규 교과 개인 실습 (과목 제공 베이스라인 스켈레톤 기반 파인튜닝·평가 파이프라인 구현)
- **핵심 스택**: `PyTorch` · `Transformers` · `PEFT`

## 핵심 기능
- **BERT 문장 문법성 분류(`bert_cola_classification.ipynb`)**: `bert-base-uncased` 기반 GLUE CoLA 학습 데이터 `90:10` 분할(`seed=42`) `3에폭` 미세조정 및 과제 시험 분할 정확도 `80.15%` 확인(비공개 공식 GLUE Test 대신 원본 GLUE `validation` 분할을 시험용으로 분리 활용, 긍정 약 `70%` 불균형 분포에 따른 공식 지표 MCC와 구분)
- **mBART 기계번역 Rank-8 LoRA(`mbart_lora_translation.ipynb`)**: `mbart-large-50`(`~611M`) 어텐션 `q_proj`·`v_proj`에 LoRA(`r=8`, `lora_alpha=32`, `lora_dropout=0.1`)를 적용하고 배치 `4` × `gradient_accumulation_steps=4`(실효 배치 `16`)·`fp16` 조건으로 IWSLT2017 불→영 `1에폭` 학습(부분집합 학습 `5,000` / 검증 `890` / 시험 `100문장` 기준 `BLEU 38.716`)

## 핵심 트러블슈팅 및 검증
- **`datasets` 원격 데이터셋 로더 스크립트 실행 차단 해결**
  - **원인**: 최신 `datasets` 패키지에서 `iwslt2017` 원격 Python 로더 스크립트 실행이 기본 차단되어 데이터 적재 단계 중단 발생
  - **해결**: `datasets==2.21.0` 버전 고정으로 IWSLT2017 불-영 병렬 코퍼스 전처리 파이프라인 복구
- **단일 Colab GPU 환경의 `mBART-large-50` 전체 미세조정 VRAM 한계 해소**
  - **원인**: 약 `611M` 파라미터 다국어 Seq2Seq 모델을 단일 Colab GPU에서 전체 가중치 미세조정할 경우 메모리 초과 발생
  - **해결**: PEFT LoRA(`r=8`, `q_proj`·`v_proj`) + `fp16` 혼합정밀도 + 누적 배치(`4`) 조합으로 단일 GPU 한도 내 학습·`sacrebleu` 생성 평가 완주(부분집합 실습 수치로 공식 전체 벤치마크와 구분)

## 빠른 실행
```bash
pip install torch transformers "datasets==2.21.0" evaluate sacrebleu sentencepiece accelerate peft
jupyter notebook
```

## 디렉터리 구조
```text
├── bert_cola_classification.ipynb   # BERT-base GLUE CoLA 90:10 분할 미세조정 및 실행 출력
└── mbart_lora_translation.ipynb     # mBART-large-50 IWSLT2017 부분집합 Rank-8 LoRA 학습 및 출력
```
