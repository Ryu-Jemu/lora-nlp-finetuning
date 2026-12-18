# lora-nlp-finetuning

> BERT CoLA 문장 분류 미세조정 및 mBART 불-영 기계번역 LoRA 경량 파인튜닝 실습

- **수행 시기 / 형태**: `2025.12` · 딥러닝 정규 교과 개인 실습 (과목 제공 베이스라인 스켈레톤 위 파인튜닝·평가 파이프라인 구현)
- **핵심 스택**: `PyTorch` · `Transformers` · `PEFT`

## 핵심 기능
- **BERT 문장 문법성 분류(`bert_cola_classification.ipynb`)**: `bert-base-uncased` 기반 GLUE CoLA 학습 데이터 `90:10` 분할(`seed=42`) 3에폭 미세조정 및 과제 시험 분할 정확도 `80.15%` 달성(긍정 비율 약 `70%` 불균형 데이터셋으로 공식 GLUE 리더보드 MCC 지표와 구분)
- **mBART 기계번역 Rank-8 LoRA(`mbart_lora_translation.ipynb`)**: `mbart-large-50`(`~611M`) 어텐션 `q_proj`·`v_proj`에 Rank-8 LoRA를 적용한 IWSLT2017 프랑스어→영어 1에폭 경량 학습 및 평가(부분집합 학습 `5,000` / 검증 `890` / 시험 `100문장` 기준 `BLEU 38.716`)

## 핵심 트러블슈팅 및 검증
- **`datasets` 로더 스크립트 차단 오류 및 단일 Colab GPU VRAM 초과 해결**
  - **원인**: 최신 `datasets` 버전에서 `iwslt2017` 원격 스크립트 로드가 차단되고 `mbart-large-50` 전체 가중치 미세조정 시 단일 GPU 메모리 한계 초과 발생
  - **해결**: `datasets==2.21.0` 버전 고정으로 데이터 파이프라인을 복구하고 PEFT LoRA(`r=8`) + `fp16` 혼합정밀도 + `gradient_accumulation_steps=4` 조합으로 단일 GPU VRAM 한도 내 학습·추론 완주(부분집합 실습 수치임을 명시해 전체 벤치마크와 구분)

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
