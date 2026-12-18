# lora-nlp-finetuning

> BERT CoLA 문장 분류 미세조정 및 mBART 불-영 기계번역 LoRA 경량 파인튜닝 실습

- **수행 시기 / 형태**: `2025.12` · 딥러닝 정규 교과 개인 실습
- **핵심 스택**: `PyTorch` · `Transformers` · `PEFT`

## 핵심 기능
- **BERT 문장 문법성 분류(`bert_cola_classification.ipynb`)**: `bert-base-uncased` 기반 GLUE CoLA 학습 데이터 `90:10` 분할(`seed=42`) 3에폭 미세조정 및 평가 파이프라인(과제 시험 분할 정확도 `80.15%` 실행 출력 보존)
- **mBART 기계번역 LoRA 파인튜닝(`mbart_lora_translation.ipynb`)**: `mbart-large-50`의 어텐션 `q_proj`·`v_proj`에 Rank-8 LoRA를 적용한 IWSLT2017 프랑스어→영어 번역 학습·평가(부분집합 학습 5,000 / 검증 890 / 시험 100문장 기준 `BLEU 38.716` 출력 보존)

## 핵심 트러블슈팅 및 검증
- **데이터셋 스크립트 호환성 오류 및 단일 GPU VRAM 한계 극복**
  - **원인**: 최신 `datasets` 패키지에서 `iwslt2017` 로더 스크립트 실행 차단 및 `mbart-large-50` 전체 파인튜닝 시 Colab GPU 메모리 초과 발생
  - **해결**: `datasets==2.21.0` 버전 고정으로 데이터 파이프라인을 복구하고, PEFT LoRA(`r=8`) + `fp16` 혼합정밀도 + `gradient_accumulation_steps=4` 설정으로 메모리 한도 내 학습·평가 완주(부분집합 실습 수치로 공식 전체 벤치마크 성적과 구분)

## 빠른 실행
```bash
pip install torch transformers "datasets==2.21.0" evaluate sacrebleu sentencepiece accelerate peft
jupyter notebook
```

## 디렉터리 구조
```text
├── bert_cola_classification.ipynb   # BERT-base GLUE CoLA 문장 분류 미세조정 및 실행 로그
└── mbart_lora_translation.ipynb     # mBART-large-50 IWSLT2017 불-영 번역 LoRA 학습 및 실행 로그
```
