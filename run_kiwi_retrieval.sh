#!/usr/bin/env bash
# 사용: evaluation/run_kiwi_retrieval.sh — Kiwi 변형 검색층 측정. 모두 M1 설정, M1 1회차 질의 확장 재사용.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
EXP=evaluation/results/retrieval_P_M1_run1.jsonl
run() { local tag=$1 tok=$2 col=$3 budget=$4
  SPARSE_TOKENIZER=$tok $PY -m evaluation.retrieval_eval --cond P --run 1 --variants A,B,D --budget "$budget" --collection "$col" --expansions "$EXP" --tag "$tag"; }
run _K0 regex meetbowl-eval-pdf 20000          # 기준선 재현(같은 확장으로 M1 1회차와 같은지)
run _K1 kiwi meetbowl-eval-pdf-kiwi 20000      # sparse만 Kiwi
run _K2 kiwi meetbowl-eval-pdf-kiwisp 20000    # 띄어쓰기 복원 + 재임베딩 + Kiwi
run _K2b kiwi meetbowl-eval-pdf-kiwisp 26400   # K2 + 한도를 늘어난 글자 수(32%)만큼
