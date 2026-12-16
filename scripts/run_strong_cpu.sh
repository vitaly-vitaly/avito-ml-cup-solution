#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export POLARS_MAX_THREADS=2
RUN="${RUN:-runs/strong-cpu-reproduction}"
WORKERS="${WORKERS:-8}"
THREADS="${THREADS:-16}"
if [[ -e "$RUN" || -e "${RUN}-lambda" || -e "${RUN}-xendcg" || -e "${RUN}-stats" || -e "${RUN}-embedding" ]]; then
  echo "Choose a new RUN directory; existing experiments are preserved." >&2
  exit 1
fi
.venv/bin/python scripts/download_data.py
for FRACTION in 0.03125 0.0625; do
  OPENBLAS_NUM_THREADS=1 .venv/bin/python -m avito.prepare --split train --fraction "$FRACTION" --workers "$WORKERS" --output "artifacts/features/train-${FRACTION}-seed-42"
done
for SPLIT in val test; do
  OPENBLAS_NUM_THREADS=1 .venv/bin/python -m avito.prepare --split "$SPLIT" --workers "$WORKERS" --output "artifacts/features/$SPLIT"
done
.venv/bin/python -m avito.statistics
for SPLIT in train val; do
  BASE="artifacts/features/$SPLIT"
  if [[ "$SPLIT" == train ]]; then BASE=artifacts/features/train-0.0625-seed-42; fi
  OPENBLAS_NUM_THREADS=1 .venv/bin/python -m avito.add_statistics --base-cache "$BASE" --output "artifacts/with_stats/$SPLIT" --workers "$WORKERS"
done
for SPLIT in train val test; do
  BASE="artifacts/features/$SPLIT"
  if [[ "$SPLIT" == train ]]; then BASE=artifacts/features/train-0.03125-seed-42; fi
  OPENBLAS_NUM_THREADS=1 .venv/bin/python -m avito.enrich --base-cache "$BASE" --output "artifacts/enriched/$SPLIT" --workers "$WORKERS"
done
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m avito.add_statistics --base-cache artifacts/enriched/test --output artifacts/strong_test --workers "$WORKERS"
.venv/bin/python -u -m avito.train --train-cache artifacts/features/train-0.0625-seed-42 --threads "$THREADS" --output "${RUN}-lambda"
.venv/bin/python -u -m avito.train --train-cache artifacts/features/train-0.0625-seed-42 --threads "$THREADS" --objective rank_xendcg --seed 666 --output "${RUN}-xendcg"
.venv/bin/python -u -m avito.train --train-cache artifacts/with_stats/train --val-cache artifacts/with_stats/val --threads "$THREADS" --objective rank_xendcg --seed 666 --early-stopping 60 --output "${RUN}-stats"
.venv/bin/python -u -m avito.train --train-cache artifacts/enriched/train --val-cache artifacts/enriched/val --threads "$THREADS" --objective rank_xendcg --seed 666 --iterations 800 --early-stopping 60 --output "${RUN}-embedding"
.venv/bin/python -u -m avito.linear_stack "${RUN}-lambda" "${RUN}-xendcg" "${RUN}-stats" "${RUN}-embedding" --regularization 100 --cv-folds 3 --refit --output "$RUN"
.venv/bin/python -u -m avito.predict --cache artifacts/strong_test --model "$RUN/bundle.json" --output "$RUN/submission.parquet" --threads "$THREADS"
