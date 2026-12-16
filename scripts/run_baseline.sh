#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export POLARS_MAX_THREADS=2
FRACTION="${FRACTION:-0.0625}"
SEED="${SEED:-42}"
WORKERS="${WORKERS:-8}"
THREADS="${THREADS:-16}"
RUN="${RUN:-runs/strong-baseline}"
TRAIN_CACHE="artifacts/features/train-${FRACTION}-seed-${SEED}"
.venv/bin/python scripts/download_data.py
.venv/bin/python -m avito.prepare --split train --fraction "$FRACTION" --seed "$SEED" --workers "$WORKERS" --output "$TRAIN_CACHE"
.venv/bin/python -m avito.prepare --split val --workers "$WORKERS" --output artifacts/features/val
.venv/bin/python -m avito.prepare --split test --workers "$WORKERS" --output artifacts/features/test
.venv/bin/python -u -m avito.train --train-cache "$TRAIN_CACHE" --output "${RUN}-lambdarank" --seed "$SEED" --threads "$THREADS"
.venv/bin/python -u -m avito.train --train-cache "$TRAIN_CACHE" --output "${RUN}-xendcg" --objective rank_xendcg --seed "$((SEED + 624))" --threads "$THREADS"
.venv/bin/python -m avito.blend "${RUN}-lambdarank" "${RUN}-xendcg" --output "$RUN"
.venv/bin/python -m avito.predict --model "$RUN/bundle.json" --output "$RUN/submission.parquet" --threads "$THREADS"
