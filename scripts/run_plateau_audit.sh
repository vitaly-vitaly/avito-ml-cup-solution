#!/usr/bin/env bash
# Reproduce the plateau audit (2026-11-28). Step 1 needs read access to /data/avito_v04*; the rest reads only
# runs/plateau_audit/cache. Total ~15 min on 32 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-16} POLARS_MAX_THREADS=${POLARS_MAX_THREADS:-8}
PY=.venv/bin/python
$PY -u -m tools.plateau_cache            # cache components + exact v049 reproduction check
$PY -u -m tools.plateau_ladder           # simple baseline -> v049 ladder, segments, failure analysis
$PY -u -m tools.plateau_noise            # public/private board click-noise SE for every submitted pair
$PY -u -m tools.plateau_nested           # H1: selection optimism of v052a knobs
$PY -u -m tools.plateau_private          # H2: day-22 (public-like) vs day-24 (private-like) gains
$PY -u -m tools.plateau_stage2_horizon   # H2 follow-up: horizon-aware Stage-2
$PY -u -m tools.plateau_scaling          # H3: MuonTabR pool saturation
