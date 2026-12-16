#!/usr/bin/env bash
# Wave E Phase-3 Grand Ceiling Breaker (100% CLEAN — ZERO raw pre2 P0.3 contamination!):
#   E1. Build 12-col Train-Side Privileged Features (14d LOO-COEC + 31x dense train future f5 w/ 16m floor) (~90s)
#   E2. Train & Score Position-Debiased Privileged "God-Teacher" warm-started from CLEAN MT5_full_g16 (g_bias=0 & RAND_DOM!) (~45m)
#   E3. Distill MT13_edge_g16_pfd_g5_s965: MuonTabR-Edge (8-ch pairwise set-attention!) + CLEAN full_g16 + NorMuon + PLR + God-Teacher (~2.2h)
#       + B5 Soft-Target Val FT (seed=42, --no-gk26, /max_feeds)
#   E4. Distill MT14_poplight_tabm_pfd_g5_s966: 100% Lag-Proof poplight + TabM_mini k=8 + st_drop=0.35 + NorMuon + PLR + God-Teacher (~2.2h)
#       + B5 Soft-Target Val FT (seed=42, --no-gk26, /max_feeds)
set -u
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/avito

run_step() {
  local LABEL=$1; shift
  echo "[$(date -u +%H:%M:%S)] === START: $LABEL ==="
  if "$@"; then
    echo "[$(date -u +%H:%M:%S)] === OK: $LABEL ==="
  else
    echo "[$(date -u +%H:%M:%S)] === WARN FAILED ($?): $LABEL (continuing!) ==="
  fi
}

# E1. Build 12-col Train-Side Privileged Features on ALL 246.7M train rows (~90s)
if [ ! -f "/workspace/avito/hivaze_feats/train/pfd_priv12_fp16.npy" ]; then
  run_step "E1: Build PFD-Avito 12-col Train Privileged Features (LOO-COEC + 31x dense f5)" \
    bash -c "python3 -u -m tools.build_pfd_priv_feats --threads 32 > /workspace/avito/runs/v045/pfd_priv12.log 2>&1"
fi

# E2. Train & Score Position-Debiased Privileged "God-Teacher" from CLEAN MT5_full_g16 (ZERO pre2 leak!) (~45m)
GOD_T=/workspace/avito/hivaze_feats/train/god_teacher_pfd_fp16.npy
if [ ! -f "$GOD_T" ]; then
  run_step "E2: Train & Score PFD-Avito God-Teacher from CLEAN MT5 (g_bias=0, RAND_DOM, z_priv ACTIVE)" \
    bash -c "python3 -u -m tools.train_pfd_god_teacher_gpu --ckpt runs/v045/MT5_full_g16_knots_g2_s955/last.pt --priv-path /workspace/avito/hivaze_feats/train/pfd_priv12_fp16.npy --out-teacher $GOD_T --epochs 2.5 --lr 1.5e-4 --storage cpu --device cuda > /workspace/avito/runs/v045/pfd_god_teacher.log 2>&1"
fi

B5_T=runs/v045/prior_v11_clean8mt/b5_soft_teacher_val.npy

# E3. Distill MT13_edge_g16_pfd_g5_s965 (MuonTabR-Edge 8-ch pairwise set-attention + CLEAN full_g16 + NorMuon + PLR + God-Teacher!)
run_step "E3a: Train MT13_edge_g16_pfd_g5_s965" \
  bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT13_edge_g16_pfd_g5_s965 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view full_g16 --d 192 --heads 4 --use-knots 1 --use-plr 1 --edge-bias 1 --normuon 1 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 965 > /workspace/avito/runs/v045/MT13_edge_g16_pfd_g5_s965.log 2>&1"

if [ -f "runs/v045/MT13_edge_g16_pfd_g5_s965/last.pt" ]; then
  run_step "E3b: B5 Soft-Target Val FT on MT13_edge_g16_pfd_g5_s965" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT13_edge_g16_pfd_g5_s965/last.pt --no-gk26 --seed42-folds --soft-teacher-val $B5_T --soft-alpha 0.35 --soft-temp 1.0 --output runs/v045/FT_B5_MT13_edge_g16_pfd_g5_s965 > /workspace/avito/runs/v045/FT_B5_MT13_edge_g16_pfd_g5_s965.log 2>&1"
fi

# E4. Distill MT14_poplight_tabm_pfd_g5_s966 (100% Lag-Proof poplight + TabM_mini k=8 + st_drop=0.35 + NorMuon + PLR + God-Teacher!)
run_step "E4a: Train MT14_poplight_tabm_pfd_g5_s966" \
  bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT14_poplight_tabm_pfd_g5_s966 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view poplight --d 192 --heads 4 --use-knots 1 --use-plr 1 --tabm-k 8 --st-drop 0.35 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 966 > /workspace/avito/runs/v045/MT14_poplight_tabm_pfd_g5_s966.log 2>&1"

if [ -f "runs/v045/MT14_poplight_tabm_pfd_g5_s966/last.pt" ]; then
  run_step "E4b: B5 Soft-Target Val FT on MT14_poplight_tabm_pfd_g5_s966" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT14_poplight_tabm_pfd_g5_s966/last.pt --no-gk26 --seed42-folds --soft-teacher-val $B5_T --soft-alpha 0.35 --soft-temp 1.0 --output runs/v045/FT_B5_MT14_poplight_tabm_pfd_g5_s966 > /workspace/avito/runs/v045/FT_B5_MT14_poplight_tabm_pfd_g5_s966.log 2>&1"
fi

echo "[$(date -u +%H:%M:%S)] === WAVE E PFD-AVITO GOD-TEACHER & GEN-5 COMPLETE! ==="
