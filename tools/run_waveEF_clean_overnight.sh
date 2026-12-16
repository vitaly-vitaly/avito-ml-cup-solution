#!/usr/bin/env bash
# Clean, 100% OOM-Proof Overnight Gen-5 Master Queue (PFD-Avito God-Teacher + Exact Classic v046c FT WITH gk26, ZERO pre2, ZERO FT_B5!):
#   1. MT13_edge_g16_pfd_g5_s965      (full_g16 + 8-ch edge-bias + NorMuon + PLR + knots + GOD_T, rdrop=0.0 for 100% VRAM safety!) + Classic FT
#   2. MT14_poplight_tabm_pfd_g5_s966 (lag-proof poplight + TabM k=8 + st_drop=0.35 + pseudo + NorMuon + PLR + knots + GOD_T + rdrop=0.5) + Classic FT
#   3. MT15_edge_luo_d256_pfd_g5_s967 (full_luo + d=256 3L + 8-ch edge-bias + pseudo + NorMuon + PLR + knots + GOD_T + rdrop=0.5) + Classic FT
#   4. MT16_poplight_edge_pfd_g5_s968 (lag-proof poplight + 8-ch edge-bias + st_drop=0.30 + pseudo + NorMuon + PLR + knots + GOD_T + rdrop=0.5) + Classic FT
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

GOD_T=/workspace/avito/hivaze_feats/train/god_teacher_pfd_fp16.npy
if [ ! -f "$GOD_T" ]; then
  echo "FATAL: $GOD_T missing!"
  exit 1
fi

# 1. MT13_edge_g16_pfd_g5_s965 (rdrop=0.0 so full_g16 + edge_bias=1 NEVER OOMs at cooldown step 79,872!)
if [ ! -f "runs/v045/MT13_edge_g16_pfd_g5_s965/test_scores.npy" ]; then
  run_step "1a: Train MT13_edge_g16_pfd_g5_s965 (full_g16 + edge_bias=1 + NorMuon + PLR + GOD_T)" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT13_edge_g16_pfd_g5_s965 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --max-candidates 24576 --storage gpu --predict-test --view full_g16 --d 192 --heads 4 --use-knots 1 --use-plr 1 --edge-bias 1 --normuon 1 --rdrop-w 0.0 --pos-weight-end 0.1 --swa-frac 0.0 --seed 965 > /workspace/avito/runs/v045/MT13_edge_g16_pfd_g5_s965.log 2>&1"
fi
if [ -f "runs/v045/MT13_edge_g16_pfd_g5_s965/last.pt" ] && [ ! -f "runs/v045/FT_MT13_edge_g16_pfd_g5_s965/test_ft_scores.npy" ]; then
  run_step "1b: Classic v046c FT (n_extras=68 WITH gk26) on MT13_edge_g16_pfd_g5_s965" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT13_edge_g16_pfd_g5_s965/last.pt --output runs/v045/FT_MT13_edge_g16_pfd_g5_s965 > /workspace/avito/runs/v045/FT_MT13_edge_g16_pfd_g5_s965.log 2>&1"
fi

# 2. MT14_poplight_tabm_pfd_g5_s966 (100% lag-proof poplight + TabM_mini k=8 + st_drop=0.35 + pseudo + GOD_T)
if [ ! -f "runs/v045/MT14_poplight_tabm_pfd_g5_s966/test_scores.npy" ]; then
  run_step "2a: Train MT14_poplight_tabm_pfd_g5_s966 (poplight + TabM k=8 + st_drop=0.35 + GOD_T)" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT14_poplight_tabm_pfd_g5_s966 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view poplight --d 192 --heads 4 --use-knots 1 --use-plr 1 --tabm-k 8 --st-drop 0.35 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 966 > /workspace/avito/runs/v045/MT14_poplight_tabm_pfd_g5_s966.log 2>&1"
fi
if [ -f "runs/v045/MT14_poplight_tabm_pfd_g5_s966/last.pt" ] && [ ! -f "runs/v045/FT_MT14_poplight_tabm_pfd_g5_s966/test_ft_scores.npy" ]; then
  run_step "2b: Classic v046c FT (n_extras=68 WITH gk26) on MT14_poplight_tabm_pfd_g5_s966" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT14_poplight_tabm_pfd_g5_s966/last.pt --output runs/v045/FT_MT14_poplight_tabm_pfd_g5_s966 > /workspace/avito/runs/v045/FT_MT14_poplight_tabm_pfd_g5_s966.log 2>&1"
fi

# 3. MT15_edge_luo_d256_pfd_g5_s967 (full_luo + d=256 3L + edge_bias=1 + pseudo + NorMuon + PLR + GOD_T)
if [ ! -f "runs/v045/MT15_edge_luo_d256_pfd_g5_s967/test_scores.npy" ]; then
  run_step "3a: Train MT15_edge_luo_d256_pfd_g5_s967 (full_luo + d=256 3L + edge_bias=1 + GOD_T)" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT15_edge_luo_d256_pfd_g5_s967 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 1.8e-3 --wd 0.02 --eval-every 4000 --max-candidates 24576 --storage gpu --predict-test --view full_luo --d 256 --heads 4 --blocks 3 --use-knots 1 --use-plr 1 --edge-bias 1 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 967 > /workspace/avito/runs/v045/MT15_edge_luo_d256_pfd_g5_s967.log 2>&1"
fi
if [ -f "runs/v045/MT15_edge_luo_d256_pfd_g5_s967/last.pt" ] && [ ! -f "runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967/test_ft_scores.npy" ]; then
  run_step "3b: Classic v046c FT (n_extras=68 WITH gk26) on MT15_edge_luo_d256_pfd_g5_s967" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT15_edge_luo_d256_pfd_g5_s967/last.pt --output runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967 > /workspace/avito/runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967.log 2>&1"
fi

# 4. MT16_poplight_edge_pfd_g5_s968 (100% lag-proof poplight + edge_bias=1 + st_drop=0.30 + pseudo + GOD_T)
if [ ! -f "runs/v045/MT16_poplight_edge_pfd_g5_s968/test_scores.npy" ]; then
  run_step "4a: Train MT16_poplight_edge_pfd_g5_s968 (poplight + edge_bias=1 + st_drop=0.30 + GOD_T)" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT16_poplight_edge_pfd_g5_s968 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view poplight --d 192 --heads 4 --use-knots 1 --use-plr 1 --edge-bias 1 --st-drop 0.30 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 968 > /workspace/avito/runs/v045/MT16_poplight_edge_pfd_g5_s968.log 2>&1"
fi
if [ -f "runs/v045/MT16_poplight_edge_pfd_g5_s968/last.pt" ] && [ ! -f "runs/v045/FT_MT16_poplight_edge_pfd_g5_s968/test_ft_scores.npy" ]; then
  run_step "4b: Classic v046c FT (n_extras=68 WITH gk26) on MT16_poplight_edge_pfd_g5_s968" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT16_poplight_edge_pfd_g5_s968/last.pt --output runs/v045/FT_MT16_poplight_edge_pfd_g5_s968 > /workspace/avito/runs/v045/FT_MT16_poplight_edge_pfd_g5_s968.log 2>&1"
fi

echo "[$(date -u +%H:%M:%S)] === WAVE E+F CLEAN GEN-5 MASTER QUEUE COMPLETE! ==="
