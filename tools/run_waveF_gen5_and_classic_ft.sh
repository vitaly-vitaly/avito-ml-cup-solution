#!/usr/bin/env bash
# Wave F Clean Gen-5 Expansion + Exact Classic v046c Val FT (n_extras=68 WITH gk26, pure hard labels, ZERO FT_B5 / ZERO pre2!):
#   F1. Exact Classic v046c FT on MT13_edge_g16_pfd_g5_s965 & MT14_poplight_tabm_pfd_g5_s966 (~8m each)
#   F2. Train MT15_edge_luo_d256_pfd_g5_s967 (full_luo + d=256 3L + edge_bias=1 + NorMuon + PLR + knots + pseudo + PFD God-Teacher) + Classic FT (~2.6h)
#   F3. Train MT16_poplight_edge_pfd_g5_s968 (lag-proof poplight + edge_bias=1 + st_drop=0.30 + NorMuon + PLR + knots + pseudo + PFD God-Teacher) + Classic FT (~2.0h)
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

# F1. Exact Classic v046c FT (WITH gk26, n_extras=68, pure hard labels!) on MT13 & MT14
for MDIR in MT13_edge_g16_pfd_g5_s965 MT14_poplight_tabm_pfd_g5_s966; do
  if [ -f "runs/v045/$MDIR/last.pt" ] && [ ! -f "runs/v045/FT_$MDIR/test_ft_scores.npy" ]; then
    run_step "F1: Classic v046c FT (WITH gk26) on $MDIR" \
      bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/$MDIR/last.pt --output runs/v045/FT_$MDIR > /workspace/avito/runs/v045/FT_$MDIR.log 2>&1"
  fi
done

# F2. MT15_edge_luo_d256_pfd_g5_s967 (full_luo + d=256 3L + edge_bias=1 + NorMuon + PLR + knots + pseudo + God-Teacher)
if [ ! -f "runs/v045/MT15_edge_luo_d256_pfd_g5_s967/test_scores.npy" ]; then
  run_step "F2a: Train MT15_edge_luo_d256_pfd_g5_s967" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT15_edge_luo_d256_pfd_g5_s967 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 1.8e-3 --wd 0.02 --eval-every 4000 --max-candidates 24576 --storage gpu --predict-test --view full_luo --d 256 --heads 4 --blocks 3 --use-knots 1 --use-plr 1 --edge-bias 1 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 967 > /workspace/avito/runs/v045/MT15_edge_luo_d256_pfd_g5_s967.log 2>&1"
fi
if [ -f "runs/v045/MT15_edge_luo_d256_pfd_g5_s967/last.pt" ] && [ ! -f "runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967/test_ft_scores.npy" ]; then
  run_step "F2b: Classic v046c FT (WITH gk26) on MT15_edge_luo_d256_pfd_g5_s967" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT15_edge_luo_d256_pfd_g5_s967/last.pt --output runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967 > /workspace/avito/runs/v045/FT_MT15_edge_luo_d256_pfd_g5_s967.log 2>&1"
fi

# F3. MT16_poplight_edge_pfd_g5_s968 (lag-proof poplight + edge_bias=1 + st_drop=0.30 + NorMuon + PLR + knots + pseudo + God-Teacher)
if [ ! -f "runs/v045/MT16_poplight_edge_pfd_g5_s968/test_scores.npy" ]; then
  run_step "F3a: Train MT16_poplight_edge_pfd_g5_s968" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT16_poplight_edge_pfd_g5_s968 --teacher-path $GOD_T --teacher-weight 0.65 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view poplight --d 192 --heads 4 --use-knots 1 --use-plr 1 --edge-bias 1 --st-drop 0.30 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.0 --seed 968 > /workspace/avito/runs/v045/MT16_poplight_edge_pfd_g5_s968.log 2>&1"
fi
if [ -f "runs/v045/MT16_poplight_edge_pfd_g5_s968/last.pt" ] && [ ! -f "runs/v045/FT_MT16_poplight_edge_pfd_g5_s968/test_ft_scores.npy" ]; then
  run_step "F3b: Classic v046c FT (WITH gk26) on MT16_poplight_edge_pfd_g5_s968" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT16_poplight_edge_pfd_g5_s968/last.pt --output runs/v045/FT_MT16_poplight_edge_pfd_g5_s968 > /workspace/avito/runs/v045/FT_MT16_edge_pfd_g5_s968.log 2>&1"
fi

echo "[$(date -u +%H:%M:%S)] === WAVE F COMPLETE! ==="
