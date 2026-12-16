#!/usr/bin/env bash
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

# B1. Build strictly-causal rolling Moscow-day train_pre2_6.npy + val/test_pre2_6.npy (~75m)
run_step "Build rolling causal train_pre2_6 + val/test_pre2_6" \
  bash -c "python3 -u -m tools.build_train_pre2_gpu --epochs 2.0 --d-id 64 --threads 32 > /workspace/avito/runs/v045/build_train_pre2.log 2>&1"

G3T=/workspace/avito/hivaze_feats/train/super_teacher_gen3_fp16.npy
FT_FLAGS="${FT_FLAGS:-}"

run_g3() {
  local NAME=$1; shift
  run_step "Train $NAME" \
    bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/$NAME --teacher-path $G3T --teacher-weight 0.5 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test $* > /workspace/avito/runs/v045/${NAME}.log 2>&1"
  if [ -f "runs/v045/$NAME/last.pt" ]; then
    run_step "FT $NAME" \
      bash -c "python3 -u -m tools.finetune_muon_tabr $FT_FLAGS --ckpt runs/v045/$NAME/last.pt --output runs/v045/FT_${NAME} > /workspace/avito/runs/v045/FT_${NAME}.log 2>&1"
  fi
}

# B2. 4 Gen-3 pre2-Native Flagships (all proven d=192 2L, distilled from 8-MT Gen-3 Super-Teacher!)
# MT9: Flagship full_luo_pre2 + knots + R-Drop cooldown + stronger prod-order aux!
run_g3 MT9_full_luo_pre2_knots_rdrop_g3_s959 \
  --view full_luo_pre2 --d 192 --heads 4 --use-knots 1 --rdrop-w 0.5 --pos-weight-end 0.5 --seed 959

# MT10: Lag-proof poplight_pre2 + pseudo-feeds (after MT8's massive +0.0016 pseudo win!) + knots + R-Drop!
run_g3 MT10_poplight_pre2_pseudo_rdrop_g3_s960 \
  --view poplight_pre2 --d 192 --heads 4 --use-knots 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.5 --seed 960

# MT11: full_luo_pre2 + Masked-History InfoNCE (463.6M events!) + pseudo-feeds + knots + R-Drop!
run_g3 MT11_full_luo_pre2_histaux_pseudo_g3_s961 \
  --view full_luo_pre2 --d 192 --heads 4 --use-knots 1 --hist-aux-w 0.15 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --seed 961

# MT12: full_luo_g16_pre2 (KEEPS luo5 + adds pre2_6 + adds g16 w/ st_drop=0.25!) + knots + R-Drop!
run_g3 MT12_full_luo_g16_pre2_knots_g3_s962 \
  --view full_luo_g16_pre2 --d 192 --heads 4 --use-knots 1 --st-drop 0.25 --rdrop-w 0.5 --seed 962

echo "[$(date -u +%H:%M:%S)] === WAVE B OVERNIGHT GEN-3 FLAGSHIPS COMPLETE! ==="
