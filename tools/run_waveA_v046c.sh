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

# A1. Score MT3..MT8 on all 3.15M train feeds & build Gen-3 Super-Teacher (~22m)
run_step "Gen-3 Super-Teacher (8x MuonTabR + Gen1)" \
  bash -c "python3 -u -m tools.score_gen2_teacher_3m \
    --gen1-weight 0.15 \
    --out /workspace/avito/hivaze_feats/train/super_teacher_gen3_fp16.npy \
    --ckpts \
      MT1=runs/v045/MT1_full_luo_s951/last.pt=0.10 \
      MT2=runs/v045/MT2_poplight_s952/last.pt=0.10 \
      MT3=runs/v045/MT3_full_luo_pseudo_g2_s953/last.pt=0.12 \
      MT4=runs/v045/MT4_full_luo_knots_g2_s954/last.pt=0.14 \
      MT5=runs/v045/MT5_full_g16_knots_g2_s955/last.pt=0.14 \
      MT6=runs/v045/MT6_poplight_g2_s956/last.pt=0.10 \
      MT7=runs/v045/MT7_full_luo_d256_3L_g2_s957/last.pt=0.07 \
      MT8=runs/v045/MT8_poplight_pseudo_g2_s958/last.pt=0.10 \
    > /workspace/avito/runs/v045/gen3_teacher.log 2>&1"

# A2. Build 8-model MuonTabR prior on 533k feeds + val + test (~15s)
run_step "Build prior_v9_8mt" \
  bash -c "python3 -u -m tools.build_prior_v9_8mt \
    --out runs/v045/prior_v9_8mt \
    --members \
      MT1=runs/v045/MT1_full_luo_s951=0.10 \
      MT2=runs/v045/MT2_poplight_s952=0.11 \
      MT3=runs/v045/MT3_full_luo_pseudo_g2_s953=0.13 \
      MT4=runs/v045/MT4_full_luo_knots_g2_s954=0.15 \
      MT5=runs/v045/MT5_full_g16_knots_g2_s955=0.16 \
      MT6=runs/v045/MT6_poplight_g2_s956=0.11 \
      MT7=runs/v045/MT7_full_luo_d256_3L_g2_s957=0.07 \
      MT8=runs/v045/MT8_poplight_pseudo_g2_s958=0.11 \
      MR2=runs/v044/MR2_MegaV2=0.06 \
    > /workspace/avito/runs/v045/prior_v9_8mt.log 2>&1"

# A3. Clean 42-col drift-free FT A/B test on MT4 & MT5 (~13m)
run_step "FT_clean42_MT4" \
  bash -c "python3 -u -m tools.finetune_muon_tabr --no-gk26 \
    --ckpt runs/v045/MT4_full_luo_knots_g2_s954/last.pt \
    --output runs/v045/FT_clean42_MT4 > /workspace/avito/runs/v045/FT_clean42_MT4.log 2>&1"
run_step "FT_clean42_MT5" \
  bash -c "python3 -u -m tools.finetune_muon_tabr --no-gk26 \
    --ckpt runs/v045/MT5_full_g16_knots_g2_s955/last.pt \
    --output runs/v045/FT_clean42_MT5 > /workspace/avito/runs/v045/FT_clean42_MT5.log 2>&1"

# A4. OOM-Proof Two-Phase Counter-Physics v9 + Zero-Overfit Pass-2 Belief Propagation (~25m)
rm -rf /tmp/cv9_muon_cache
run_step "Counter-Physics v9 Extract (533k 8-MT)" \
  bash -c "python3 -u -m tools.train_counter_v9_lowram_gpu --phase extract \
    --cache-dir /tmp/cv9_muon_cache \
    --prior-533k runs/v045/prior_v9_8mt/prior_533k.npy \
    --prior-val runs/v045/prior_v9_8mt/prior_val.npy \
    --prior-test runs/v045/prior_v9_8mt/prior_test.npy \
    --out runs/v045/counter_v9_muon --neg-keep 0.10 --threads 32 \
    > /workspace/avito/runs/v045/cv9_extract.log 2>&1"

run_step "Counter-Physics v9 Train + Pass-2 BP" \
  bash -c "python3 -u -m tools.train_counter_v9_lowram_gpu --phase train \
    --cache-dir /tmp/cv9_muon_cache \
    --prior-533k runs/v045/prior_v9_8mt/prior_533k.npy \
    --prior-val runs/v045/prior_v9_8mt/prior_val.npy \
    --prior-test runs/v045/prior_v9_8mt/prior_test.npy \
    --out runs/v045/counter_v9_muon --device cuda \
    > /workspace/avito/runs/v045/cv9_train.log 2>&1"

# A5. Listwise CatBoost QuerySoftMax Counter-Physics + Pass-2 BP (~7m)
run_step "Listwise QSM Counter-Physics v9 + BP" \
  bash -c "python3 -u -m tools.train_counter_qsm_listwise_gpu \
    --cache-dir /tmp/cv9_muon_cache \
    --prior-533k runs/v045/prior_v9_8mt/prior_533k.npy \
    --prior-val runs/v045/prior_v9_8mt/prior_val.npy \
    --prior-test runs/v045/prior_v9_8mt/prior_test.npy \
    --bp-val-delta runs/v045/counter_v9_muon/val_V9_MUON_ENS3.npy \
    --bp-test-delta runs/v045/counter_v9_muon/test_V9_MUON_ENS3.npy \
    --n-shards-qsm 2 --out runs/v045/counter_v9_muon --threads 32 --device cuda \
    > /workspace/avito/runs/v045/cv9_qsm.log 2>&1"

rm -rf /tmp/cv9_muon_cache

# A6. Belief-Propagated d=192 L=4 EMA F5Traj Transformer v10 (~15m)
run_step "F5Traj Transformer v10 BP (d=192 L=4 4-seed EMA)" \
  bash -c "python3 -u -m tools.train_f5_traj_v10_bp_gpu \
    --prior-533k runs/v045/prior_v9_8mt/prior_533k.npy \
    --prior-val runs/v045/prior_v9_8mt/prior_val.npy \
    --prior-test runs/v045/prior_v9_8mt/prior_test.npy \
    --bp-val-delta runs/v045/counter_v9_muon/val_V9_MUON_BP_ENS3.npy \
    --bp-test-delta runs/v045/counter_v9_muon/test_V9_MUON_BP_ENS3.npy \
    --out runs/v045/f5_traj_v10_bp --d 192 --layers 4 --n-seeds 4 --epochs 7 --threads 24 \
    > /workspace/avito/runs/v045/f5_traj_v10_bp.log 2>&1"

# A7. R292v4 MuonTabR-Meta GBDTs (XGB_d6 + XGB_lg63 + CB_QSM_d7, <18GB RAM, ~12m)
run_step "R292v4 MuonTabR-Meta GBDTs" \
  bash -c "python3 -u -m tools.train_r292_v4_muon_gbdt_gpu \
    --out runs/v045/r292_v4_muon --max-feeds 220000 --device cuda \
    --members \
      MT1=runs/v045/MT1_full_luo_s951=0.10 \
      MT2=runs/v045/MT2_poplight_s952=0.11 \
      MT3=runs/v045/MT3_full_luo_pseudo_g2_s953=0.13 \
      MT4=runs/v045/MT4_full_luo_knots_g2_s954=0.15 \
      MT5=runs/v045/MT5_full_g16_knots_g2_s955=0.16 \
      MT6=runs/v045/MT6_poplight_g2_s956=0.11 \
      MT7=runs/v045/MT7_full_luo_d256_3L_g2_s957=0.07 \
      MT8=runs/v045/MT8_poplight_pseudo_g2_s958=0.11 \
      MR2=runs/v044/MR2_MegaV2=0.06 \
    > /workspace/avito/runs/v045/r292_v4_muon.log 2>&1"

echo "[$(date -u +%H:%M:%S)] === WAVE A COMPLETE! READY FOR v046c AUDIT & WAVE B OVERNIGHT! ==="
