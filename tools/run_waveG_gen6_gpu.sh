#!/usr/bin/env bash
# Gen-6 Multi-Family Breakthrough GPU Master Queue (RTX 6000 Ada 48GB, budget-optimized ~14.1h):
#   0a. [CACHED] Clean P0.8-fixed v049 10-MT + Gen-1 Super-Teacher (val=0.40312, late=0.40445, QSM=3.69684)
#   0b. [CACHED] Unconfounded Freeze-Anchored Random-Feed PFD-v2 Teacher (alpha=0.50, corr(f5)=+0.03)
#   1.  MT19_poplight_v2_d256_3L_g6_s981      (7.5ep, pseudo=0.5, poplight, MuonTabR-v2 d=256 3L 2H, PFD-v2) + Classic FT
#   2.  MT20_full_g16_v2_d256_3L_g6_s982      (8.0ep, full_g16, MuonTabR-v2 d=256 3L 2H, PFD-v2) + Classic FT
#   3.  DCN1_full_g16_d256_tabm16_g6_s991     (8.0ep, full_g16, NON-TRANSFORMER DCN-v2+DeepSet/CatPool+ConvHist+TabM-K16, PFD-v2) + Classic FT
#   4.  DCN2_poplight_d256_tabm16_g6_s992     (8.0ep, pseudo=0.5, poplight, NON-TRANSFORMER DCNTabM-K16, Clean-T) + Classic FT
#   5.  MT21_full_luo_g16_v2_tabm8_d256_g6_s983 (7.5ep, full_luo_g16, MuonTabR-v2 TabM-K8 d=256 3L 2H, Clean-T) + Classic FT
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

CLEAN_T=/workspace/avito/hivaze_feats/train/clean_v049_gen6_teacher_fp16.npy
PFD_T=/workspace/avito/hivaze_feats/train/clean_v049_pfd_gen6_teacher_fp16.npy

# 0a. Build Clean P0.8-fixed v049 10-MT + Gen-1 Super-Teacher (skipped if cached)
if [ ! -f "$CLEAN_T" ]; then
  run_step "0a: Score Clean P0.8-fixed v049 10-MT + Gen-1 Super-Teacher" \
    bash -c "python3 -u -m tools.score_clean_gen3_teacher_3m \
      --ckpts \
        MT2=runs/v045/MT2_poplight_s952/last.pt=0.05 \
        MT3=runs/v045/MT3_full_luo_pseudo_g2_s953/last.pt=0.0985 \
        MT4=runs/v045/MT4_full_luo_knots_g2_s954/last.pt=0.1285 \
        MT5=runs/v045/MT5_full_g16_knots_g2_s955/last.pt=0.28 \
        MT6=runs/v045/MT6_poplight_g2_s956/last.pt=0.08 \
        MT7=runs/v045/MT7_full_luo_d256_3L_g2_s957/last.pt=0.013 \
        MT8=runs/v045/MT8_poplight_pseudo_g2_s958/last.pt=0.17 \
        MT17=runs/v045/MT17_edge_luo_g16_clean_s971/last.pt=0.09 \
        MT18=runs/v045/MT18_edge_g16_pfdclean_s972/last.pt=0.09 \
      --gen1-weight 0.15 \
      --out $CLEAN_T > /workspace/avito/runs/v045/clean_v049_gen6_teacher.log 2>&1"
fi

# 0b. Build Freeze-Anchored Random-Feed Unconfounded PFD-v2 Teacher (skipped if cached)
if [ -f "$CLEAN_T" ] && [ ! -f "$PFD_T" ]; then
  run_step "0b: Train Unconfounded Freeze-Anchored PFD-v2 Teacher on v049 base" \
    bash -c "python3 -u -m tools.train_unconfounded_pfd_head_gpu \
      --base-teacher $CLEAN_T --alpha 0.50 --epochs 4 --out $PFD_T \
      > /workspace/avito/runs/v045/clean_v049_pfd_gen6_teacher.log 2>&1"
fi

if [ ! -f "$CLEAN_T" ] || [ ! -f "$PFD_T" ]; then
  echo "FATAL: Gen-6 teachers failed to build!"
  exit 1
fi

# 1. MT19: Flagship Gen-6 Poplight MuonTabR-v2 d=256 3L 2H + rich_feats + cross_edge + edge_bias + swiglu + knots + PLR + pseudo(0.5)
if [ ! -f "runs/v045/MT19_poplight_v2_d256_3L_g6_s981/test_scores.npy" ]; then
  run_step "1a: Train MT19_poplight_v2_d256_3L_g6_s981" \
    bash -c "python3 -u -m avito.muon_tabr_ranker \
      --output runs/v045/MT19_poplight_v2_d256_3L_g6_s981 \
      --teacher-path $PFD_T --teacher-weight 0.65 --explore-prob 0.02 \
      --epochs 7.5 --lr 1.8e-3 --wd 0.02 --eval-every 6000 --max-candidates 24576 \
      --storage gpu --predict-test --view poplight \
      --d 256 --heads 4 --blocks 3 --hist-layers 2 \
      --rich-feats 1 --cross-edge 1 --edge-bias 1 --swiglu 1 --use-knots 1 --use-plr 1 \
      --st-drop 0.35 --normuon 1 --pseudo-ratio 0.5 --pseudo-w 0.3 \
      --rdrop-w 0.0 --pos-weight-end 0.1 --swa-frac 0.0 --seed 981 \
      > /workspace/avito/runs/v045/MT19_poplight_v2_d256_3L_g6_s981.log 2>&1"
fi
if [ -f "runs/v045/MT19_poplight_v2_d256_3L_g6_s981/last.pt" ] && [ ! -f "runs/v045/FT_MT19_poplight_v2_d256_3L_g6_s981/test_ft_scores.npy" ]; then
  run_step "1b: Classic v046c FT (n_extras=68 WITH gk26) on MT19" \
    bash -c "python3 -u -m tools.finetune_muon_tabr \
      --ckpt runs/v045/MT19_poplight_v2_d256_3L_g6_s981/last.pt \
      --output runs/v045/FT_MT19_poplight_v2_d256_3L_g6_s981 \
      > /workspace/avito/runs/v045/FT_MT19_poplight_v2_d256_3L_g6_s981.log 2>&1"
fi

# 2. MT20: Flagship Gen-6 Leak-Free full_g16 MuonTabR-v2 d=256 3L 2H + rich_feats + cross_edge + edge_bias + swiglu + knots + PLR
if [ ! -f "runs/v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy" ]; then
  run_step "2a: Train MT20_full_g16_v2_d256_3L_g6_s982" \
    bash -c "python3 -u -m avito.muon_tabr_ranker \
      --output runs/v045/MT20_full_g16_v2_d256_3L_g6_s982 \
      --teacher-path $PFD_T --teacher-weight 0.65 --explore-prob 0.02 \
      --epochs 7.5 --lr 1.8e-3 --wd 0.02 --eval-every 6000 --max-candidates 24576 \
      --storage gpu --predict-test --view full_g16 \
      --d 256 --heads 4 --blocks 3 --hist-layers 2 \
      --rich-feats 1 --cross-edge 1 --edge-bias 1 --swiglu 1 --use-knots 1 --use-plr 1 \
      --st-drop 0.25 --normuon 1 --rdrop-w 0.0 --pos-weight-end 0.1 --swa-frac 0.0 --seed 982 \
      > /workspace/avito/runs/v045/MT20_full_g16_v2_d256_3L_g6_s982.log 2>&1"
fi
if [ -f "runs/v045/MT20_full_g16_v2_d256_3L_g6_s982/last.pt" ] && [ ! -f "runs/v045/FT_MT20_full_g16_v2_d256_3L_g6_s982/test_ft_scores.npy" ]; then
  run_step "2b: Classic v046c FT (n_extras=68 WITH gk26) on MT20" \
    bash -c "python3 -u -m tools.finetune_muon_tabr \
      --ckpt runs/v045/MT20_full_g16_v2_d256_3L_g6_s982/last.pt \
      --output runs/v045/FT_MT20_full_g16_v2_d256_3L_g6_s982 \
      > /workspace/avito/runs/v045/FT_MT20_full_g16_v2_d256_3L_g6_s982.log 2>&1"
fi

# 3. DCN1: BRAND-NEW NON-TRANSFORMER 3.15M-Feed Family (full_g16 DCN-v2 + ConvHist + DeepSet/CatPool + TabM-K16 + PFD-v2!)
if [ ! -f "runs/v045/DCN1_full_g16_d256_tabm16_g6_s991/test_scores.npy" ]; then
  run_step "3a: Train DCN1_full_g16_d256_tabm16_g6_s991 (Non-Transformer Family!)" \
    bash -c "python3 -u -m avito.dcn_tabm_ranker \
      --output runs/v045/DCN1_full_g16_d256_tabm16_g6_s991 \
      --teacher-path $PFD_T --teacher-weight 0.65 --explore-prob 0.02 \
      --epochs 8.0 --lr 2.0e-3 --wd 0.02 --eval-every 6000 --max-candidates 24576 \
      --storage gpu --predict-test --view full_g16 \
      --d 256 --n-cross 4 --blocks 3 --hist-conv 2 --tabm-k 16 \
      --st-drop 0.25 --normuon 1 --pos-weight-end 0.1 --seed 991 \
      > /workspace/avito/runs/v045/DCN1_full_g16_d256_tabm16_g6_s991.log 2>&1"
fi
if [ -f "runs/v045/DCN1_full_g16_d256_tabm16_g6_s991/last.pt" ] && [ ! -f "runs/v045/FT_DCN1_full_g16_d256_tabm16_g6_s991/test_ft_scores.npy" ]; then
  run_step "3b: Classic v046c FT (n_extras=68 WITH gk26) on DCN1" \
    bash -c "python3 -u -m tools.finetune_muon_tabr \
      --ckpt runs/v045/DCN1_full_g16_d256_tabm16_g6_s991/last.pt \
      --output runs/v045/FT_DCN1_full_g16_d256_tabm16_g6_s991 \
      > /workspace/avito/runs/v045/FT_DCN1_full_g16_d256_tabm16_g6_s991.log 2>&1"
fi

# 4. DCN2: NON-TRANSFORMER Lag-Proof Poplight DCNTabM-K16 + pseudo(0.5) + Clean-T!
if [ ! -f "runs/v045/DCN2_poplight_d256_tabm16_g6_s992/test_scores.npy" ]; then
  run_step "4a: Train DCN2_poplight_d256_tabm16_g6_s992 (Non-Transformer Poplight!)" \
    bash -c "python3 -u -m avito.dcn_tabm_ranker \
      --output runs/v045/DCN2_poplight_d256_tabm16_g6_s992 \
      --teacher-path $CLEAN_T --teacher-weight 0.65 --explore-prob 0.02 \
      --epochs 8.0 --lr 2.0e-3 --wd 0.02 --eval-every 6000 --max-candidates 24576 \
      --storage gpu --predict-test --view poplight \
      --d 256 --n-cross 4 --blocks 3 --hist-conv 2 --tabm-k 16 \
      --st-drop 0.35 --normuon 1 --pseudo-ratio 0.5 --pseudo-w 0.3 --pos-weight-end 0.1 --seed 992 \
      > /workspace/avito/runs/v045/DCN2_poplight_d256_tabm16_g6_s992.log 2>&1"
fi
if [ -f "runs/v045/DCN2_poplight_d256_tabm16_g6_s992/last.pt" ] && [ ! -f "runs/v045/FT_DCN2_poplight_d256_tabm16_g6_s992/test_ft_scores.npy" ]; then
  run_step "4b: Classic v046c FT (n_extras=68 WITH gk26) on DCN2" \
    bash -c "python3 -u -m tools.finetune_muon_tabr \
      --ckpt runs/v045/DCN2_poplight_d256_tabm16_g6_s992/last.pt \
      --output runs/v045/FT_DCN2_poplight_d256_tabm16_g6_s992 \
      > /workspace/avito/runs/v045/FT_DCN2_poplight_d256_tabm16_g6_s992.log 2>&1"
fi

# 5. MT21: Flagship Gen-6 full_luo_g16 MuonTabR-v2 TabM-K8 d=256 3L 2H + Clean-T
if [ ! -f "runs/v045/MT21_full_luo_g16_v2_tabm8_d256_g6_s983/test_scores.npy" ]; then
  run_step "5a: Train MT21_full_luo_g16_v2_tabm8_d256_g6_s983" \
    bash -c "python3 -u -m avito.muon_tabr_ranker \
      --output runs/v045/MT21_full_luo_g16_v2_tabm8_d256_g6_s983 \
      --teacher-path $CLEAN_T --teacher-weight 0.65 --explore-prob 0.02 \
      --epochs 7.5 --lr 1.8e-3 --wd 0.02 --eval-every 6000 --max-candidates 24576 \
      --storage gpu --predict-test --view full_luo_g16 \
      --d 256 --heads 4 --blocks 3 --hist-layers 2 --tabm-k 8 \
      --rich-feats 1 --cross-edge 1 --edge-bias 1 --swiglu 1 --use-knots 1 --use-plr 1 \
      --st-drop 0.25 --normuon 1 --rdrop-w 0.0 --pos-weight-end 0.1 --swa-frac 0.0 --seed 983 \
      > /workspace/avito/runs/v045/MT21_full_luo_g16_v2_tabm8_d256_g6_s983.log 2>&1"
fi
if [ -f "runs/v045/MT21_full_luo_g16_v2_tabm8_d256_g6_s983/last.pt" ] && [ ! -f "runs/v045/FT_MT21_full_luo_g16_v2_tabm8_d256_g6_s983/test_ft_scores.npy" ]; then
  run_step "5b: Classic v046c FT (n_extras=68 WITH gk26) on MT21" \
    bash -c "python3 -u -m tools.finetune_muon_tabr \
      --ckpt runs/v045/MT21_full_luo_g16_v2_tabm8_d256_g6_s983/last.pt \
      --output runs/v045/FT_MT21_full_luo_g16_v2_tabm8_d256_g6_s983 \
      > /workspace/avito/runs/v045/FT_MT21_full_luo_g16_v2_tabm8_d256_g6_s983.log 2>&1"
fi

echo "[$(date -u +%H:%M:%S)] === WAVE G MULTI-FAMILY GEN-6 MASTER QUEUE COMPLETE! ==="
