#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_post_suite() {
  local NAME="$1"
  local DIR="$2"
  local SEED="$3"
  local CKPT="$DIR/best_qsm.pt"
  [ -f "$CKPT" ] || CKPT="$DIR/best.pt"
  [ -f "$CKPT" ] || CKPT="$DIR/last.pt"
  echo "[G4-GEN10] --- Post-Suite [$NAME]: ZERO-luo11 FT_reg_BASE + FT_reg_LIVE + LUPI v3 on $CKPT ---"

  python3 -u gpu_v060/train_ft_reg_live_gpu.py \
    --ckpt "$CKPT" \
    --gsvd-dir /content/avito/runs/v042/graph_svd64 \
    --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
    --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
    --no-luo11 1 --include-live 0 --epochs 3 --n-seeds 3 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
    --max-cand 24576 --max-feeds 256 \
    --output "runs/v060/ftreg_base_${NAME}"

  python3 -u gpu_v060/train_ft_reg_live_gpu.py \
    --ckpt "$CKPT" \
    --gsvd-dir /content/avito/runs/v042/graph_svd64 \
    --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
    --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
    --live-dir /content/avito/live_feats \
    --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 3 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
    --max-cand 24576 --max-feeds 256 \
    --output "runs/v060/ftreg_live_${NAME}"

  python3 -u gpu_v060/train_lupi_v2_gpu.py \
    --ckpt "$CKPT" \
    --teacher-test gpu_v060/priv_teacher_test_v060m1.npy \
    --test-epochs 1.5 --lr 1.2e-5 --l2sp-wd 2.5 --pseudo-w 1.5 --priv-boost 2.5 \
    --max-cand 24576 --max-feeds 256 --seed "$SEED" \
    --output "runs/v060/lupi3_${NAME}"
}

if [ ! -f /content/avito/hivaze_feats/train/gen9_super3_teacher_fp16.npy ]; then
  echo "[G4-GEN10] === STEP 1: Score 3-Arch ZERO-VAL GEN-9 Super-Teacher (MT18 + NI2_w1 + DCN_w1, Q=3.7009!) ==="
  python3 -u gpu_v060/score_teacher_l4.py \
    --ckpts \
      MT18=/content/avito/ckpts/MT18_last.pt=0.42 \
      NI2w1=/content/avito/ckpts/gen9_ni2_w1_best_qsm.pt=0.28 \
      DCNw1=/content/avito/ckpts/gen9_dcn_w1_best_qsm.pt=0.30 \
    --out /content/avito/hivaze_feats/train/gen9_super3_teacher_fp16.npy
else
  echo "[G4-GEN10] === STEP 1: Using cached clean gen9_super3_teacher_fp16.npy (0m!) ==="
fi

echo "[G4-GEN10] === STEP 2: Gen-10 SlatePair-v2 full_g16 (5.20 ep WSD + Pure QSM + 3-Arch Super-Teacher tw=0.58) ==="
python3 -u gpu_v060/train_slatepair_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod \
  --teacher hivaze_feats/train/gen9_super3_teacher_fp16.npy --teacher-weight 0.58 \
  --ndcg-w 0.0 --d-model 256 --n-slate-layers 2 --n-heads 8 --tabm-k 8 --epochs 5.20 \
  --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2301 \
  --output runs/v060/slatepair_v2_g4_e52
run_post_suite "slatepair_v2_g4_e52" "runs/v060/slatepair_v2_g4_e52" 931
echo "[G4-GEN10] === STEP 2 (SlatePair-v2 5.2ep) DONE ==="

SLATE_CKPT="runs/v060/slatepair_v2_g4_e52/best_qsm.pt"
[ -f "$SLATE_CKPT" ] || SLATE_CKPT="runs/v060/slatepair_v2_g4_e52/best.pt"

echo "[G4-GEN10] === STEP 3: Upgrade to 4-Arch GEN-10 Super-Teacher (+SlatePair-v2, reuses 3 cached members!) ==="
python3 -u gpu_v060/score_teacher_l4.py \
  --ckpts \
    MT18=/content/avito/ckpts/MT18_last.pt=0.30 \
    NI2w1=/content/avito/ckpts/gen9_ni2_w1_best_qsm.pt=0.18 \
    DCNw1=/content/avito/ckpts/gen9_dcn_w1_best_qsm.pt=0.22 \
    SLATE52="/content/avito/${SLATE_CKPT}=0.30" \
  --out /content/avito/hivaze_feats/train/gen10_super4_teacher_fp16.npy

echo "[G4-GEN10] === STEP 4: Gen-10 NextItem-v2 full_g16 (6.00 FULL ep WSD + 4-Arch Super-Teacher tw=0.60!) ==="
python3 -u gpu_v060/nextitem_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod_only \
  --teacher hivaze_feats/train/gen10_super4_teacher_fp16.npy --teacher-weight 0.60 \
  --d-model 320 --n-cross 3 --n-blocks 3 --tabm-k 12 --epochs 6.00 \
  --warmup-steps 500 --max-cand 32768 --max-feeds 512 --eval-every 4000 --seed 2109 \
  --output runs/v060/ni2_full_g4_e60
run_post_suite "ni2_full_g4_e60" "runs/v060/ni2_full_g4_e60" 941
echo "[G4-GEN10] === STEP 4 (NextItem-v2 6.0ep) DONE ==="

echo "[G4-GEN10] === STEP 5: Gen-10 DCNTabM-v2 full_g16 (6.00 FULL ep WSD + 4-Arch Super-Teacher tw=0.60!) ==="
python3 -u gpu_v060/train_dcn_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod \
  --teacher hivaze_feats/train/gen10_super4_teacher_fp16.npy --teacher-weight 0.60 \
  --d-model 320 --n-dcn-layers 6 --tabm-k 12 --epochs 6.00 \
  --max-cand 32768 --max-feeds 512 --eval-every 4000 --seed 2119 \
  --output runs/v060/dcn_v2_g4_e60
run_post_suite "dcn_v2_g4_e60" "runs/v060/dcn_v2_g4_e60" 951
echo "[G4-GEN10] === STEP 5 (DCNTabM-v2 6.0ep) DONE ==="

NI2_CKPT="runs/v060/ni2_full_g4_e60/best_qsm.pt"
[ -f "$NI2_CKPT" ] || NI2_CKPT="runs/v060/ni2_full_g4_e60/last.pt"
DCN_CKPT="runs/v060/dcn_v2_g4_e60/best_qsm.pt"
[ -f "$DCN_CKPT" ] || DCN_CKPT="runs/v060/dcn_v2_g4_e60/best.pt"

echo "[G4-GEN10] === STEP 6: Upgrade to GEN-10 Master Teacher & Train Fixed SIM-QSM (5.00 ep, ndcg-w=0.0, gamma=0.25!) ==="
python3 -u gpu_v060/score_teacher_l4.py \
  --ckpts \
    MT18=/content/avito/ckpts/MT18_last.pt=0.15 \
    SLATE52="/content/avito/${SLATE_CKPT}=0.25" \
    NI2e60="/content/avito/${NI2_CKPT}=0.32" \
    DCNe60="/content/avito/${DCN_CKPT}=0.28" \
  --out /content/avito/hivaze_feats/train/gen10_master_teacher_fp16.npy

python3 -u gpu_v060/train_sim_ndcg_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod \
  --teacher hivaze_feats/train/gen10_master_teacher_fp16.npy --teacher-weight 0.60 \
  --ndcg-w 0.0 --d-model 320 --tabm-k 8 --epochs 5.00 \
  --max-cand 32768 --max-feeds 512 --eval-every 4000 --seed 2209 \
  --output runs/v060/sim_qsm_g4_e50
run_post_suite "sim_qsm_g4_e50" "runs/v060/sim_qsm_g4_e50" 961
echo "[G4-GEN10] === ALL 4 GEN-10 BLACKWELL ARCHITECTURES COMPLETE ==="
