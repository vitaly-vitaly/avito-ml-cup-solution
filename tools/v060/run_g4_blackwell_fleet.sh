#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[G4-FLEET] === 0/4: Convert val/test ctx21 & build train hivaze_feats on 44 vCPUs (NO luo!) ==="
python3 -c 'import numpy as np; from pathlib import Path
for sp in ("val","test"):
    d=Path("/content/avito/hivaze_feats")/sp
    for b in ("ctx21","covis3","luo5"):
        p32,p16=d/f"{b}_f32.npy",d/f"{b}.npy"
        if p32.exists() and not p16.exists(): np.save(p16,np.load(p32).astype(np.float16))'
if [ ! -f hivaze_feats/train/ctx21.npy ] || [ ! -f hivaze_feats/train/covis3.npy ] || [ ! -f hivaze_feats/train/xp_imp_c50.npy ] || [ ! -f hivaze_feats/train/gap_share.npy ]; then
  python3 -u tools/build_hivaze_feats.py \
    --nn-dir /content/avito/artifacts/nn \
    --data-dir /content/avito/data/competition \
    --f32-dir /content/avito/f32 \
    --out-dir /content/avito/hivaze_feats \
    --only ctx,xp,covis,gap --splits train --threads 44
fi

run_post_suite() {
  local NAME="$1"
  local DIR="$2"
  local SEED="$3"
  local CKPT="$DIR/best_qsm.pt"
  [ -f "$CKPT" ] || CKPT="$DIR/best.pt"
  [ -f "$CKPT" ] || CKPT="$DIR/last.pt"
  echo "[G4-FLEET] --- Post-Suite [$NAME]: ZERO-luo11 FT_reg_BASE + FT_reg_LIVE + LUPI v3 on $CKPT ---"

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

echo "[G4-FLEET] === 1/4: Gen-9 SIM-NDCG full_g16 (4.50 ep WSD + Dual-GSU + Direct ApproxNDCG + prod b_exam=0.25) ==="
python3 -u gpu_v060/train_sim_ndcg_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.25 --exam-mode prod \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
  --ndcg-w 0.25 --d-model 320 --tabm-k 8 --epochs 4.50 \
  --max-cand 32768 --max-feeds 512 --eval-every 3000 --seed 2201 \
  --output runs/v060/sim_ndcg_g4_e45
run_post_suite "sim_ndcg_g4_e45" "runs/v060/sim_ndcg_g4_e45" 921
echo "[G4-FLEET] === PHASE 1 (SIM-NDCG 4.5ep) DONE ==="

echo "[G4-FLEET] === 2/4: Gen-9 SlatePair-v2 full_g16 (4.00 ep WSD + 8-Edge Pairwise Slate Tx + ApproxNDCG + prod b_exam=0.25) ==="
python3 -u gpu_v060/train_slatepair_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.25 --exam-mode prod \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
  --ndcg-w 0.20 --d-model 256 --n-slate-layers 2 --n-heads 8 --tabm-k 8 --epochs 4.00 \
  --max-cand 24576 --max-feeds 384 --eval-every 3500 --seed 2301 \
  --output runs/v060/slatepair_v2_g4_e40
run_post_suite "slatepair_v2_g4_e40" "runs/v060/slatepair_v2_g4_e40" 931
echo "[G4-FLEET] === PHASE 2 (SlatePair-v2 4.0ep) DONE ==="

echo "[G4-FLEET] === 3/4: Gen-9 NextItem-v2 full_g16 v2 (4.50 ep WSD + prod b_exam=0.20) ==="
python3 -u gpu_v060/nextitem_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
  --d-model 320 --n-cross 3 --n-blocks 3 --tabm-k 12 --epochs 4.50 \
  --max-cand 32768 --max-feeds 512 --eval-every 3000 --seed 2109 \
  --output runs/v060/ni2_full_g4_e45
run_post_suite "ni2_full_g4_e45" "runs/v060/ni2_full_g4_e45" 941
echo "[G4-FLEET] === PHASE 3 (NextItem-v2 4.5ep) DONE ==="

echo "[G4-FLEET] === 4/4: Gen-9 DCNTabM-v2 full_g16 v2 (4.50 ep WSD + prod b_exam=0.20) ==="
python3 -u gpu_v060/train_dcn_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
  --d-model 320 --n-dcn-layers 6 --tabm-k 12 --epochs 4.50 \
  --max-cand 32768 --max-feeds 512 --eval-every 3000 --seed 2119 \
  --output runs/v060/dcn_v2_g4_e45
run_post_suite "dcn_v2_g4_e45" "runs/v060/dcn_v2_g4_e45" 951
echo "[G4-FLEET] === ALL 4 BLACKWELL GEN-9 FULL-EPOCH ARCHITECTURES COMPLETE ==="
