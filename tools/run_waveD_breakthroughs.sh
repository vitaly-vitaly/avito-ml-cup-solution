#!/usr/bin/env bash
# Wave D Clean High-ROI Pipeline (100% FREE of raw pre2 P0.3 contamination & broken LUPI!):
#   D0. Build 100% CLEAN 8-MT Prior (MT1..MT8 matching v046c=0.402133 LB — ZERO MT9..MT12 raw pre2!) (~15s)
#   D3. Counter-Physics v11 (6-shard outage-clean, >16m 2-regime kernel, exact row_id Cavity BP, val->test past bridge, Stage-A CB QSM!) (~35m)
#   D4. Masked BiGRU F5TrajTransformer v11 (fj11 w/ v11 Pass-1 Cavity BP + val->test past bridge!) (~20m)
#   D5. Breakthrough #5: Fixed Cross-Fitted Privileged Soft-Target Val FT (seed=42, --no-gk26, /max_feeds) on CLEAN MT3/MT4/MT5/MT6/MT8 (~20m)
#   -> Automatically chains into Wave E (PFD-Avito God-Teacher from CLEAN MT5 + MuonTabR-Edge full_g16 + Lag-Proof PopLight TabM)!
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

# D0. Build 100% CLEAN 8-MT Prior (exact v046c MT1..MT8, ZERO raw pre2!)
run_step "D0: Build CLEAN 8-MT Prior (MT1..MT8, ZERO pre2)" \
  bash -c "python3 -u - << 'PY' > /workspace/avito/runs/v045/prior_v11_clean8mt.log 2>&1
from pathlib import Path
import numpy as np

NN = Path('artifacts/nn')
m_v, m_t = np.load(NN/'val/m.npy'), np.load(NN/'test/m.npy')
def fc(x, m):
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    return (x.astype(np.float64) - np.repeat(np.add.reduceat(x.astype(np.float64), st)/m, m)).astype(np.float32)

members = [
    ('runs/v045/MT1_full_luo_s951', 0.08),
    ('runs/v045/MT2_poplight_s952', 0.05),
    ('runs/v045/MT3_full_luo_pseudo_g2_s953', 0.11),
    ('runs/v045/MT4_full_luo_knots_g2_s954', 0.14),
    ('runs/v045/MT5_full_g16_knots_g2_s955', 0.25),
    ('runs/v045/MT6_poplight_g2_s956', 0.09),
    ('runs/v045/MT7_full_luo_d256_3L_g2_s957', 0.06),
    ('runs/v045/MT8_poplight_pseudo_g2_s958', 0.16),
]
pv = np.zeros(int(m_v.sum()), np.float64); pt = np.zeros(int(m_t.sum()), np.float64); ws = 0.0
for rd, w in members:
    p = Path(rd)
    v = fc(np.load(p/'val_scores.npy'), m_v); t = fc(np.load(p/'test_scores.npy'), m_t)
    sd = float(v.std()) + 1e-6
    pv += w * (v / sd); pt += w * (t / sd); ws += w
pv = fc(pv / ws, m_v); pt = fc(pt / ws, m_t)
out = Path('runs/v045/prior_v11_clean8mt'); out.mkdir(parents=True, exist_ok=True)
np.save(out/'prior_val.npy', pv); np.save(out/'prior_test.npy', pt)
print(f'SAVED CLEAN 8-MT prior (wsum={ws:.3f}) std v={pv.std():.4f} t={pt.std():.4f}')
PY"

# D3. Counter-Physics v11 (6-shard outage-clean, >16m 2-regime kernel, exact row_id Cavity BP, val->test past bridge, Stage-A CB QSM!) (~35m)
run_step "D3a: Counter-Physics v11 Extract (6-shard outage-clean + val->test past bridge)" \
  bash -c "python3 -u -m tools.train_counter_v11_cavity_gpu --phase extract --cache-dir /tmp/cv11_cavity_cache --prior-val runs/v045/prior_v11_clean8mt/prior_val.npy --prior-test runs/v045/prior_v11_clean8mt/prior_test.npy --out runs/v045/counter_v11_cavity --neg-keep 0.15 --threads 32 > /workspace/avito/runs/v045/counter_v11_extract.log 2>&1"

run_step "D3b: Counter-Physics v11 Train (XGB d6/lg63 + CB d7 + Stage-A CB QSM d7 + Exact Cavity BP)" \
  bash -c "python3 -u -m tools.train_counter_v11_cavity_gpu --phase train --cache-dir /tmp/cv11_cavity_cache --prior-val runs/v045/prior_v11_clean8mt/prior_val.npy --prior-test runs/v045/prior_v11_clean8mt/prior_test.npy --out runs/v045/counter_v11_cavity --device cuda --threads 32 > /workspace/avito/runs/v045/counter_v11_train.log 2>&1"

rm -rf /tmp/cv11_cavity_cache

# D4. Masked BiGRU F5TrajTransformer v11 (fj11 w/ v11 Pass-1 Cavity BP + val->test past bridge!) (~20m)
run_step "D4: Masked BiGRU F5TrajTransformer v11 (fj11 Cavity)" \
  bash -c "python3 -u -m tools.train_f5_traj_v11_cavity_gpu --prior-val runs/v045/prior_v11_clean8mt/prior_val.npy --prior-test runs/v045/prior_v11_clean8mt/prior_test.npy --bp-val-delta runs/v045/counter_v11_cavity/val_V11_PASS1_ENS4.npy --bp-test-delta runs/v045/counter_v11_cavity/test_V11_PASS1_ENS4.npy --out runs/v045/f5_traj_v11_cavity --epochs 7 --n-seeds 4 --threads 32 --device cuda > /workspace/avito/runs/v045/f5_traj_v11_cavity.log 2>&1"

# D5. Zero-Val-Label Privileged Val Soft Teacher (CLEAN 8-MT + v11 Cavity CP + fj11) & B5 Soft-Target Val FT on CLEAN MT3/MT4/MT5/MT6/MT8!
run_step "D5a: Build zero-val-label privileged val soft teacher (CLEAN 8-MT + v11)" \
  bash -c "python3 -u - << 'PY' > /workspace/avito/runs/v045/b5_soft_teacher.log 2>&1
from pathlib import Path
import numpy as np
pv = np.load('runs/v045/prior_v11_clean8mt/prior_val.npy').astype(np.float64)
pv = pv * (1.17 / (float(pv.std()) + 1e-6))
cp11 = Path('runs/v045/counter_v11_cavity/val_V11_CAVITY_BP_ENS4.npy')
fj11 = Path('runs/v045/f5_traj_v11_cavity/val_traj_nn_v11.npy')
cp = np.load(cp11).astype(np.float64) if cp11.exists() else 0.0
fj = np.load(fj11).astype(np.float64) if fj11.exists() else 0.0
teach_v = pv + 0.85 * cp + 0.15 * fj
np.save('runs/v045/prior_v11_clean8mt/b5_soft_teacher_val.npy', teach_v.astype(np.float32))
print(f'SAVED zero-val-label B5 soft teacher val: std={teach_v.std():.4f} (cp11={cp11.exists()}, fj11={fj11.exists()})')
PY"

for MDIR in \
  MT3_full_luo_pseudo_g2_s953 \
  MT4_full_luo_knots_g2_s954 \
  MT5_full_g16_knots_g2_s955 \
  MT6_poplight_g2_s956 \
  MT8_poplight_pseudo_g2_s958; do
  if [ -f "runs/v045/$MDIR/last.pt" ]; then
    run_step "D5b: B5 Soft-Target Val FT (seed42, --no-gk26) on CLEAN $MDIR" \
      bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/$MDIR/last.pt --no-gk26 --seed42-folds --soft-teacher-val runs/v045/prior_v11_clean8mt/b5_soft_teacher_val.npy --soft-alpha 0.35 --soft-temp 1.0 --output runs/v045/FT_B5_$MDIR > /workspace/avito/runs/v045/FT_B5_$MDIR.log 2>&1"
  fi
done

echo "[$(date -u +%H:%M:%S)] === WAVE D COMPLETE — CHAINING STRAIGHT INTO WAVE E (PFD-AVITO GOD-TEACHER)! ==="
bash /workspace/avito/tools/run_waveE_pfd_god.sh
