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

# C1. Refresh Causal Global-16 (g16) using Val (Sep 20-23) + Chronological Val-Late Proof on MT5 & MT12! (~10m)
run_step "Refresh g16 from Val (chronological late proof + test)" \
  bash -c "python3 -u -m tools.refresh_g16_from_val --threads 32 --n-shards 4 > /workspace/avito/runs/v045/refresh_g16.log 2>&1"

for MDIR in MT5_full_g16_knots_g2_s955 MT12_full_luo_g16_pre2_knots_g3_s962; do
  if [ -f "runs/v045/$MDIR/last.pt" ]; then
    run_step "Score refreshed g16 on $MDIR" \
      bash -c "python3 -u -m tools.score_refreshed_g16_gpu --ckpt runs/v045/$MDIR/last.pt --out-dir runs/v045/${MDIR}_g16ref > /workspace/avito/runs/v045/${MDIR}_g16ref.log 2>&1"
  fi
done

# C2a. Build Zero-Val-Label 12-MT Prior (preserving >=28% true poplight!) + Privileged Test Teacher + Unbiased Counter-Physics v10! (~35m)
run_step "Build 12-MT Gen-3 val/test prior & zero-val-label LUPI test teacher" \
  bash -c "python3 -u - << 'PY' > /workspace/avito/runs/v045/prior_v10_12mt.log 2>&1
from pathlib import Path
import numpy as np
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask

NN = Path('artifacts/nn')
m_v, m_t = np.load(NN/'val/m.npy'), np.load(NN/'test/m.npy')
ts_t = np.load(NN/'test/timestamp.npy')
pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
def fc(x, m):
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    return (x.astype(np.float64) - np.repeat(np.add.reduceat(x.astype(np.float64), st)/m, m)).astype(np.float32)

members = [
    ('runs/v045/MT1_full_luo_s951', 0.05),
    ('runs/v045/MT2_poplight_s952', 0.05),
    ('runs/v045/MT3_full_luo_pseudo_g2_s953', 0.08),
    ('runs/v045/MT4_full_luo_knots_g2_s954', 0.10),
    ('runs/v045/MT5_full_g16_knots_g2_s955', 0.17),
    ('runs/v045/MT6_poplight_g2_s956', 0.08),
    ('runs/v045/MT7_full_luo_d256_3L_g2_s957', 0.04),
    ('runs/v045/MT8_poplight_pseudo_g2_s958', 0.15),
    ('runs/v045/MT9_full_luo_pre2_knots_rdrop_g3_s959', 0.04),
    ('runs/v045/MT10_poplight_pre2_pseudo_rdrop_g3_s960', 0.04),
    ('runs/v045/MT11_full_luo_pre2_histaux_pseudo_g3_s961', 0.09),
    ('runs/v045/MT12_full_luo_g16_pre2_knots_g3_s962', 0.11),
]
pv = np.zeros(int(m_v.sum()), np.float64); pt = np.zeros(int(m_t.sum()), np.float64); ws = 0.0
for rd, w in members:
    p = Path(rd)
    if (p/'val_scores.npy').exists() and (p/'test_scores.npy').exists():
        v = fc(np.load(p/'val_scores.npy'), m_v); t = fc(np.load(p/'test_scores.npy'), m_t)
        sd = float(v.std()) + 1e-6
        pv += w * (v / sd); pt += w * (t / sd); ws += w
        print(f'  + {p.name} w={w:.3f}')
pv = fc(pv / ws, m_v); pt = fc(pt / ws, m_t)
out = Path('runs/v045/prior_v10_12mt'); out.mkdir(parents=True, exist_ok=True)
np.save(out/'prior_val.npy', pv); np.save(out/'prior_test.npy', pt)
print(f'SAVED 12-MT prior (wsum={ws:.3f}) std v={pv.std():.4f} t={pt.std():.4f}')

# Build ZERO-VAL-LABEL privileged test teacher for Cross-Fitted LUPI-MuonTabR!
cp5_p = Path('runs/v045/cp5_clean/test_cp5_v046c.npy')
has_p = Path('runs/v045/cp5_clean/test_has_fut.npy')
fj9_p = Path('runs/v045/f5_traj_v9_muon/test_traj_nn_v9.npy')
if cp5_p.exists() and has_p.exists() and fj9_p.exists():
    cp5_t = np.load(cp5_p).astype(np.float64)
    has_t = np.load(has_p).astype(bool)
    fj9_raw = np.load(fj9_p).astype(np.float64)
    fj9_t = np.where(has_t, fj9_raw - fj9_raw[pub_r & has_t].mean(), 0.0)
    hits_t, _, _ = fixed_hits('test')
    neg_t = same_user_repeat_neg_mask('test')
    # Scale pt to natural MuonTabR logit std (~1.17) + clean Counter-Physics + hits/neg
    pt_sc = pt.astype(np.float64) * (1.17 / (float(pt.std()) + 1e-6))
    teach_t = pt_sc + 0.95 * (0.88 * cp5_t + 0.14 * fj9_t) + 6.0 * (hits_t > 0.5) - 3.0 * (neg_t > 0.5)
    co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
    active_f = np.array([bool(has_t[co_t[i]:co_t[i+1]].any() or (hits_t[co_t[i]:co_t[i+1]] > 0.5).any()) for i in range(len(m_t))], dtype=bool)
    np.save(out/'lupi_teacher_test.npy', teach_t.astype(np.float32))
    np.save(out/'lupi_active_feeds.npy', active_f)
    print(f'SAVED LUPI test teacher: std={teach_t.std():.4f} active_feeds={active_f.sum():,}/{len(m_t):,}')
PY"

run_step "Unbiased Counter-Physics v10 Extract (533k un-memorized L6+M6 + hivaze/pre2 ctx)" \
  bash -c "python3 -u -m tools.train_counter_v10_unbiased_gpu --phase extract --cache-dir /tmp/cv10_unb_cache --prior-val runs/v045/prior_v10_12mt/prior_val.npy --prior-test runs/v045/prior_v10_12mt/prior_test.npy --out runs/v045/counter_v10_unbiased --neg-keep 0.15 --threads 32 > /workspace/avito/runs/v045/counter_v10_extract.log 2>&1"

run_step "Unbiased Counter-Physics v10 Train + 12-MT Pass-2 BP" \
  bash -c "python3 -u -m tools.train_counter_v10_unbiased_gpu --phase train --cache-dir /tmp/cv10_unb_cache --prior-val runs/v045/prior_v10_12mt/prior_val.npy --prior-test runs/v045/prior_v10_12mt/prior_test.npy --out runs/v045/counter_v10_unbiased --device cuda > /workspace/avito/runs/v045/counter_v10_train.log 2>&1"

# C2b. R292v4 MuonTabR-Meta GBDT Residual Ranker (XGB d6 + XGB lg63 + CatBoost QSM d7 on 220k train feeds, ZERO val labels!) (~12m)
run_step "Train R292v4 MuonTabR-Meta GBDT Residual Ranker (XGB d6/lg63 + CB QSM d7)" \
  bash -c "python3 -u -m tools.train_r292_v4_muon_gbdt_gpu --members MT1=runs/v045/MT1_full_luo_s951=0.08 MT2=runs/v045/MT2_poplight_s952=0.06 MT3=runs/v045/MT3_full_luo_pseudo_g2_s953=0.11 MT4=runs/v045/MT4_full_luo_knots_g2_s954=0.14 MT5=runs/v045/MT5_full_g16_knots_g2_s955=0.25 MT6=runs/v045/MT6_poplight_g2_s956=0.09 MT7=runs/v045/MT7_full_luo_d256_3L_g2_s957=0.05 MT8=runs/v045/MT8_poplight_pseudo_g2_s958=0.16 MR2=runs/v044/MR2_MegaV2=0.06 --max-feeds 220000 --out runs/v045/r292_v4_muon --device cuda > /workspace/avito/runs/v045/r292_v4_muon.log 2>&1"

# C2c. Cross-Fitted LUPI-MuonTabR (4 diverse backbones, ZERO val labels, user-grouped 2-fold test CP distillation!) (~15m total)
if [ -f "runs/v045/prior_v10_12mt/lupi_teacher_test.npy" ]; then
  for SPEC in \
    "MT5_full_g16_knots_g2_s955:701" \
    "MT8_poplight_pseudo_g2_s958:702" \
    "MT11_full_luo_pre2_histaux_pseudo_g3_s961:703" \
    "MT12_full_luo_g16_pre2_knots_g3_s962:704"; do
    MDIR="${SPEC%%:*}"
    SEED="${SPEC##*:}"
    if [ -f "runs/v045/$MDIR/last.pt" ]; then
      run_step "Cross-Fitted LUPI-MuonTabR on $MDIR" \
        bash -c "python3 -u -m tools.train_lupi_muon_tabr_gpu --ckpt runs/v045/$MDIR/last.pt --teacher-test runs/v045/prior_v10_12mt/lupi_teacher_test.npy --test-active-feeds runs/v045/prior_v10_12mt/lupi_active_feeds.npy --output runs/v045/LUPI_$MDIR --steps 1600 --lr 2.0e-5 --pseudo-every 3 --pseudo-w 0.80 --seed $SEED > /workspace/avito/runs/v045/LUPI_$MDIR.log 2>&1"
    fi
  done
fi

# C3. Gen-4 Breakthrough Flagship: MT13 (NorMuon + PLR Periodic Embeddings + Knots + R-Drop + SWA + pre2!) (~2.5h)
G3T=/workspace/avito/hivaze_feats/train/super_teacher_gen3_fp16.npy
run_step "Train MT13_full_luo_pre2_normuon_plr_g4_s963" \
  bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT13_full_luo_pre2_normuon_plr_g4_s963 --teacher-path $G3T --teacher-weight 0.5 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view full_luo_pre2 --d 192 --heads 4 --use-knots 1 --use-plr 1 --normuon 1 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.15 --seed 963 > /workspace/avito/runs/v045/MT13_full_luo_pre2_normuon_plr_g4_s963.log 2>&1"

if [ -f "runs/v045/MT13_full_luo_pre2_normuon_plr_g4_s963/last.pt" ]; then
  run_step "FT MT13_full_luo_pre2_normuon_plr_g4_s963 (drift-free --no-gk26)" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT13_full_luo_pre2_normuon_plr_g4_s963/last.pt --no-gk26 --output runs/v045/FT_MT13_full_luo_pre2_normuon_plr_g4_s963 > /workspace/avito/runs/v045/FT_MT13_full_luo_pre2_normuon_plr_g4_s963.log 2>&1"
fi

# C4. Gen-4 TRUE Lag-Proof Flagship: MT14 (NorMuon + PLR + TabM_mini k=8 [ICLR 2025!] + PURE poplight [NO pre2 id_bias!] + pseudo + R-Drop + SWA!) (~2.5h)
run_step "Train MT14_poplight_normuon_plr_tabm_pseudo_g4_s964" \
  bash -c "python3 -u -m avito.muon_tabr_ranker --output runs/v045/MT14_poplight_normuon_plr_tabm_pseudo_g4_s964 --teacher-path $G3T --teacher-weight 0.5 --explore-prob 0.02 --epochs 10 --lr 2e-3 --wd 0.02 --eval-every 4000 --storage gpu --predict-test --view poplight --d 192 --heads 4 --use-knots 1 --use-plr 1 --tabm-k 8 --normuon 1 --pseudo-ratio 1.0 --pseudo-w 0.3 --rdrop-w 0.5 --pos-weight-end 0.1 --swa-frac 0.15 --seed 964 > /workspace/avito/runs/v045/MT14_poplight_normuon_plr_tabm_pseudo_g4_s964.log 2>&1"

if [ -f "runs/v045/MT14_poplight_normuon_plr_tabm_pseudo_g4_s964/last.pt" ]; then
  run_step "FT MT14_poplight_normuon_plr_tabm_pseudo_g4_s964" \
    bash -c "python3 -u -m tools.finetune_muon_tabr --ckpt runs/v045/MT14_poplight_normuon_plr_tabm_pseudo_g4_s964/last.pt --output runs/v045/FT_MT14_poplight_normuon_plr_tabm_pseudo_g4_s964 > /workspace/avito/runs/v045/FT_MT14_poplight_normuon_plr_tabm_pseudo_g4_s964.log 2>&1"
fi

echo "[$(date -u +%H:%M:%S)] === WAVE C GRAND FINALE COMPLETE! ==="
