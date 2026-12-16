#!/usr/bin/env python3
"""Quick 3s check of hgran20 files, clean_mt18_teacher_fp16 on CLONE-48K, and catboost/xgb/lgb versions."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
TG = SCR70 / "transgraph_v1"

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group

print("hgran20_v1:", sorted([p.name for p in (SCR70 / "hgran20_v1").iterdir()]))
for p in sorted((SCR70 / "hgran20_v1").glob("*.npy")):
    a = np.load(p, mmap_mode="r")
    print(f"  {p.name}: shape={a.shape} dtype={a.dtype}")

# Check teacher on CLONE-48K
feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
m_full = np.load(NN / "train/m.npy").astype(np.int64)
co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
ws = np.load(TG / "train_292k_win_shard.npy")
ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
ho_glob_f = feeds_292k[ho_f]
ho_glob_rows = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in ho_glob_f])
m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
y292 = np.load(TG / "train_292k_y.npy")
co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
ho_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
ho_m = m292[ho_f]
ho_y = y292[ho_loc_rows]

t_all = np.load(SCR60 / "outputs/clean_mt18_teacher_fp16.npy", mmap_mode="r")
t_ho = np.asarray(t_all[ho_glob_rows], dtype=np.float64)
print(f"\nteacher on CLONE-48K: finite={np.isfinite(t_ho).all()} mean={t_ho.mean():.4f} std={t_ho.std():.4f} min={t_ho.min():.2f} max={t_ho.max():.2f}")
print(f"  teacher CLONE-48K NDCG={ndcg_by_group(ho_y, t_ho, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(t_ho, ho_y, ho_m, ho_m>0):.5f}")
l6m6 = np.load(TG / "train_292k_l6m6_prior.npy", mmap_mode="r")[ho_loc_rows].astype(np.float64)
print(f"  l6m6    CLONE-48K NDCG={ndcg_by_group(ho_y, l6m6, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(l6m6, ho_y, ho_m, ho_m>0):.5f}")
print(f"  corr(teacher, l6m6) = {np.corrcoef(t_ho, l6m6)[0,1]:.4f}")

# Check packages
for pkg in ("lightgbm", "xgboost", "catboost", "torch", "scipy", "sklearn"):
    try:
        mod = __import__(pkg)
        print(f"  pkg {pkg}: {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  pkg {pkg}: MISSING ({e})")
