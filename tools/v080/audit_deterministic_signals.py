#!/usr/bin/env python3
"""3-second forensic audit of ALL deterministic / session / override signals on val and test!"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.metrics import ndcg_by_group
from tools.plateau_lib import ld as plateau_ld

print("=== 1. /data/avito_v049_cpu/session_signals & b3_v2 inventory ===")
for d in [BASE / "session_signals", BASE / "b3_v2"]:
    print(f"  {d}:")
    for p in sorted(d.iterdir()):
        if p.suffix == ".npy":
            a = np.load(p)
            print(f"    {p.name:34s}: shape={str(a.shape):14s} dtype={str(a.dtype):8s} nz={(a!=0).sum():8,} ({100*(a!=0).mean():.4f}%)")
        else:
            print(f"    {p.name}")

y_v = np.load(NN / "val/target.npy")
m_v = np.load(NN / "val/m.npy").astype(np.int32)
m_t = np.load(NN / "test/m.npy").astype(np.int32)
ts_t = np.load(NN / "test/timestamp.npy")
# Public test split ~ first half of test timestamp (check pub_f from plateau)
A_hits_v = plateau_ld("A_hits_v").astype(bool)
A_hits_t = plateau_ld("A_hits_t").astype(bool)
A_neg_v = plateau_ld("A_neg_v").astype(bool)
A_neg_t = plateau_ld("A_neg_t").astype(bool)
neg_anon_t = plateau_ld("neg_anon_t").astype(bool)

ha_v = np.load(BASE / "session_signals/val_hits_anon.npy").astype(bool)
ha_t = np.load(BASE / "session_signals/test_hits_anon.npy").astype(bool)

print("\n=== 2. Exact Precision & Overlap of hits vs hits_anon ===")
print(f"  VAL A_hits_v   : n={A_hits_v.sum():5,} | mean(y)={y_v[A_hits_v].mean():.4f}")
print(f"  VAL hits_anon  : n={ha_v.sum():5,} | mean(y)={y_v[ha_v].mean():.4f} | NEW (not in A_hits_v)={(ha_v & ~A_hits_v).sum():,}")
if (ha_v & ~A_hits_v).any():
    print(f"    NEW hits_anon precision on VAL: mean(y)={y_v[ha_v & ~A_hits_v].mean():.4f}")
print(f"  TEST A_hits_t  : n={A_hits_t.sum():5,}")
print(f"  TEST hits_anon : n={ha_t.sum():5,} | NEW (not in A_hits_t)={(ha_t & ~A_hits_t).sum():,}")

# Check NDCG impact on val of boosting ha_v on top of v060_FINAL!
v60_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
nd0 = ndcg_by_group(y_v, v60_v + 1e3 * A_hits_v - 3.0 * A_neg_v, m_v, (None,))["ndcg"].mean()
for w in (0.0, 1.0, 3.0, 10.0, 1e3):
    nd1 = ndcg_by_group(y_v, v60_v + 1e3 * A_hits_v + w * (ha_v & ~A_hits_v) - 3.0 * A_neg_v, m_v, (None,))["ndcg"].mean()
    print(f"  VAL NDCG with +{w:6.1f} * new_hits_anon: {nd1:.6f} ({nd1-nd0:+.6f})")

# Check if val_v060_solo_final already has ha_v scored high!
if (ha_v & ~A_hits_v).any():
    print(f"  v060_FINAL score on new_hits_anon: mean={v60_v[ha_v & ~A_hits_v].mean():.3f} (vs all mean={v60_v.mean():.3f})")

# Check ALL other session_signals on val!
for p in sorted((BASE / "session_signals").glob("val_*.npy")):
    a = np.load(p)
    if a.ndim == 1 and len(a) == len(y_v):
        mk = a != 0
        if mk.any():
            print(f"  val {p.name:30s}: nz={mk.sum():7,} | mean(y|nz)={y_v[mk].mean():.4f} | mean(y|nz & ~A_hits)={y_v[mk & ~A_hits_v].mean() if (mk & ~A_hits_v).any() else -1:.4f}")
