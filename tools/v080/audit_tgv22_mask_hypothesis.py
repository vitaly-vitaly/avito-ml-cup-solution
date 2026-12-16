#!/usr/bin/env python3
"""Verify our scientific hypothesis: did `tgv22_exactnull_s42` Ep 3 crush `wcp60` on active (`has_fut`) rows
and only fail overall on `VAL` because unmasked `PROP` on `~active` rows memorized `L6+M6` prior fixes?"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

y_v = np.load(NN / "val/target.npy")
m_v = np.load(NN / "val/m.npy").astype(np.int32)
fr_v = (np.load(NN / "val/st_ic.npy") == 0)
_, _, late_v = val_splits(str(NN))
all_v = m_v > 0

s2_v = np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
wcp60 = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
nocp = s2_v - wcp60
lg = np.load(SCR70 / "transgraph_v1/val_lgv3_48.npy")
has_ff = lg[:, 44] > 0.5
has_fh = lg[:, 45] > 0.5
has_any = (np.abs(lg).sum(axis=1) > 1e-6)
tg = np.load(OUT80 / "tgv22_exactnull_s42/val_tgv2.npy").astype(np.float64)

nd0 = ndcg_by_group(y_v, nocp, m_v, (None,))["ndcg"].mean()
q0 = float(qsm_loss_np(nocp, y_v, m_v, all_v))
ql0 = float(qsm_loss_np(nocp, y_v, m_v, late_v))
print(f"BASE NO-CP       : ND={nd0:.5f} Q={q0:.5f} Ql={ql0:.5f}")

def show(nm, d):
    nd = ndcg_by_group(y_v, nocp + d, m_v, (None,))["ndcg"].mean()
    q = float(qsm_loss_np(nocp + d, y_v, m_v, all_v))
    ql = float(qsm_loss_np(nocp + d, y_v, m_v, late_v))
    print(f"  {nm:26s}: ND={nd:.5f} ({nd-nd0:+.5f}) Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f})")

show("wcp60 ref (100%)", wcp60)
show("tgv22 RAW (unmasked)", tg)
tg_ff = np.where(has_ff, tg, 0.0)
tg_fh = np.where(has_ff | has_fh, tg, 0.0)
tg_act = np.where(has_any, tg, 0.0)
show("tgv22 MASKED has_ff only", tg_ff)
show("tgv22 MASKED ff|fh", tg_fh)
show("tgv22 MASKED any_act", tg_act)

# Scale tg_ff to wcp60 std and blend with wcp60!
sd_w = float(wcp60[has_ff].std())
tg_ff_s = tg_ff * (sd_w / max(float(tg_ff[has_ff].std()), 1e-8))
# Freshness-align tg_ff_s to wcp60!
for mk in (has_ff & fr_v, has_ff & (~fr_v)):
    tg_ff_s[mk] += float(wcp60[mk].mean() - tg_ff_s[mk].mean())
show("tgv22_ff_aligned (100%)", tg_ff_s)
for w in (0.15, 0.25, 0.35, 0.50):
    show(f"{int(100*(1-w))}% wcp60 + {int(100*w)}% tgv22_ff", (1.0 - w) * wcp60 + w * tg_ff_s)
