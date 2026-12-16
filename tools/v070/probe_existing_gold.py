#!/usr/bin/env python3
"""Fast (<15s, 4 threads) audit of ALL unused v060 artifacts + clean de-leaked baseline check."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT = SCRATCH / "outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))

    fin_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    has_v = np.abs(panel_v[:, 19]) > 1e-8
    nd_fin = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
    q_fin = float(qsm_loss_np(fin_v, vy, vm, vm > 0))
    ql_fin = float(qsm_loss_np(fin_v, vy, vm, late_v))
    print(f"[REF v060_FINAL] ALL={nd_fin.mean():.5f} LA={nd_fin[late_v].mean():.5f} Q={q_fin:.5f} Ql={ql_fin:.5f}", flush=True)

    print("\n=== 1. UNUSED ARTIFACT FILES INVENTORY & QUICK QUALITY CHECK ===")
    for sub in ["counter_v14_gen10", "r8_v060_ndcg", "r9_v060_poplight_et", "rand_gbdt_s1", "top32_pretrain_533k",
                "ftreg_live_ni2_full_g4_e60", "ftreg_live_ni2_poplight", "ftreg_live_slatepair_v2_g4_e52",
                "ftreg_live_dcn_v2_g4_e60", "ftreg_live_sim_qsm_g4_e34",
                "lupi3_ni2_full_g4_e60", "lupi3_ni2_poplight", "lupi3_slatepair_v2_g4_e52", "lupi3_dcn_v2_g4_e60"]:
        d = OUT / sub
        if not d.exists():
            continue
        files = sorted([p.name for p in d.iterdir() if p.is_file()])
        print(f"  [{sub}] files={files[:8]}")
        # Find val_*.npy and test_*.npy pairs
        for p in sorted(d.glob("val*.npy")):
            tp = d / p.name.replace("val", "test", 1)
            if not tp.exists():
                continue
            arr = np.load(p).astype(np.float64)
            if arr.ndim != 1 or len(arr) != len(vy):
                continue
            tarr = np.load(tp).astype(np.float64)
            if not (np.isfinite(arr).all() and np.isfinite(tarr).all()):
                continue
            sc = fc(arr, vm)
            par = 100.0 * tarr.std() / max(arr.std(), 1e-8)
            corr = float(np.corrcoef(sc, fin_v)[0, 1])
            # Solo if high corr (>0.7), else additive test on fin_v
            if corr > 0.70:
                nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
                q = float(qsm_loss_np(sc, vy, vm, vm > 0))
                ql = float(qsm_loss_np(sc, vy, vm, late_v))
                # Also test small blend 0.08 into fin_v
                ndb = ndcg_by_group(vy, fin_v + 0.08 * (sc - fin_v), vm, (None,))["ndcg"]
                qb = float(qsm_loss_np(fin_v + 0.08 * (sc - fin_v), vy, vm, vm > 0))
                print(f"      {p.name:32s} SOLO: ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f} corr={corr:.4f} par={par:.1f}% | +8%FIN: dALL={ndb.mean()-nd_fin.mean():+.5f} dQ={qb-q_fin:+.5f}")
            else:
                # Test optimal small step a in [0.02, 0.05, 0.15, 0.30]
                best = (0.0, 0.0, 0.0, 0.0)
                for a in (0.03, 0.08, 0.15, 0.30, 0.50):
                    cand = fin_v + a * sc
                    qb = float(qsm_loss_np(cand, vy, vm, vm > 0))
                    if qb < q_fin + best[1]:
                        ndb = ndcg_by_group(vy, cand, vm, (None,))["ndcg"]
                        best = (a, qb - q_fin, float(ndb.mean() - nd_fin.mean()), float(qsm_loss_np(cand, vy, vm, late_v) - ql_fin))
                print(f"      {p.name:32s} RESID: std={arr.std():.4f} nz={100*(np.abs(arr)>1e-7).mean():5.1f}% corr={corr:+.4f} par={par:.1f}% | best_a={best[0]:.2f}: dALL={best[2]:+.5f} dQ={best[1]:+.5f} dQl={best[3]:+.5f}")

    # Specifically compare counter_v14_gen10 vs v13 vs wcp0 on has_fut rows!
    print("\n=== 2. COUNTER-PHYSICS COMPARISON ON has_fut ROWS ===")
    wcp0 = panel_v[:, 19]
    v13 = panel_v[:, 20]
    base_nocp = fin_v - 0.65 * wcp0 - 0.35 * v13  # approx non-CP base
    # Actually better: use s2_v - wcp_v (exact non-CP Stage-2 base!)
    wcp_s2 = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    base_s2_nocp = s2_v - wcp_s2
    nd_nocp = ndcg_by_group(vy, base_s2_nocp, vm, (None,))["ndcg"]
    q_nocp = float(qsm_loss_np(base_s2_nocp, vy, vm, vm > 0))
    print(f"  Gen10_S2 NO-CP base: ALL={nd_nocp.mean():.5f} Q={q_nocp:.5f}")
    cp_cands = [("wcp0", wcp0), ("v13_bp2", v13), ("wcp_s2 (65/35)", wcp_s2)]
    for p in sorted((OUT / "counter_v14_gen10").glob("val_*.npy")):
        arr = np.load(p).astype(np.float64)
        if len(arr) == len(vy):
            cp_cands.append(("v14:" + p.stem.replace("val_", ""), arr))
    for nm, cp in cp_cands:
        # Scale cp to match wcp0 std on has_v
        sc_fac = float(wcp0[has_v].std()) / max(float(cp[has_v].std()), 1e-8)
        cp_s = cp * sc_fac
        best_a, best_q, best_nd = 0.0, 99.0, 0.0
        for a in (0.7, 0.85, 1.0, 1.15, 1.3):
            cand = base_s2_nocp + a * cp_s
            q = float(qsm_loss_np(cand, vy, vm, vm > 0))
            if q < best_q:
                best_q = q; best_a = a
                best_nd = float(ndcg_by_group(vy, cand, vm, (None,))["ndcg"].mean())
        print(f"  {nm:30s} | best_a={best_a:.2f}: ALL={best_nd:.5f} ({best_nd-nd_nocp.mean():+.5f}) Q={best_q:.5f} ({best_q-q_nocp:+.5f})")

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
