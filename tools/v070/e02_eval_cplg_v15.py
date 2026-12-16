#!/usr/bin/env python3
"""Evaluate CP_LG_v15_LGB head-to-head vs wcp0 & v14 CP, and test blending into v060_FINAL!"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def main():
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0

    # Load exact v060_FINAL (Stage-2 solo + Stage-3 final), NO-CP base, wcp0, v14, and brand-new v15!
    s2_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp_v = fc(s2_v - wcp_v, vm)

    # Check if Stage-3 final submission OOF exists
    fin_p = SCRATCH_OLD / "clean_anchors/val_gen10_final_solo_s3.npy"
    panel_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_panel.npy", mmap_mode="r")
    wcp0_v = np.asarray(panel_v[:, 19], np.float64)
    v13_v = np.asarray(panel_v[:, 20], np.float64)
    v14_lgb_v = np.load(SCRATCH_OLD / "outputs/counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64)
    v14_cb_v = np.load(SCRATCH_OLD / "outputs/counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_ens_v = 0.55 * v14_lgb_v + 0.45 * v14_cb_v

    v15_v = np.load(ASSETS / "cplg_v15_cpu/val_v15_lgb_qsm.npy").astype(np.float64)
    v15_t = np.load(ASSETS / "cplg_v15_cpu/test_v15_lgb_qsm.npy").astype(np.float64)
    lg_v = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy", mmap_mode="r")
    has_ff = lg_v[:, 44] > 0.5
    has_fh = lg_v[:, 45] > 0.5
    any_fut = has_ff | has_fh

    # Also check CLEAN75 vs thLk25!
    h_te_i = np.load(NN / "test/history__item_id.npy")
    c_va_i = np.load(NN / "val/item_id.npy")
    in_th = np.isin(c_va_i, np.unique(h_te_i[h_te_i > 0]))
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    print(f"[CORRELATIONS on active rows (n={any_fut.sum():,})]")
    print(f"  corr(v15, wcp0)    = {np.corrcoef(v15_v[any_fut], wcp0_v[any_fut])[0,1]:.4f}")
    print(f"  corr(v15, v14_ens) = {np.corrcoef(v15_v[any_fut], v14_ens_v[any_fut])[0,1]:.4f}")
    print(f"  corr(v15, v13_bp2) = {np.corrcoef(v15_v[any_fut], v13_v[any_fut])[0,1]:.4f}")
    print(f"  parity: std_v={v15_v.std():.4f} std_t={v15_t.std():.4f} (par={100*v15_t.std()/max(v15_v.std(),1e-8):.1f}%)\n")

    def report(name: str, sc: np.ndarray, ref_nd: np.ndarray | None = None):
        nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, vy, vm, all_v))
        ql = float(qsm_loss_np(sc, vy, vm, late_v))
        qc = float(qsm_loss_np(sc, vy, vm, cln_f))
        h1 = hit_at_1(vy, sc, vm, all_v)
        dstr = ""
        if ref_nd is not None:
            dm, se = paired(nd - ref_nd, cluster=cl)
            dstr = f" | dALL={dm:+.5f}±{se:.5f} ({dm/max(se,1e-9):+.1f}s)"
        print(f"  {name:34s} | ALL={nd.mean():.5f} CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} | Q={q:.5f} Ql={ql:.5f} Qc={qc:.5f} H1={h1:.5f}{dstr}", flush=True)
        return nd

    nd_nocp = report("Gen10_S2 NO-CP (base)", nocp_v)
    nd_s2 = report("Gen10_S2 w/ orig wcp0+v13", s2_v, nd_nocp)

    # Optimal scalar scale check on NO-CP for each CP family individually & combined!
    for nm, dv in [
        ("NO-CP + v14_ens (a=1.0)", v14_ens_v),
        ("NO-CP + v15_lgb_qsm (a=1.0)", v15_v),
        ("NO-CP + v15_lgb_qsm (a=0.8)", 0.8 * v15_v),
        ("NO-CP + v15_lgb_qsm (a=1.2)", 1.2 * v15_v),
        ("NO-CP + 0.5*v14 + 0.5*v15", 0.50 * v14_ens_v + 0.50 * v15_v),
        ("NO-CP + 0.45*v14 + 0.65*v15", 0.45 * v14_ens_v + 0.65 * v15_v),
        ("NO-CP + 0.55*v14 + 0.55*v15", 0.55 * v14_ens_v + 0.55 * v15_v),
    ]:
        report(nm, nocp_v + dv, nd_s2)

    # Also test adding v15 directly ON TOP OF s2_v (replacing wcp_v with clean blend!)
    # AND test adding crude rand_gbdt_s1 alongside!
    rg_v = fc(np.load(SCRATCH_OLD / "outputs/rand_gbdt_s1/val_xgb_full_20M.npy").astype(np.float64), vm)
    best_cp = 0.55 * v14_ens_v + 0.55 * v15_v
    report("S2(NO-CP) + 0.55*v14 + 0.55*v15 + 0.04*rg", fc(nocp_v + best_cp, vm) + 0.04 * rg_v, nd_s2)


if __name__ == "__main__":
    main()
