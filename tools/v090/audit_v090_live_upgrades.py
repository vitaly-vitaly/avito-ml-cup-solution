#!/usr/bin/env python3
"""Fast (<30s) surgical audit of high-conviction zero-val-overfit levers strictly ABOVE LIVE (0.40386078):
  1. New 583.6M `h_hi_ratio` (`log((et>=2 + 1)/(all + 5))`) — discovered at w=-0.2919 in God-Teacher!
  2. New `v090_itemeb10` + `v090_usereb6` (strong Gen-11 teacher + exact 2D delta_end deconfounded!)
  3. Feed-size conditional Poplight boost (`M < 50`, Hivaze Pick 1 +0.00032 Public LB!)
  4. `same_user_repeat_neg_mask` (`ord > 1` vs `ord == 1` CTR audit on val & test!)
  5. `S1_Omega_LambdaRank` Direct-NDCG tree ensemble strictly ABOVE LIVE (EARLY->LATE FWD!)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    print(f"[LIVE REF] ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} M<50={nd0[m_v<50].mean():.5f} M>160={nd0[m_v>160].mean():.5f} | Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    # Softmax residual
    Kv = np.add.reduceat(y_v, st_v)
    mx = np.repeat(np.maximum.reduceat(live_v, st_v), m_v)
    ex = np.exp(np.clip(live_v - mx, -50.0, 0.0))
    pv = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    res = (y_v / np.repeat(np.maximum(Kv, 1.0), m_v)) - pv

    def check_1d(name: str, xv: np.ndarray, xt: np.ndarray | None = None, bounds=(-0.3, 0.3)):
        xc = fc(np.nan_to_num(xv.astype(np.float64)), m_v)
        sd = max(float(xc.std()), 1e-8)
        g = np.add.reduceat(res * (xc / sd), st_v)
        za = float(g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12))
        zl = float(g[late_v].mean() / (g[late_v].std() / np.sqrt(late_v.sum()) + 1e-12))
        a = float(minimize_scalar(lambda al: qsm_loss_np(live_v + al * (xc / sd), y_v, m_v, early_v), bounds=bounds, method="bounded").x)
        sc1 = live_v + a * (xc / sd)
        nd1 = ndcg_by_group(y_v, sc1, m_v, (None,))["ndcg"]
        dq = float(qsm_loss_np(sc1, y_v, m_v, all_v)) - q0
        dql = float(qsm_loss_np(sc1, y_v, m_v, late_v)) - ql0
        par = ""
        if xt is not None:
            xtc = fc(np.nan_to_num(xt.astype(np.float64)), m_t)
            par = f" | par={100*xtc.std()/sd:5.1f}%"
        print(f"  {name:34s} | zA={za:+5.2f}σ zL={zl:+5.2f}σ | a*={a:+.3f} dALL={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late_v].mean()-nd0[late_v].mean():+.5f} dQ={dq:+.5f} dQl={dql:+.5f}{par}", flush=True)

    # 1. Check 583.6M train history high-intent ratio (discovered w=-0.2919 in God-Teacher!)
    print("\n=== 1. 583.6M TRAIN HISTORY HIGH-INTENT RATIO & v090_itemeb10 / usereb6 ===", flush=True)
    # Build fast val/test h_all & h_hi directly from train history (takes ~5s!)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    vt_u = np.unique(np.concatenate([iid_v, iid_t]))
    n_u = len(vt_u)
    h_all = np.zeros(n_u, dtype=np.float32); h_hi = np.zeros(n_u, dtype=np.float32)
    h_et1 = np.zeros(n_u, dtype=np.float32)
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    for i0 in range(0, len(hi_mm), 40_000_000):
        i1 = min(len(hi_mm), i0 + 40_000_000)
        arr = np.asarray(hi_mm[i0:i1], dtype=np.int64)
        ix = np.searchsorted(vt_u, arr)
        ok = (ix < n_u)
        ok[ok] = (vt_u[ix[ok]] == arr[ok])
        if ok.any():
            hi = ix[ok]; et = np.asarray(het_mm[i0:i1], dtype=np.int8)[ok]
            np.add.at(h_all, hi, 1.0)
            np.add.at(h_hi, hi[et >= 2], 1.0)
            np.add.at(h_et1, hi[et == 1], 1.0)
    iv = np.searchsorted(vt_u, iid_v); it = np.searchsorted(vt_u, iid_t)
    h_hi_rat_v = np.log((h_hi[iv] + 1.0) / (h_all[iv] + 5.0))
    h_hi_rat_t = np.log((h_hi[it] + 1.0) / (h_all[it] + 5.0))
    h_et1_log_v = np.log1p(h_et1[iv]); h_et1_log_t = np.log1p(h_et1[it])
    h_hi_log_v = np.log1p(h_hi[iv]); h_hi_log_t = np.log1p(h_hi[it])
    check_1d("583M_h_hi_ratio (et>=2 / all)", h_hi_rat_v, h_hi_rat_t)
    check_1d("583M_log1p_et1 (clicks only)", h_et1_log_v, h_et1_log_t)
    check_1d("583M_log1p_et>=2 (contacts/favs)", h_hi_log_v, h_hi_log_t)
    check_1d("583M_h_hi_ratio (FRESH only!)", np.where(fr_v, h_hi_rat_v, 0.0), np.where(fr_t, h_hi_rat_t, 0.0))

    eb_v = np.load(ROOT / "runs/v090/eb/val_v090_itemeb10.npy")
    eb_t = np.load(ROOT / "runs/v090/eb/test_v090_itemeb10.npy")
    check_1d("v090_eb_z_all (col 4)", eb_v[:, 4], eb_t[:, 4])
    check_1d("v090_eb_all_p3 (col 1)", eb_v[:, 1], eb_t[:, 1])

    # 2. Check Feed-Size Conditional Poplight Boost (M < 50 vs M >= 50)
    print("\n=== 2. FEED-SIZE CONDITIONAL POPLIGHT BOOST (M < 50, Hivaze Pick 1!) ===", flush=True)
    # Build clean poplight ensemble from LIVE's best poplight models
    pop_paths = [
        (OUT80 / "gpu_outputs/ftreg_gold6/ftreg_gold6_ni2_pop/val_ft_scores.npy", OUT80 / "gpu_outputs/ftreg_gold6/ftreg_gold6_ni2_pop/test_ft_fullval_scores.npy"),
        (OUT80 / "gpu_outputs/ftreg_gold6/ftreg_gold6_ni2_v512_pop/val_ft_scores.npy", OUT80 / "gpu_outputs/ftreg_gold6/ftreg_gold6_ni2_v512_pop/test_ft_fullval_scores.npy"),
        (Path("/data/avito_v045/FT_MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_ft_scores.npy"), Path("/data/avito_v045/FT_MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_ft_scores.npy")),
        (Path("/data/avito_v045/FT_MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_ft_scores.npy"), Path("/data/avito_v045/FT_MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_ft_scores.npy")),
    ]
    pv_acc = np.zeros_like(live_v); pt_acc = np.zeros_like(live_t); n_pop = 0
    for vp, tp in pop_paths:
        if vp.exists() and tp.exists():
            vv = fc(np.load(vp).astype(np.float64), m_v)
            vt = fc(np.load(tp).astype(np.float64), m_t)
            pv_acc += vv / max(vv.std(), 1e-6); pt_acc += vt / max(vt.std(), 1e-6); n_pop += 1
    if n_pop > 0:
        pv_acc /= n_pop; pt_acc /= n_pop
        pop_diff_v = pv_acc * live_v.std() - live_v
        pop_diff_t = pt_acc * live_t.std() - live_t
        m50_v = np.repeat(m_v < 50, m_v); m50_t = np.repeat(m_t < 50, m_t)
        check_1d("Poplight_diff on M<50 ONLY", np.where(m50_v, pop_diff_v, 0.0), np.where(m50_t, pop_diff_t, 0.0))
        check_1d("Poplight_diff on ALL", pop_diff_v, pop_diff_t)

    # 3. Direct-NDCG LambdaRank Ensemble strictly ABOVE LIVE!
    print("\n=== 3. DIRECT-NDCG LAMBDARANK STAGE-1 ENSEMBLE ABOVE LIVE ===", flush=True)
    lam_dir = OUT80 / "s1_omega_lambdarank"
    lam_names = [
        "S1_XGB_RankNDCG_d7_Full243k", "S1_XGB_RankNDCG_PureHard", "S1_XGB_RankNDCG_d6_Top10",
        "S1_LGB_LambdaNDCG_PureHard", "S1_LGB_LambdaNDCG_ET_Full243k", "S1_XGB_RankNDCG_TruePop243k",
    ]
    lv_acc = np.zeros_like(live_v); lt_acc = np.zeros_like(live_t); n_l = 0
    for nm in lam_names:
        vp = lam_dir / f"val_{nm}.npy"; tp = lam_dir / f"test_{nm}.npy"
        if vp.exists() and tp.exists():
            vv = fc(np.load(vp).astype(np.float64), m_v); vt = fc(np.load(tp).astype(np.float64), m_t)
            lv_acc += vv / max(vv.std(), 1e-6); lt_acc += vt / max(vt.std(), 1e-6); n_l += 1
    if n_l > 0:
        lv_acc /= n_l; lt_acc /= n_l
        check_1d("S1_LambdaRank_6ens (ALL)", lv_acc, lt_acc, bounds=(-0.1, 0.25))
        # Also test direct fixed blend weights 0.02, 0.04, 0.06, 0.08!
        for w in (0.02, 0.04, 0.06, 0.08):
            sc = (1.0 - w) * live_v + w * (lv_acc * live_v.std())
            nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            print(f"    w={w:.2f}: dALL={nd.mean()-nd0.mean():+.5f} dLA={nd[late_v].mean()-nd0[late_v].mean():+.5f} dM160={nd[m_v>160].mean()-nd0[m_v>160].mean():+.5f} dQ={qsm_loss_np(sc,y_v,m_v,all_v)-q0:+.5f} dQl={qsm_loss_np(sc,y_v,m_v,late_v)-ql0:+.5f}", flush=True)

    # 4. Audit same_user_repeat_neg_mask (`ord == 1` vs `ord > 1` on val!)
    print("\n=== 4. SAME-USER REPEAT NEG_MASK AUDIT (ord == 1 vs ord > 1) ===", flush=True)
    neg_v = plateau_ld("A_neg_v") > 0.5
    neg_t = plateau_ld("A_neg_t") > 0.5
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    f_of_r = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    # Count how many earlier feeds the same user had with the same item in val!
    # Check CTR of neg_v overall vs live_v expected prob
    print(f"  val neg_v rows={int(neg_v.sum()):,} | y=1: {int(y_v[neg_v].sum())}/{int(neg_v.sum())} ({100*y_v[neg_v].mean():.2f}%) | test neg_t rows={int(neg_t.sum()):,}", flush=True)
    # Check ord_in_user_item on val
    ord_r = np.lexsort((ts_v[f_of_r], iid_v, uid_v[f_of_r]))
    u_r = uid_v[f_of_r][ord_r]; i_r = iid_v[ord_r]
    same_ui = np.r_[False, (u_r[1:] == u_r[:-1]) & (i_r[1:] == i_r[:-1]) & (u_r[1:] > 0)]
    # Compute occurrence index 0, 1, 2...
    occ = np.zeros(len(ord_r), dtype=np.int32)
    cur = 0
    for k in range(len(ord_r)):
        cur = (cur + 1) if same_ui[k] else 0
        occ[k] = cur
    occ_orig = np.empty_like(occ); occ_orig[ord_r] = occ
    for o in (0, 1, 2):
        mk = neg_v & (occ_orig == o if o < 2 else occ_orig >= 2)
        if mk.any():
            print(f"    val neg_v occ={o}{'+' if o==2 else ''}: rows={int(mk.sum()):4d} | y=1: {int(y_v[mk].sum()):3d} ({100*y_v[mk].mean():.2f}%) | mean_p_live={100*pv[mk].mean():.2f}%", flush=True)

    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
