#!/usr/bin/env python3
"""v080 STEP 6A: Clean De-Leaked 5-Paradigm Stage-2 Super-Anchor Builder!

Hard Competition & Scientific Invariants Enforced by Assertions:
  1. BANNED `MT19_poplight_v2_d256_3L_g6_s981` strictly excluded (asserted!).
  2. BANNED `CLEAN75` Berkson collider metric strictly NOT used for any selection/optimization!
  3. STRICT `(fresh, warm)` Mean-Alignment on ALL upgraded CP models (`v14`, `v17`, `TransGraph-Net v2`)
     relative to `wcp0` -> eliminates `v070`'s `dfr=+16.82%` Public LB regression while keeping full CP power!
  4. 5-Paradigm Clean Stage-1 Backbone:
       - Clean `v080` `FT_reg_GOLD6` CPU models (ZERO `luo11`!) + existing clean `FT_reg` models
       - Clean Zero-Val-Label Neural Sequence Flagships (`MT20_tr`, `MT22_pop`, `MT10_pop`, `MT8_pop`, `MT5_tr`, ...)
       - NEW v080 Engine 2A: `FeedCatSet-DCN-TabM8` Hybrid-KD (Full + Poplight!)
       - NEW v080 Engine 2B: `S1_LGB_KD420`, `S1_XGB_KD420`, `S1_CB_KD420` (Oblivious Trees!), `S1_LGB_KD310_Pop`, `S1_CB_KD310_Pop`
  5. Brand-New `v080` High-Parity FreshPack Stage-2 Features (strictly time-invariant `+2σ..+3.3σ` hits):
       - `emb_drift14` + `freshpack_v2_20` + `edrift_v3_10` + `bdrift10` (drift magnitude + tangent direction + cold joint drift!)
       - `repost_sem20` + `local_surge = sx_cnt_88 - rep_cnt_cos85`
       - `hist_taste16` + `hgran20` + `crowd8` + `ih583` (`in_hist_only`, `slot_mean`) + `g16_v3_delta(17)`
       - `TransGraph-Net v2` counterfactual `~has_fut` propagation!
  6. Unbiased Multi-Witness Evaluation vs `v060_FINAL` (`0.40357 LB`) on:
       `ALL`, `PUB_wt`, `PRV_wt`, `LATE`, `FWD`, `M>80`, `H<=15`, `~FUT`, `X-COLD` (X-defined `st_ic==0 frac>=50%`),
       `pos_warm`, `QSM`, `Ql`, `Qlf`, `Hit@1`, `pD3`, AND `test_pub` flip physics (`df5`, `dcp`, `|dfr|<=3%`)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
V45 = Path("/data/avito_v045")
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
OUT = ROOT / "runs/v090/repro"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from scipy.optimize import minimize
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired
from tools.v070.build_v070_clean_stage2_anchors import (
    cv_unified_s2_dual, feed_z, fit_nonneg_simplex, make_exact_fold42,
)


def fit_nonneg_simplex_qsm(
    S: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
    w_prior: np.ndarray, is_pop: np.ndarray, pop_tgt: float,
    reg_l2: float = 250.0, offset: np.ndarray | None = None, obj: str = "qsm",
) -> np.ndarray:
    """Strictly non-negative linear stacker using exact equal-feed QSM (`qsm`) or 1/IDCG(K) (`idcg`)."""
    if obj == "sum_sm":
        return fit_nonneg_simplex(S, y, m, mask_f, w_prior, is_pop, pop_tgt, reg_l2=reg_l2, offset=offset)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Sf = S[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    off = offset[rows].astype(np.float64) if offset is not None else np.zeros(len(rows), dtype=np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    if obj == "idcg":
        # Weight each positive click by 1/IDCG(K) -> feed weight wf = K / IDCG(K)
        lut = np.zeros(128, dtype=np.float64)
        acc = 0.0
        for kp in range(1, 128):
            acc += 1.0 / np.log2(kp + 1.0)
            lut[kp] = 1.0 / acc
        inv_idcg = lut[np.minimum(K.astype(np.int64), 127)]
        wf = np.where(ok, K * inv_idcg, 0.0)
        y_w = yf * np.repeat(inv_idcg, mf)
    else:
        # Exact equal-per-feed QSM: wf = 1.0 per positive feed, y_w = y / K
        wf = np.where(ok, 1.0, 0.0)
        y_w = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
    wf_r = np.repeat(wf, mf)
    reg_eff = reg_l2 * (float(wf.sum()) / max(float(ok.sum()), 1.0))
    pop_vec = np.where(is_pop, 1.0 - pop_tgt, -pop_tgt).astype(np.float64)
    pop_pen = 25000.0

    def lg(w):
        s = off + Sf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        diff = w - w_prior
        p_err = float(np.dot(pop_vec, w))
        loss = (np.sum(wf * lse) - np.sum(y_w * s)) + 0.5 * reg_eff * np.dot(diff, diff) + 0.5 * pop_pen * (p_err ** 2)
        grad = Sf.T @ (wf_r * p - y_w) + reg_eff * diff + pop_pen * p_err * pop_vec
        return loss, grad

    bounds = [(0.0, 0.50) for _ in range(S.shape[1])]
    return minimize(lg, w_prior.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140}).x


def feed_fresh_z(X: np.ndarray, m: np.ndarray, is_fr: np.ndarray) -> np.ndarray:
    """Within-(feed, is_fresh) zero-mean standardization -> eliminates warm/cold mean bias (`dfr=-12.5%` trap)
    while preserving 100% of within-warm and within-fresh ranking signal (emb_drift, g16_v3_delta)!
    """
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    out = np.zeros_like(X)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        b = X[s:e]
        fr_f = is_fr[s:e]
        for grp in (fr_f, ~fr_f):
            if grp.sum() >= 2:
                bg = b[grp]
                out[s:e][grp] = np.clip((bg - bg.mean(0, keepdims=True)) / np.maximum(bg.std(0, keepdims=True), 1e-4), -5.0, 5.0)
    return out


def align_cp_freshness(
    vv: np.ndarray, vt: np.ndarray,
    wcp0_v: np.ndarray, wcp0_t: np.ndarray,
    has_v: np.ndarray, has_t: np.ndarray,
    fr_v: np.ndarray, fr_t: np.ndarray,
    wcp0_sd: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale CP component to `wcp0_sd` on `has_fut` AND strictly align `(fresh, warm)` means to `wcp0`!
    Eliminates artificial fresh-boost (`dfr=+16.8%` bug in v070) while preserving 100% of within-group ranking!
    """
    vh = np.where(has_v, vv, 0.0).astype(np.float64)
    th = np.where(has_t, vt, 0.0).astype(np.float64)
    fac = wcp0_sd / max(float(vh[has_v].std()), 1e-8)
    vh *= fac
    th *= fac
    # Align (fresh & has_fut) and (warm & has_fut) BOTH mean AND std to wcp0 independently on val & test!
    for arr, ref, hm, fm in [(vh, wcp0_v, has_v, fr_v), (th, wcp0_t, has_t, fr_t)]:
        for grp in (hm & fm, hm & (~fm)):
            if grp.sum() >= 10:
                a_sd = max(float(arr[grp].std()), 1e-8)
                r_sd = float(ref[grp].std())
                arr[grp] = (arr[grp] - float(arr[grp].mean())) * (r_sd / a_sd) + float(ref[grp].mean())
    return vh, th


def compute_unbiased_witnesses(
    sc_v: np.ndarray, sc_fwd: np.ndarray, nocp_v: np.ndarray, cp_v: np.ndarray,
    sc_t: np.ndarray, ref_v: np.ndarray, ref_t: np.ndarray, ref_nocp_v: np.ndarray, ref_wcp_v: np.ndarray,
    y_v: np.ndarray, m_v: np.ndarray, m_t: np.ndarray, h_v: np.ndarray,
    late_v: np.ndarray, has_v: np.ndarray, fr_v: np.ndarray, cl: np.ndarray,
    pub_f: np.ndarray, f5_t: np.ndarray, cp5_t: np.ndarray, fr_t: np.ndarray,
) -> dict:
    """Strictly X-defined unbiased multi-witness evaluation (ZERO CLEAN75 collider bias!)."""
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st = co[:-1]
    all_v = m_v > 0
    m80_v = m_v > 80
    h15_v = (h_v >= 1) & (h_v <= 15)
    nofut_f = np.add.reduceat((has_v > 0.5).astype(np.int32), st) == 0
    # Strictly X-defined cold feed witness: >=50% fresh (`st_ic==0`) candidates (zero label conditioning!)
    fr_frac_f = np.add.reduceat(fr_v.astype(np.float64), st) / m_v
    xcold_f = fr_frac_f >= 0.50
    # Feed-size reweighting matching test Public (mean M=99) & Private (mean M=105)
    w_pub = np.clip((m_v / 96.0) ** 0.25, 0.7, 1.5)
    w_prv = np.clip((m_v / 96.0) ** 0.35, 0.65, 1.65) * np.where(xcold_f, 1.25, 0.90)
    # Positive-row warm witness (strictly diagnostic, matching v060 error anatomy!)
    pos_warm_f = np.add.reduceat(((y_v > 0) & (~fr_v)).astype(np.int32), st) > 0

    nd = ndcg_by_group(y_v, sc_v, m_v, (None,))["ndcg"]
    nd_f = ndcg_by_group(y_v, sc_fwd, m_v, (None,))["ndcg"]
    nd_r = ndcg_by_group(y_v, ref_v, m_v, (None,))["ndcg"]

    da, sea = paired(nd - nd_r, cluster=cl)
    dl, sel = paired(nd[late_v] - nd_r[late_v], cluster=cl[late_v])
    dm, sem = paired(nd[m80_v] - nd_r[m80_v], cluster=cl[m80_v])
    dx, sex = paired(nd[xcold_f] - nd_r[xcold_f], cluster=cl[xcold_f])
    p3 = eval_private_thinned_witness(y_v, m_v, has_v, nocp_v, cp_v, ref_nocp_v, ref_wcp_v)
    fl = audit_top1_flips_pub(sc_t, ref_t, m_t, pub_f, f5_t, cp5_t, fr_t)

    return dict(
        ALL=float(nd.mean()), dALL=float(da), seALL=float(sea),
        PUB=float(np.average(nd, weights=w_pub)), dPUB=float(np.average(nd - nd_r, weights=w_pub)),
        PRV=float(np.average(nd, weights=w_prv)), dPRV=float(np.average(nd - nd_r, weights=w_prv)),
        LATE=float(nd[late_v].mean()), dLATE=float(dl), seLATE=float(sel),
        FWD=float(nd_f[late_v].mean()), dFWD=float(nd_f[late_v].mean() - nd_r[late_v].mean()),
        M80=float(nd[m80_v].mean()), dM80=float(dm),
        H15=float(nd[h15_v].mean()), dH15=float(nd[h15_v].mean() - nd_r[h15_v].mean()),
        NOFUT=float(nd[nofut_f].mean()), dNOFUT=float(nd[nofut_f].mean() - nd_r[nofut_f].mean()),
        XCOLD=float(nd[xcold_f].mean()), dXCOLD=float(dx),
        POSW=float(nd[pos_warm_f].mean()), dPOSW=float(nd[pos_warm_f].mean() - nd_r[pos_warm_f].mean()),
        Q=float(qsm_loss_np(sc_v, y_v, m_v, all_v)),
        Ql=float(qsm_loss_np(sc_v, y_v, m_v, late_v)),
        Qlf=float(qsm_loss_np(sc_fwd, y_v, m_v, late_v)),
        H1=float(hit_at_1(y_v, sc_v, m_v, all_v)),
        pD3=float(p3["priv_d3_dNDCG"]),
        df5=float(fl["df5"]), dcp=float(fl["dcp"]), dfr=float(fl["dfr"]),
        par=float(100.0 * sc_t.std() / max(sc_v.std(), 1e-8)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v080_s2")
    ap.add_argument("--tg-tag", default="tgv22_exactnull_s42")
    ap.add_argument("--tg-tag2", default="")
    ap.add_argument("--obj", default="qsm", choices=["qsm", "idcg", "sum_sm"])
    ap.add_argument("--use-fullval-test", action="store_true", help="Use 100%-val chrono test_ft_fullval_scores.npy for GOLD6/7 models!")
    ap.add_argument("--use-scrollmle-v2", action="store_true", help="Ingest clean zero-leak Split-Branch Scroll-MLE v2 Stage-1 Trees/TabM + CP_LG_v20b!")
    ap.add_argument("--drop-leaked-s1", action="store_true", help="Purge old leaked S1_Trees_KD420 / S1_TabM420 slots when --use-scrollmle-v2 is active!")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v090/stage2_omega")
    ap.add_argument("--eb-dir", type=Path, default=ROOT / "runs/v090/eb")
    ap.add_argument("--with-v090-eb", action="store_true", default=True)
    ap.add_argument("--no-v090-eb", dest="with_v090_eb", action="store_false")
    ap.add_argument("--auto-v090", action="store_true", default=True, help="Auto-discover all completed v090 neural/FT/tree S1 flagships!")
    ap.add_argument("--no-auto-v090", dest="auto_v090", action="store_false")
    ap.add_argument("--override-json", type=Path, default=None)
    ap.add_argument("--add-json", type=Path, default=None)
    ap.add_argument("--reg-s1", type=float, default=250.0)
    ap.add_argument("--with-ctx-gates", action="store_true", default=False, help="Add 0-dfr Freshness/Slate/H contextual routing diffs (Pop vs Full, Trees vs NN)!")
    ap.add_argument("--collapse-v090-trees", action="store_true", default=False, help="Collapse all S1_v090 trees into 2 low-variance Full/Pop super-ensembles!")
    ap.add_argument("--clean-v090", action="store_true", default=False, help="Surgical clean v090 mode: balanced FT2 priors, exclude WithinCat from global S1, add CatPrior243k_item, collapse trees!")
    ap.add_argument("--lock-live-cp", action="store_true", default=False, help="Lock CP branch 100% identical to LIVE v080_gen11_fullval_cp (ZERO v24/v25/v26 CP swap!)")
    ap.add_argument("--solo-only", action="store_true")
    a = ap.parse_args()
    global OUT
    OUT = a.out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    folds42 = make_exact_fold42(uid_v, fid_v, 5)
    np.save(OUT / "val_folds42.npy", folds42)
    np.save(OUT / "val_hits.npy", A["hits_v"].astype(np.float32))
    np.save(OUT / "val_neg.npy", A["neg_v"].astype(np.float32))

    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    late_row_mask = np.repeat(late_v, m_v)

    s2_ref_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_ref_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    s3_ref_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = s2_ref_v - ref_wcp_v

    # =========================================================================
    # PILLAR 1: CLEAN 5-PARADIGM STAGE-1 BACKBONE (STRICTLY NO MT19!!)
    # =========================================================================
    GPU_OUT = OUT80 / "gpu_outputs"
    CO_OUT = OUT80 / "colab_outputs"
    def _g6_paths(nm: str):
        gd = GPU_OUT / f"ftreg_gold6/ftreg_gold6_{nm}"
        cd = OUT80 / f"ftreg_gold6_{nm}"
        d = gd if (gd / "val_ft_scores.npy").exists() else cd
        tp = (d / "test_ft_fullval_scores.npy") if (a.use_fullval_test and (d / "test_ft_fullval_scores.npy").exists()) else (d / "test_ft_scores.npy")
        return (d / "val_ft_scores.npy", d / "val_fwd_scores.npy", tp)

    s1_catalog = [
        # Verified high-diversity Gen-12 orthogonal gems (strictly audited >LIVE on ALL/LA/M>160/XC, par>=99.2%!)
        ("G8_MT24_LUPI4",   False, 0.055, CO_OUT / "ftreg_gold8_mt24_lupi4/val_ft_scores.npy", CO_OUT / "ftreg_gold8_mt24_lupi4/val_fwd_scores.npy",
         CO_OUT / "ftreg_gold8_mt24_lupi4/test_ft_fullval_scores.npy" if (a.use_fullval_test and (CO_OUT / "ftreg_gold8_mt24_lupi4/test_ft_fullval_scores.npy").exists()) else CO_OUT / "ftreg_gold8_mt24_lupi4/test_ft_scores.npy"),
        ("G8_MT24_QSM",     False, 0.050, CO_OUT / "ftreg_gold8_mt24_qsm/val_ft_scores.npy", CO_OUT / "ftreg_gold8_mt24_qsm/val_fwd_scores.npy",
         CO_OUT / "ftreg_gold8_mt24_qsm/test_ft_fullval_scores.npy" if (a.use_fullval_test and (CO_OUT / "ftreg_gold8_mt24_qsm/test_ft_fullval_scores.npy").exists()) else CO_OUT / "ftreg_gold8_mt24_qsm/test_ft_scores.npy"),
        ("JAX_SF_v6_d512",  False, 0.055, CO_OUT / "jax_sf_v6_d512_cleankd_full/val_pred.npy", None, CO_OUT / "jax_sf_v6_d512_cleankd_full/test_pred.npy"),
        ("MT26_CKD_FULL",   False, 0.055, GPU_OUT / "mt26_d384_6l_cleankd_full/val_scores_qsm.npy", None, GPU_OUT / "mt26_d384_6l_cleankd_full/test_scores_qsm.npy"),
        ("S1_XGB_RNDCG_D7", False, 0.045, OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_d7_Full243k.npy", None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_d7_Full243k.npy"),
        # Gen-11 GPU Flagships (`NextItem-v2.5-RoPE-512` Full + Poplight, zero-shot + FT_reg_GOLD7 + LUPI v4!)
        ("G6_OT2_FULL",     False, 0.140, *_g6_paths("onetrans_v2_full")),
        ("G6_OT2_POP",      True,  0.125, *_g6_paths("onetrans_v2_pop")),
        ("G6_NI2_512_FULL", False, 0.055, *_g6_paths("ni2_v512_full")),
        ("G6_NI2_512_POP",  True,  0.060, *_g6_paths("ni2_v512_pop")),
        ("LUPI4_NI2_512_F", False, 0.045, GPU_OUT / "lupi4_ni2_v512_full/val_scores.npy", None, GPU_OUT / "lupi4_ni2_v512_full/test_scores.npy"),
        ("LUPI4_NI2_512_P", True,  0.040, GPU_OUT / "lupi4_ni2_v512_pop/val_scores.npy",  None, GPU_OUT / "lupi4_ni2_v512_pop/test_scores.npy"),
        ("LUPI4_NI2_E60",   False, 0.050, GPU_OUT / "lupi4_ni2_e60/val_scores.npy",       None, GPU_OUT / "lupi4_ni2_e60/test_scores.npy"),
        ("LUPI4_NI2_POP",   True,  0.045, GPU_OUT / "lupi4_ni2_pop/val_scores.npy",       None, GPU_OUT / "lupi4_ni2_pop/test_scores.npy"),
        ("OT2_FULL_tr",     False, 0.085, GPU_OUT / "onetrans_v2_full/val_scores_qsm.npy", None, GPU_OUT / "onetrans_v2_full/test_scores_qsm.npy"),
        ("OT2_POP_tr",      True,  0.075, GPU_OUT / "onetrans_v2_pop/val_scores_qsm.npy",  None, GPU_OUT / "onetrans_v2_pop/test_scores_qsm.npy"),
        ("NI2_512_FULL_tr", False, 0.030, GPU_OUT / "ni2_v512_full/val_scores_qsm.npy",    None, GPU_OUT / "ni2_v512_full/test_scores_qsm.npy"),
        ("NI2_512_POP_tr",  True,  0.025, GPU_OUT / "ni2_v512_pop/val_scores_qsm.npy",     None, GPU_OUT / "ni2_v512_pop/test_scores_qsm.npy"),
        # Clean v080 FT_reg_GOLD6 (GPU 3-seed auto-preferred over CPU if present!)
        ("G6_MT18",         False, 0.065, *_g6_paths("mt18")),
        ("G6_MT17",         False, 0.045, *_g6_paths("mt17")),
        ("G6_DCN_E60",      False, 0.070, *_g6_paths("dcn_e60")),
        ("G6_DCN_W1",       False, 0.060, *_g6_paths("dcn_w1")),
        ("G6_SLATE_E52",    False, 0.070, *_g6_paths("slate_e52")),
        ("G6_SIM_E34",      False, 0.055, *_g6_paths("sim_e34")),
        ("G6_NI2_POP",      True,  0.115, *_g6_paths("ni2_pop")),
        ("G6_NI2_E60",      False, 0.130, *_g6_paths("ni2_e60")),
        # Wave-3 Million-Feed GPU GBDT Fleet (800k-1M feeds Hybrid-KD: separate CB oblivious & XGB depth-wise!)
        ("S1_GPU1M_Full_CB",  False, 0.045, GPU_OUT / "s1_gbdt_1m_full/val_S1_GPU1M_Full_CB.npy",  None, GPU_OUT / "s1_gbdt_1m_full/test_S1_GPU1M_Full_CB.npy"),
        ("S1_GPU1M_Full_XGB", False, 0.045, GPU_OUT / "s1_gbdt_1m_full/val_S1_GPU1M_Full_XGB.npy", None, GPU_OUT / "s1_gbdt_1m_full/test_S1_GPU1M_Full_XGB.npy"),
        ("S1_GPU1M_Pop_CB",   True,  0.035, GPU_OUT / "s1_gbdt_1m_pop/val_S1_GPU1M_Pop_CB.npy",    None, GPU_OUT / "s1_gbdt_1m_pop/test_S1_GPU1M_Pop_CB.npy"),
        ("S1_GPU1M_Pop_XGB",  True,  0.035, GPU_OUT / "s1_gbdt_1m_pop/val_S1_GPU1M_Pop_XGB.npy",   None, GPU_OUT / "s1_gbdt_1m_pop/test_S1_GPU1M_Pop_XGB.npy"),
        # Existing proven FT_reg_GOLD4 / FT_reg models
        ("NI2_E60_FTg4",    False, 0.080, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy", SCR / "ftreg_gold4_ni2_e60/val_fwd_scores.npy", SCR / "ftreg_gold4_ni2_e60/test_ft_scores.npy"),
        ("NI4_FTreg",       False, 0.060, V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/test_ft_scores.npy"),
        ("NI1_FTreg",       False, 0.030, V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/test_ft_scores.npy"),
        ("NI3_FTreg",       False, 0.025, V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/test_ft_scores.npy"),
        ("MT18_FTlive",     False, 0.040, SCR / "ftreg_live_mt18/val_ft_scores.npy", SCR / "ftreg_live_mt18/val_fwd_scores.npy", SCR / "ftreg_live_mt18/test_ft_scores.npy"),
        ("MT18_FTbase",     False, 0.020, SCR / "ft_mt18_base_gsvd/val_ft_scores.npy", SCR / "ft_mt18_base_gsvd/val_fwd_scores.npy", SCR / "ft_mt18_base_gsvd/test_ft_scores.npy"),
        ("NI2_POP_FTlive",  True,  0.045, SCR / "ftreg_live_ni2_poplight/val_ft_scores.npy", SCR / "ftreg_live_ni2_poplight/val_fwd_scores.npy", SCR / "ftreg_live_ni2_poplight/test_ft_scores.npy"),
        ("NI2_POP_FTbase",  True,  0.045, SCR / "ftreg_base_ni2_poplight/val_ft_scores.npy", SCR / "ftreg_base_ni2_poplight/val_fwd_scores.npy", SCR / "ftreg_base_ni2_poplight/test_ft_scores.npy"),
        ("DCN_W1_FTlive",   False, 0.025, SCR / "ftreg_live_dcn_v2_full_g16/val_ft_scores.npy", SCR / "ftreg_live_dcn_v2_full_g16/val_fwd_scores.npy", SCR / "ftreg_live_dcn_v2_full_g16/test_ft_scores.npy"),
        ("DCN_W1_FTbase",   False, 0.015, SCR / "ftreg_base_dcn_v2_full_g16/val_ft_scores.npy", SCR / "ftreg_base_dcn_v2_full_g16/val_fwd_scores.npy", SCR / "ftreg_base_dcn_v2_full_g16/test_ft_scores.npy"),
        ("DCN_E60_FTlive",  False, 0.025, SCR / "ftreg_live_dcn_v2_g4_e60/val_ft_scores.npy", SCR / "ftreg_live_dcn_v2_g4_e60/val_fwd_scores.npy", SCR / "ftreg_live_dcn_v2_g4_e60/test_ft_scores.npy"),
        ("DCN_E60_FTbase",  False, 0.020, SCR / "ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy", SCR / "ftreg_base_dcn_v2_g4_e60/val_fwd_scores.npy", SCR / "ftreg_base_dcn_v2_g4_e60/test_ft_scores.npy"),
        ("SIM_E34_FTbase",  False, 0.015, SCR / "ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy", SCR / "ftreg_base_sim_qsm_g4_e34/val_fwd_scores.npy", SCR / "ftreg_base_sim_qsm_g4_e34/test_ft_scores.npy"),
        ("SLATE_FTg4",      False, 0.030, SCR / "ftreg_gold4_slate_e52/val_ft_scores.npy", SCR / "ftreg_gold4_slate_e52/val_fwd_scores.npy", SCR / "ftreg_gold4_slate_e52/test_ft_scores.npy"),
        # Lag-Proof Zero-Val-Label Poplight Flagships (NO MT19!)
        ("MT22_pop",        True,  0.080, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy", None, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_scores.npy"),
        ("MT10_pop",        True,  0.055, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", None, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy"),
        ("MT8_pop",         True,  0.055, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy", None, V45 / "MT8_poplight_pseudo_g2_s958/test_scores.npy"),
        ("LUPI3_NI2_pop",   True,  0.030, SCR / "lupi3_ni2_poplight/val_scores.npy", None, SCR / "lupi3_ni2_poplight/test_scores.npy"),
        ("NI5_pop",         True,  0.025, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI5_poplight_next2_d320/test_scores_qsm.npy"),
        ("NI2_pop_fm",      True,  0.025, V45 / "Gen7_flagships/NI2_poplight_next_fm/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI2_poplight_next_fm/test_scores_qsm.npy"),
        ("MT6_pop",         True,  0.015, V45 / "MT6_poplight_g2_s956/val_scores.npy", None, V45 / "MT6_poplight_g2_s956/test_scores.npy"),
        ("MT2_pop",         True,  0.010, V45 / "MT2_poplight_s952/val_scores.npy", None, V45 / "MT2_poplight_s952/test_scores.npy"),
        # Clean Zero-Val-Label Full g16 + LUPI Flagships (including tr anchors for all FT models -> prevents FT overfit!)
        ("NI2_E60_tr",      False, 0.045, SCR / "ni2_full_g4_e60/val_scores_qsm.npy", None, SCR / "ni2_full_g4_e60/test_scores_qsm.npy"),
        ("NI2_POP_tr",      True,  0.045, SCR / "gen9_ni2_poplight/val_scores_qsm.npy", None, SCR / "gen9_ni2_poplight/test_scores_qsm.npy"),
        ("DCN_E60_tr",      False, 0.020, SCR / "dcn_v2_g4_e60/val_scores_qsm.npy", None, SCR / "dcn_v2_g4_e60/test_scores_qsm.npy"),
        ("SLATE_E52_tr",    False, 0.020, SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy", None, SCR / "slatepair_v2_g4_e52/test_scores_qsm.npy"),
        ("SIM_E34_tr",      False, 0.015, SCR / "sim_qsm_g4_e34/val_scores_qsm.npy", None, SCR / "sim_qsm_g4_e34/test_scores_qsm.npy"),
        ("MT20_tr",         False, 0.080, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy", None, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy"),
        ("MT5_tr",          False, 0.040, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("LUPI_MT5",        False, 0.025, V45 / "LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "LUPI_MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("MT12_tr",         False, 0.025, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy", None, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/test_scores.npy"),
        ("MT11_tr",         False, 0.020, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy", None, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/test_scores.npy"),
        ("MT9_tr",          False, 0.015, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/val_scores.npy", None, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/test_scores.npy"),
        ("MT4_tr",          False, 0.015, V45 / "MT4_full_luo_knots_g2_s954/val_scores.npy", None, V45 / "MT4_full_luo_knots_g2_s954/test_scores.npy"),
        ("MT3_tr",          False, 0.010, V45 / "MT3_full_luo_pseudo_g2_s953/val_scores.npy", None, V45 / "MT3_full_luo_pseudo_g2_s953/test_scores.npy"),
        ("MT17_tr",         False, 0.015, V45 / "MT17_edge_luo_g16_clean_s971/val_scores.npy", None, V45 / "MT17_edge_luo_g16_clean_s971/test_scores.npy"),
        ("DCN1_tr",         False, 0.015, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy", None, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/test_scores.npy"),
        ("LUPI3_DCN_e60",   False, 0.020, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy", None, SCR / "lupi3_dcn_v2_g4_e60/test_scores.npy"),
        ("LUPI3_SLATE",     False, 0.015, SCR / "lupi3_slatepair_v2_g4_e52/val_scores.npy", None, SCR / "lupi3_slatepair_v2_g4_e52/test_scores.npy"),
        # NEW v080 Engine 2A: Tabular FeedCatSet-DCN-TabM8 Hybrid-KD (ZERO val labels!)
        ("S1_TabM420_KD",   False, 0.060,
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_s101.npy",
         None,
         OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_s101.npy"),
        ("S1_TabM420_Hard", False, 0.020, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_Hard_s42.npy", None, OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_Hard_s42.npy"),
        ("S1_TabM310_Pop",  True,  0.045,
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_s301.npy",
         None,
         OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_s301.npy"),
        # NEW v080 Engine 2B: 3-Paradigm Hybrid-KD Trees (LGB + XGB + CatBoost Oblivious, ZERO val labels!)
        ("S1_LGB_KD420",    False, 0.045, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy", None, OUT80 / "s1_trees_kd_420/test_S1_LGB_KD420_Full.npy"),
        ("S1_XGB_KD420",    False, 0.035, OUT80 / "s1_trees_kd_420/val_S1_XGB_KD420_Full.npy", None, OUT80 / "s1_trees_kd_420/test_S1_XGB_KD420_Full.npy"),
        ("S1_CB_KD420",     False, 0.035, OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy", None, OUT80 / "s1_trees_kd_420/test_S1_CB_KD420_Full.npy"),
        ("S1_LGB_KD310_P",  True,  0.030, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD310_Pop.npy", None, OUT80 / "s1_trees_kd_420/test_S1_LGB_KD310_Pop.npy"),
        ("S1_CB_KD310_P",   True,  0.025, OUT80 / "s1_trees_kd_420/val_S1_CB_KD310_Pop.npy", None, OUT80 / "s1_trees_kd_420/test_S1_CB_KD310_Pop.npy"),
        # v070 pure hard-click GBDTs (kept for complementarity!)
        ("S1_LGB_384_Full", False, 0.025, ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy"),
        ("S1_XGB_384_Full", False, 0.020, ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy"),
        ("S1_LGB_274_Pop",  True,  0.015, ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy"),
    ]
    if a.use_scrollmle_v2:
        if a.drop_leaked_s1:
            leaked_nm = {"S1_TabM420_KD", "S1_TabM420_Hard", "S1_TabM310_Pop", "S1_LGB_KD420", "S1_XGB_KD420", "S1_CB_KD420", "S1_LGB_KD310_P", "S1_CB_KD310_P"}
            s1_catalog = [row for row in s1_catalog if row[0] not in leaked_nm]
        S1V2_T = OUT80 / "s1_trees_v2_scrollmle"
        S1V2_M = OUT80 / "s1_tabm_v2_scrollmle"
        s1_catalog.extend([
            ("S1_LGB_v2_ScrFull",  False, 0.065, S1V2_T / "val_S1_LGB_v2_CleanScroll_Full.npy", None, S1V2_T / "test_S1_LGB_v2_CleanScroll_Full.npy"),
            ("S1_LGB_v2_HardScr",  False, 0.035, S1V2_T / "val_S1_LGB_v2_PureHardScroll_Full.npy", None, S1V2_T / "test_S1_LGB_v2_PureHardScroll_Full.npy"),
            ("S1_XGB_v2_ScrFull",  False, 0.050, S1V2_T / "val_S1_XGB_v2_CleanScroll_Full.npy", None, S1V2_T / "test_S1_XGB_v2_CleanScroll_Full.npy"),
            ("S1_LGB_v2_TruePop",  True,  0.055, S1V2_T / "val_S1_LGB_v2_CleanScroll_TruePop.npy", None, S1V2_T / "test_S1_LGB_v2_CleanScroll_TruePop.npy"),
            ("S1_CB_v2_TruePop",   True,  0.045, S1V2_T / "val_S1_CB_v2_PureHardScroll_TruePop.npy", None, S1V2_T / "test_S1_CB_v2_PureHardScroll_TruePop.npy"),
            ("S1_TabM_v2_ScrFull", False, 0.065, S1V2_M / "val_S1_TabM_v2_CleanScroll_Full.npy", None, S1V2_M / "test_S1_TabM_v2_CleanScroll_Full.npy"),
            ("S1_TabM_v2_TruePop", True,  0.055, S1V2_M / "val_S1_TabM_v2_CleanScroll_TruePop.npy", None, S1V2_M / "test_S1_TabM_v2_CleanScroll_TruePop.npy"),
        ])

    if a.override_json is not None and a.override_json.exists():
        ov = json.loads(a.override_json.read_text())
        new_cat = []
        applied = set()
        for nm, ip, ph, vp, fp, tp in s1_catalog:
            if nm in ov:
                spec = ov[nm]
                if "dir" in spec:
                    d = Path(spec["dir"])
                    vp = d / "val_ft_scores.npy"
                    fp = d / "val_fwd_scores.npy"
                    tp = (d / "test_ft_fullval_scores.npy") if (a.use_fullval_test and (d / "test_ft_fullval_scores.npy").exists()) else (d / "test_ft_scores.npy")
                else:
                    if "val" in spec: vp = Path(spec["val"])
                    if "fwd" in spec: fp = Path(spec["fwd"]) if spec["fwd"] else None
                    if "test" in spec: tp = Path(spec["test"])
                if "p_hint" in spec: ph = float(spec["p_hint"])
                applied.add(nm)
                print(f"  [OVERRIDE] {nm} -> val={vp}, test={tp}", flush=True)
            new_cat.append((nm, ip, ph, vp, fp, tp))
        missing_ov = set(ov.keys()) - applied
        assert not missing_ov, f"Override keys not found in s1_catalog: {missing_ov}"
        s1_catalog = new_cat
    if a.add_json is not None and a.add_json.exists():
        adds = json.loads(a.add_json.read_text())
        for spec in adds:
            nm = spec["name"]
            ip = bool(spec.get("is_pop", False))
            ph = float(spec.get("p_hint", 0.08))
            vp = Path(spec["val"])
            fp = Path(spec["fwd"]) if spec.get("fwd") else None
            tp = Path(spec["test"])
            print(f"  [ADD S1] {nm} (pop={ip}, p_hint={ph}) -> val={vp}, test={tp}", flush=True)
            s1_catalog.append((nm, ip, ph, vp, fp, tp))
    if a.auto_v090:
        v90_root = ROOT / "runs/v090"
        existing_nms = {row[0] for row in s1_catalog}
        # 1. Auto-discover full-train v090 Omega neural flagships on gpu3 & gpu2 (SKIP raw un-FT'd if FT_reg_v2 exists!)
        ft_root = v90_root / "ftreg_v2"
        for gdir in (v90_root / "gpu3", v90_root / "gpu2"):
            if not gdir.exists():
                continue
            for sub in sorted(gdir.iterdir()):
                if not sub.is_dir() or sub.name.startswith("meta_v7"):
                    continue
                if (ft_root / sub.name / "val_ft_scores.npy").exists():
                    print(f"  [AUTO-V90 SKIP RAW] {sub.name}: upgraded FT_reg_v2 exists (prevents H256 dilution)!", flush=True)
                    continue
                if sub.name.startswith("rankmixer") and (sub / "val_scores_best.npy").exists() and (sub / "test_scores_best.npy").exists():
                    vp, tp = sub / "val_scores_best.npy", sub / "test_scores_best.npy"
                else:
                    vp = sub / "val_scores_qsm.npy"
                    tp = sub / "test_scores_qsm.npy"
                if not (vp.exists() and tp.exists()):
                    vp, tp = sub / "val_scores.npy", sub / "test_scores.npy"
                if vp.exists() and tp.exists():
                    nm = f"V90_{sub.name}"
                    if nm in existing_nms:
                        continue
                    ip = ("pop" in sub.name.lower() or "content" in sub.name.lower())
                    ph = 0.04
                    print(f"  [AUTO-V90 NN ] {nm} (pop={ip}, ph={ph}) -> {vp}", flush=True)
                    s1_catalog.append((nm, ip, ph, vp, None, tp))
                    existing_nms.add(nm)
        # 2. Auto-discover v090 FT_reg_v2 fine-tuned Omega flagships!
        ft_root = v90_root / "ftreg_v2"
        if ft_root.exists():
            for sub in sorted(ft_root.iterdir()):
                if not sub.is_dir():
                    continue
                vp = sub / "val_ft_scores.npy"
                fp = sub / "val_fwd_scores.npy"
                tp = (sub / "test_ft_fullval_scores.npy") if (a.use_fullval_test and (sub / "test_ft_fullval_scores.npy").exists()) else (sub / "test_ft_scores.npy")
                if vp.exists() and tp.exists():
                    nm = f"V90_FT2_{sub.name}"
                    if nm in existing_nms:
                        continue
                    ip = ("pop" in sub.name.lower() or "content" in sub.name.lower())
                    if a.clean_v090:
                        ph = 0.05 if "pop" in sub.name.lower() else 0.085
                    else:
                        ph = 0.18
                    print(f"  [AUTO-V90 FT2] {nm} (pop={ip}, ph={ph}) -> {vp}", flush=True)
                    s1_catalog.append((nm, ip, ph, vp, fp if fp.exists() else None, tp))
                    existing_nms.add(nm)
        # 2b. Clean v090: also add S1_v090_CatPrior243k_item (proven +0.00031 FWD, +0.00034 H256!)
        if a.clean_v090:
            cp_root = v90_root / "catprior_v1"
            for cp_nm in ("S1_v090_CatPrior243k_LGB_item", "S1_v090_CatPrior243k_CB_item"):
                cpv, cpt = cp_root / f"val_{cp_nm}.npy", cp_root / f"test_{cp_nm}.npy"
                if cpv.exists() and cpt.exists() and cp_nm not in existing_nms:
                    print(f"  [AUTO-V90 CP ] {cp_nm} (pop=False, ph=0.025) -> {cpv}", flush=True)
                    s1_catalog.append((cp_nm, False, 0.025, cpv, None, cpt))
                    existing_nms.add(cp_nm)
        # 3. Auto-discover v090 Stage-1 Deconfounded & God-KD Trees!
        t_root = v90_root / "s1_trees_v090"
        if t_root.exists() and not a.collapse_v090_trees:
            for vp in sorted(t_root.glob("val_*.npy")):
                stem = vp.stem[4:]
                tp = t_root / f"test_{stem}.npy"
                if tp.exists() and stem not in existing_nms:
                    ip = ("pop" in stem.lower() or "content" in stem.lower())
                    ph = 0.06
                    print(f"  [AUTO-V90 TR ] {stem} (pop={ip}, ph={ph}) -> {vp}", flush=True)
                    s1_catalog.append((stem, ip, ph, vp, None, tp))
                    existing_nms.add(stem)
    names, is_pop, p_hints = [], [], []
    Sv_cols, Sw_cols, St_cols = [], [], []
    by_name = {}
    for nm, ip, ph, vp, fp, tp in s1_catalog:
        assert "MT19" not in nm and "MT19" not in str(vp), f"BAN-LIST VIOLATION: {nm}"
        if not (vp.exists() and tp.exists()):
            continue
        vv_raw = np.load(vp).astype(np.float64)
        vt_raw = np.load(tp).astype(np.float64)
        vv = fc(vv_raw, m_v)
        vt = fc(vt_raw, m_t)
        if fp is not None and fp.exists():
            fw_raw = np.load(fp).astype(np.float64)
            vw = fc(np.where(late_row_mask, fw_raw, vv_raw), m_v)
        else:
            vw = vv
        sd = max(float(vv.std()), 1e-8)
        names.append(nm); is_pop.append(ip); p_hints.append(ph)
        Sv_cols.append(vv / sd); Sw_cols.append(vw / sd); St_cols.append(vt / sd)
        by_name[nm] = (vv, vw, vt)

    # Also include s1_44a backbone
    s44_v, s44_t = ctx["s1_44_v"], ctx["s1_44_t"]
    sd44 = max(float(s44_v.std()), 1e-8)
    names.append("s1_44a"); is_pop.append(False); p_hints.append(0.09)
    Sv_cols.append(s44_v / sd44); Sw_cols.append(s44_v / sd44); St_cols.append(s44_t / sd44)
    by_name["s1_44a"] = (s44_v, s44_v, s44_t)

    if a.auto_v090 and a.collapse_v090_trees:
        t_root = ROOT / "runs/v090/s1_trees_v090"
        if t_root.exists():
            fv, ft, pv_l, pt_l, wcv, wct, cov, cot = [], [], [], [], [], [], [], []
            for vp in sorted(t_root.glob("val_*.npy")):
                tp = t_root / f"test_{vp.stem[4:]}.npy"
                if not tp.exists(): continue
                vv = fc(np.load(vp).astype(np.float64), m_v); vt = fc(np.load(tp).astype(np.float64), m_t)
                sd = max(float(vv.std()), 1e-8)
                sl_nm = vp.stem.lower()
                if "withincat" in sl_nm: wcv.append(vv / sd); wct.append(vt / sd)
                elif "contentonly" in sl_nm: cov.append(vv / sd); cot.append(vt / sd)
                elif "pop" in sl_nm: pv_l.append(vv / sd); pt_l.append(vt / sd)
                else: fv.append(vv / sd); ft.append(vt / sd)
            for grp_nm, g_ip, g_ph, gv, gt in [
                ("S1_v090_TreeEns_Full", False, 0.06 if a.clean_v090 else 0.10, fv, ft),
                ("S1_v090_TreeEns_Pop", True, 0.05 if a.clean_v090 else 0.10, pv_l, pt_l),
                ("S1_v090_WithinCat_Ens", False, 0.00 if a.clean_v090 else 0.05, wcv, wct),
                ("S1_v090_ContentOnly_Ens", True, 0.05 if a.clean_v090 else 0.08, cov, cot),
            ]:
                if gv:
                    ev = fc(np.mean(gv, axis=0), m_v); et = fc(np.mean(gt, axis=0), m_t)
                    sde = max(float(ev.std()), 1e-8)
                    by_name[grp_nm] = (ev, ev, et)
                    if g_ph <= 0.0:
                        print(f"  [AUTO-V90 TR ] Collapsed {len(gv)} trees -> {grp_nm} (S2/panel feature ONLY, excluded from global S1!)", flush=True)
                        continue
                    names.append(grp_nm); is_pop.append(g_ip); p_hints.append(g_ph)
                    Sv_cols.append(ev / sde); Sw_cols.append(ev / sde); St_cols.append(et / sde)
                    print(f"  [AUTO-V90 TR ] Collapsed {len(gv)} trees -> {grp_nm} (pop={g_ip}, ph={g_ph})", flush=True)

    Sv = np.column_stack(Sv_cols); Sw = np.column_stack(Sw_cols); St = np.column_stack(St_cols)
    is_pop = np.array(is_pop); p_hints = np.array(p_hints, dtype=np.float64)
    n_new_v80 = sum(1 for nm in names if nm.startswith(("G6_", "OT2_", "S1_GPU1M", "S1_TabM", "S1_LGB_KD", "S1_XGB_KD", "S1_CB_KD")))
    print(f"[PILLAR 1 S1] Loaded {len(names)} clean Stage-1 models ({is_pop.sum()} Poplight, {n_new_v80} NEW v080, ZERO MT19!)", flush=True)

    # =========================================================================
    # PILLAR 2: MULTI-FAMILY 292K ORTHOGONAL RESIDUALS
    # =========================================================================
    ni2_tr_ref = fc(np.load(SCR / "ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), m_v)
    def pick_r11(base_nm: str):
        p3v, p3t = ASSETS / f"r11_v070_orth/val_{base_nm}_g16v3.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_g16v3.npy"
        pov, pot = ASSETS / f"r11_v070_orth/val_{base_nm}_oldg16.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_oldg16.npy"
        if not p3v.exists(): return None, None
        if pov.exists():
            q3 = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(p3v).astype(np.float64), m_v), y_v, m_v, late_v)
            qo = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(pov).astype(np.float64), m_v), y_v, m_v, late_v)
            return (pov, pot) if qo < q3 else (p3v, p3t)
        return p3v, p3t

    res_specs = [
        # NEW v080 Engine 2C: Upgraded 422-col R14 Residuals (auto-loaded when present!)
        ("R14_LGB_Full", 0.16, False, OUT80 / "r14_422_orth/val_R14_LGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_LGB_422_Full.npy"),
        ("R14_XGB_Full", 0.14, False, OUT80 / "r14_422_orth/val_R14_XGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_XGB_422_Full.npy"),
        ("R14_CB_Full",  0.12, False, OUT80 / "r14_422_orth/val_R14_CB_422_Full.npy",  OUT80 / "r14_422_orth/test_R14_CB_422_Full.npy"),
        ("R14_POP",      0.12, True,  OUT80 / "r14_422_orth/val_R14_LGB_312_Pop.npy",  OUT80 / "r14_422_orth/test_R14_LGB_312_Pop.npy"),
        # Existing proven v070/v060 orthogonal residuals
        ("R11_LGB_Full", 0.14, False, *pick_r11("R11_LGB_Full")),
        ("R12_XGB_Full", 0.12, False, *pick_r11("R12_XGB_Full")),
        ("R12_CB_Full",  0.09, False, *pick_r11("R12_CB_Full")),
        ("R11_POP",      0.09, True,  ASSETS / "r11_v070_orth/val_R11_LGB_Poplight.npy", ASSETS / "r11_v070_orth/test_R11_LGB_Poplight.npy"),
        ("R7_LGB",       0.10, False, SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy", SCR / "r7_v060_orth/test_R7_LGB_ExactQSM.npy"),
        ("R7_XGB",       0.08, False, SCR / "r7_v060_orth/val_R7_XGB_ExactQSM_d6.npy", SCR / "r7_v060_orth/test_R7_XGB_ExactQSM_d6.npy"),
        ("R7_CB",        0.09, False, SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy", SCR / "r7_v060_orth/test_R7_CB_QSM_d7.npy"),
        ("R7_POP",       0.06, True,  SCR / "r7_v060_orth/val_R7_POPLIGHT_LGB_QSM.npy", SCR / "r7_v060_orth/test_R7_POPLIGHT_LGB_QSM.npy"),
        ("R8_ET",        0.06, False, SCR / "r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy", SCR / "r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy"),
        ("R8_XGB_LG",    0.05, False, SCR / "r8_v060_ndcg/val_R8_XGB_LossGuide_QSM.npy", SCR / "r8_v060_ndcg/test_R8_XGB_LossGuide_QSM.npy"),
        ("R9_POP_ET",    0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_ExtraTrees_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_ExtraTrees_QSM.npy"),
        ("R9_POP_CB",    0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_CB_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_CB_QSM.npy"),
    ]
    rv0_v, rv0_t = ctx["rv0"]
    rv0_sd = float(rv0_v.std())
    r_solo_v = np.zeros_like(rv0_v); r_solo_t = np.zeros_like(rv0_t); ws_s = 0.0
    r_priv_v = np.zeros_like(rv0_v); r_priv_t = np.zeros_like(rv0_t); ws_p = 0.0
    for nm, wt, ip, vp, tp in res_specs:
        if vp is None or not (vp.exists() and tp.exists()): continue
        vv = fc(np.load(vp).astype(np.float64), m_v); vt = fc(np.load(tp).astype(np.float64), m_t)
        c_rv = float(np.corrcoef(vv, rv0_v)[0, 1])
        if c_rv < 0.05:
            print(f"  [PILLAR 2 SKIP NEG/WEAK CORR] {nm}: corr(rv0)={c_rv:+.4f}", flush=True)
            continue
        sc = 1.0 / max(float(vv.std()), 1e-8)
        by_name[nm] = (vv, vv, vt)
        r_solo_v += wt * vv * sc; r_solo_t += wt * vt * sc; ws_s += wt
        wp = wt * (1.8 if ip else 0.75)
        r_priv_v += wp * vv * sc; r_priv_t += wp * vt * sc; ws_p += wp
    r_solo_v /= ws_s; r_solo_t /= ws_s; r_priv_v /= ws_p; r_priv_t /= ws_p
    rv_solo_v = rv0_v + 0.30 * (r_solo_v * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_solo_t = rv0_t + 0.30 * (r_solo_t * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_priv_v = rv0_v + 0.30 * (r_priv_v * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))
    rv_priv_t = rv0_t + 0.30 * (r_priv_t * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))

    # =========================================================================
    # PILLAR 3: FRESHNESS-NEUTRALIZED CP_v18 (`wcp0 + TransGraph-Net v2 + v14 + aligned v17`!)
    # =========================================================================
    has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
    wcp0_v, wcp0_t = ctx["wcp0"]
    wcp0_sd = float(ctx["wcp0_sd"])
    v13_v = np.load(SCR / "counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCR / "counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v14_v = 0.55 * np.load(SCR / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR / "counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_t = 0.55 * np.load(SCR / "counter_v14_gen10/test_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR / "counter_v14_gen10/test_V13_CB_QSM.npy").astype(np.float64)
    v17_v = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)

    v13_hv, v13_ht = align_cp_freshness(v13_v, v13_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v14_hv, v14_ht = align_cp_freshness(v14_v, v14_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v17_hv, v17_ht = align_cp_freshness(v17_v, v17_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)

    # Auto-load GPU CP_LG_v18 + CP_LG_v19 (Round-1+Round-2 Iterative BP, strictly validated early->late!)
    d18, d19 = GPU_OUT / "cplg_v18_gpu", GPU_OUT / "cplg_v19_gpu"
    has18 = (d18 / "val_v18_lgb_qsm.npy").exists() and (d18 / "val_v18_xgb_qsm.npy").exists()
    has19 = (d19 / "val_v18_lgb_qsm.npy").exists() and (d19 / "val_v18_xgb_qsm.npy").exists()
    has_v18 = has18 or has19
    if has18 and has19:
        lgb_raw_v = 0.35 * np.load(d18 / "val_v18_lgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "val_v18_lgb_qsm.npy").astype(np.float64)
        lgb_raw_t = 0.35 * np.load(d18 / "test_v18_lgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "test_v18_lgb_qsm.npy").astype(np.float64)
        xgb_raw_v = 0.35 * np.load(d18 / "val_v18_xgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "val_v18_xgb_qsm.npy").astype(np.float64)
        xgb_raw_t = 0.35 * np.load(d18 / "test_v18_xgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "test_v18_xgb_qsm.npy").astype(np.float64)
        v18_lbl = "v18+v19(lgb74+xgb26)"
    elif has19 or has18:
        v18_dir = d19 if has19 else d18
        lgb_raw_v = np.load(v18_dir / "val_v18_lgb_qsm.npy").astype(np.float64)
        lgb_raw_t = np.load(v18_dir / "test_v18_lgb_qsm.npy").astype(np.float64)
        xgb_raw_v = np.load(v18_dir / "val_v18_xgb_qsm.npy").astype(np.float64)
        xgb_raw_t = np.load(v18_dir / "test_v18_xgb_qsm.npy").astype(np.float64)
        v18_lbl = ("v19" if has19 else "v18") + "(lgb74+xgb26)"
    if has_v18:
        v18l_hv, v18l_ht = align_cp_freshness(lgb_raw_v, lgb_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
        v18x_hv, v18x_ht = align_cp_freshness(xgb_raw_v, xgb_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
        v18_hv = 0.74 * v18l_hv + 0.26 * v18x_hv
        v18_ht = 0.74 * v18l_ht + 0.26 * v18x_ht
        if a.use_scrollmle_v2:
            d20 = OUT80 / "cplg_v20b_scrollmle"
            if (d20 / "val_v18_lgb_qsm.npy").exists():
                v20l_v, v20l_t = align_cp_freshness(
                    np.load(d20 / "val_v18_lgb_qsm.npy").astype(np.float64),
                    np.load(d20 / "test_v18_lgb_qsm.npy").astype(np.float64),
                    wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
                )
                if (d20 / "val_v18_xgb_qsm.npy").exists():
                    v20x_v, v20x_t = align_cp_freshness(
                        np.load(d20 / "val_v18_xgb_qsm.npy").astype(np.float64),
                        np.load(d20 / "test_v18_xgb_qsm.npy").astype(np.float64),
                        wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
                    )
                    v20_hv = 0.70 * v20l_v + 0.30 * v20x_v
                    v20_ht = 0.70 * v20l_t + 0.30 * v20x_t
                else:
                    v20_hv, v20_ht = v20l_v, v20l_t
                v18_hv = 0.50 * v18_hv + 0.50 * v20_hv
                v18_ht = 0.50 * v18_ht + 0.50 * v20_ht
                v18_lbl = v18_lbl + "+v20b_ScrollMLE"

    tg_v_list, tg_t_list = [], []
    for sub_dir in ("tgv3_gpu", "tgv23_gpu"):
        for cand_fn in ("val_tgv2.npy", "val_tgv23_ens.npy"):
            gpu_tg_v = GPU_OUT / sub_dir / cand_fn
            gpu_tg_t = GPU_OUT / sub_dir / cand_fn.replace("val_", "test_")
            if gpu_tg_v.exists() and gpu_tg_t.exists():
                tg_v_list.append(np.load(gpu_tg_v).astype(np.float64))
                tg_t_list.append(np.load(gpu_tg_t).astype(np.float64))
                break
        if tg_v_list:
            break
    if not tg_v_list:
        for ttag in [a.tg_tag, a.tg_tag2]:
            if not ttag: continue
            pv, pt = OUT80 / ttag / "val_tgv2.npy", OUT80 / ttag / "test_tgv2.npy"
            if pv.exists() and pt.exists():
                tg_v_list.append(np.load(pv).astype(np.float64))
                tg_t_list.append(np.load(pt).astype(np.float64))
    has_tg = len(tg_v_list) > 0
    if has_tg:
        tg_v = np.mean(tg_v_list, axis=0); tg_t = np.mean(tg_t_list, axis=0)
        tg_nh_v = np.zeros_like(wcp0_v); tg_nh_t = np.zeros_like(wcp0_t)
    if has_v18:
        # Forensically verified early->late optimal CP weights (0% TGv23 in cp_v; TGv23 stays in Stage-3 panel!)
        cp_raw_v = 0.35 * wcp0_v + 0.15 * v13_hv + 0.15 * v14_hv + 0.12 * v17_hv + 0.23 * v18_hv
        cp_raw_t = 0.35 * wcp0_t + 0.15 * v13_ht + 0.15 * v14_ht + 0.12 * v17_ht + 0.23 * v18_ht
        cp_desc = f"0.35*wcp0 + 0.15*v13_bp2 + 0.15*v14 + 0.12*v17 + 0.23*{v18_lbl} (0% TGv23 in cp)"
    else:
        tg_nh_v = np.zeros_like(wcp0_v); tg_nh_t = np.zeros_like(wcp0_t)
        cp_raw_v = 0.40 * wcp0_v + 0.20 * v13_hv + 0.20 * v14_hv + 0.20 * v17_hv
        cp_raw_t = 0.40 * wcp0_t + 0.20 * v13_ht + 0.20 * v14_ht + 0.20 * v17_ht
        cp_desc = "0.40*wcp0 + 0.20*v13_bp2 + 0.20*v14 + 0.20*v17_al"
    if a.with_v090_eb:
        d24 = ROOT / "runs/v090/cplg_v24_omega"
        d25 = ROOT / "runs/v090/cplg_v25_catprop"
        d26 = ROOT / "runs/v090/cplg_v26_behavsem"
        has_v26 = (d26 / "val_v26_ens_qsm.npy").exists()
        v90_cp_v, v90_cp_t, v90_cp_w = np.zeros_like(cp_raw_v), np.zeros_like(cp_raw_t), 0.0
        parts_lbl = []
        if (d24 / "val_v24_xgb_qsm.npy").exists() and (d24 / "val_v24_lgb_qsm.npy").exists():
            v24x_v, v24x_t = align_cp_freshness(
                np.load(d24 / "val_v24_xgb_qsm.npy").astype(np.float64),
                np.load(d24 / "test_v24_xgb_qsm.npy").astype(np.float64),
                wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
            )
            v24l_v, v24l_t = align_cp_freshness(
                np.load(d24 / "val_v24_lgb_qsm.npy").astype(np.float64),
                np.load(d24 / "test_v24_lgb_qsm.npy").astype(np.float64),
                wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
            )
            w24 = 0.12 if has_v26 else 0.16
            v90_cp_v += w24 * (0.45 * v24x_v + 0.55 * v24l_v)
            v90_cp_t += w24 * (0.45 * v24x_t + 0.55 * v24l_t)
            v90_cp_w += w24
            parts_lbl.append(f"{w24:.2f}*v24")
        if (d25 / "val_v25_ens_qsm.npy").exists():
            v25_v, v25_t = align_cp_freshness(
                np.load(d25 / "val_v25_ens_qsm.npy").astype(np.float64),
                np.load(d25 / "test_v25_ens_qsm.npy").astype(np.float64),
                wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
            )
            w25 = 0.14 if has_v26 else 0.20
            v90_cp_v += w25 * v25_v
            v90_cp_t += w25 * v25_t
            v90_cp_w += w25
            parts_lbl.append(f"{w25:.2f}*v25_CatProp")
        if has_v26:
            v26_v, v26_t = align_cp_freshness(
                np.load(d26 / "val_v26_ens_qsm.npy").astype(np.float64),
                np.load(d26 / "test_v26_ens_qsm.npy").astype(np.float64),
                wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
            )
            v90_cp_v += 0.18 * v26_v
            v90_cp_t += 0.18 * v26_t
            v90_cp_w += 0.18
            parts_lbl.append("0.18*v26_BehavSem")
        if v90_cp_w > 0.0:
            cp_raw_v = (1.0 - v90_cp_w) * cp_raw_v + v90_cp_v
            cp_raw_t = (1.0 - v90_cp_w) * cp_raw_t + v90_cp_t
            cp_desc = cp_desc + " + " + "+".join(parts_lbl)
    if a.lock_live_cp:
        live_cp_dir = ROOT / "scratch/v080/stage2_anchors"
        cp_v = np.load(live_cp_dir / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
        cp_t = np.load(live_cp_dir / "test_v080_gen11_fullval_cp.npy").astype(np.float64)
        cp_desc = "LOCKED 100% LIVE v080_gen11_fullval_cp (ZERO v24/v25/v26 swap!)"
    else:
        cp_v, cp_t = align_cp_freshness(cp_raw_v, cp_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    print(f"[PILLAR 3 CP ] {cp_desc} | exact fr-aligned wcp0_sd={wcp0_sd:.4f} | val_fr_gap={cp_v[has_v_m&fr_v].mean()-cp_v[has_v_m&(~fr_v)].mean():+.4f} test_fr_gap={cp_t[has_t_m&fr_t].mean()-cp_t[has_t_m&(~fr_t)].mean():+.4f}", flush=True)

    # =========================================================================
    # PILLAR 4: ZERO-VAL-LABEL LIVE PHYSICS + BLG24/LIVE4 (~FUT) + 4-MODEL LUPI!
    # =========================================================================
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
    live_t = 0.45 * ctx["live"]["LG_ENS3"][1] + 0.35 * ctx["live"]["SLG_all"][1]
    blg_dir = SCR / "blg_v060/models"
    blgq_v = np.where(~has_v_m, fc(0.5 * (np.load(blg_dir / "val_BLG24_LGB_QSM.npy") + np.load(blg_dir / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blgq_t = np.where(~has_t_m, fc(0.5 * (np.load(blg_dir / "test_BLG24_LGB_QSM.npy") + np.load(blg_dir / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    lv4_v = np.where(~has_v_m, fc(np.load(blg_dir / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
    lv4_t = np.where(~has_t_m, fc(np.load(blg_dir / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)
    lupi_v = fc(
        0.35 * fc(np.load(SCR / "lupi3_ni2_full_g4_e60/val_dz.npy").astype(np.float64), m_v)
        + 0.30 * fc(np.load(SCR / "lupi_mt18/val_dz.npy").astype(np.float64), m_v)
        + 0.20 * fc(np.load(SCR / "lupi3_slatepair_v2_g4_e52/val_dz.npy").astype(np.float64), m_v)
        + 0.15 * fc(np.load(SCR / "lupi3_ni2_poplight/val_dz.npy").astype(np.float64), m_v),
        m_v,
    )
    lupi_t = fc(
        0.35 * fc(np.load(SCR / "lupi3_ni2_full_g4_e60/test_dz.npy").astype(np.float64), m_t)
        + 0.30 * fc(np.load(SCR / "lupi_mt18/test_dz.npy").astype(np.float64), m_t)
        + 0.20 * fc(np.load(SCR / "lupi3_slatepair_v2_g4_e52/test_dz.npy").astype(np.float64), m_t)
        + 0.15 * fc(np.load(SCR / "lupi3_ni2_poplight/test_dz.npy").astype(np.float64), m_t),
        m_t,
    )
    lupi4_parts_v, lupi4_parts_t = [], []
    for lnm in ("lupi4_ni2_v512_full", "lupi4_ni2_v512_pop", "lupi4_ni2_e60", "lupi4_ni2_pop"):
        pv_dz = GPU_OUT / f"{lnm}/val_dz.npy"; pt_dz = GPU_OUT / f"{lnm}/test_dz.npy"
        if pv_dz.exists() and pt_dz.exists():
            lupi4_parts_v.append(fc(np.load(pv_dz).astype(np.float64), m_v))
            lupi4_parts_t.append(fc(np.load(pt_dz).astype(np.float64), m_t))
    if lupi4_parts_v:
        lupi4_v = fc(np.mean(lupi4_parts_v, axis=0), m_v)
        lupi4_t = fc(np.mean(lupi4_parts_t, axis=0), m_t)
        lupi_v = fc(0.45 * lupi_v + 0.55 * lupi4_v, m_v)
        lupi_t = fc(0.45 * lupi_t + 0.55 * lupi4_t, m_t)
        print(f"[PILLAR 4 LUPI4] Blended {len(lupi4_parts_v)} Gen-11 LUPI4 dz signals into lupi_v/t!", flush=True)
    by_name["BLG24_QSM"] = (blgq_v, blgq_v, blgq_t)
    by_name["LIVE4_QSM"] = (lv4_v, lv4_v, lv4_t)
    by_name["LUPI_4M"] = (lupi_v, lupi_v, lupi_t)

    # =========================================================================
    # PILLAR 5: CLEAN HIGH-PARITY v080 STAGE-2 FEATURE MATRIX!
    # =========================================================================
    pack_specs = [
        (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", SCRATCH / "v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", SCRATCH / "v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_markov4.npy", SCRATCH / "v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", SCRATCH / "v060_feats_fp16/test_slatephys11.npy", None),
        (SCR / "foundation_rope_584m/val_found12.npy", SCR / "foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCR / "behav_metric/val_behav12.npy", SCR / "behav_metric/test_behav12.npy", [6, 7, 8]),
        (GPU_OUT / "foundation_v2_512/val_found12.npy", GPU_OUT / "foundation_v2_512/test_found12.npy", [0, 1, 2, 3, 4, 6, 8, 9]),
        (GPU_OUT / "behav_metric_256/val_behav12.npy", GPU_OUT / "behav_metric_256/test_behav12.npy", [1, 2, 6, 7, 8, 9]),
        (SCRATCH / "r7_v060_feats/val_v060_40c.npy", SCRATCH / "r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
        (SCRATCH / "v060_feats_fp16/val_pos_coec10.npy", SCRATCH / "v060_feats_fp16/test_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
        (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
        (ASSETS / "transgraph_v1/val_lgv3_48.npy", ASSETS / "transgraph_v1/test_lgv3_48.npy", [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]),
        (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
        # NEW v080 VERIFIED HIGH-PARITY FRESHPACK SIGNALS!
        (FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
        (FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
        (FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
        (FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy", [0, 2, 3, 5, 7]),
        (FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy", [5, 8, 11, 13, 16, 17, 19]),
        (FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy", [0, 1, 2, 3, 7, 9, 10, 13, 14, 15]),
        (FRESH / "val_ih583_18.npy", FRESH / "test_ih583_18_tronly.npy", [1, 11]),
        # NEW v080 FreshPack v6 verified forensic signals (tr2cur_df5 -2.44σ, seen_train2 -4.76σ ~FUT, dup_micro4 +1.78σ COLD!)
        (FRESH / "val_tr2cur_f_drift6.npy", FRESH / "test_tr2cur_f_drift6.npy", [1, 2, 3]),
        (FRESH / "val_seen_train2.npy", FRESH / "test_seen_train2.npy", [0, 1]),
        (FRESH / "val_dup_micro4.npy", FRESH / "test_dup_micro4.npy", [0, 1, 2, 3]),
        (FRESH / "val_live_ctr_v7.npy", FRESH / "test_live_ctr_v7.npy", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    ]
    ex_v, ex_t = [], []
    g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    # Use within-(feed, is_fresh) centering on warm-skewed g16_v3_delta so dfr stays ~0%!
    ex_v.append(feed_fresh_z(np.hstack([g16_dv, xp_dv]), m_v, fr_v))
    ex_t.append(feed_fresh_z(np.hstack([g16_dt, xp_dt]), m_t, fr_t))
    # Explicit local surge = sx_cnt_88 - rep_cnt_cos85!
    rs_v = np.load(FRESH / "val_repost_sem20.npy"); rs_t = np.load(FRESH / "test_repost_sem20.npy")
    surge_v = (rs_v[:, 13] - rs_v[:, 8])[:, None]
    surge_t = (rs_t[:, 13] - rs_t[:, 8])[:, None]
    base_ex_v = [surge_v, blgq_v[:, None].astype(np.float32), lv4_v[:, None].astype(np.float32), lupi_v[:, None].astype(np.float32)]
    base_ex_t = [surge_t, blgq_t[:, None].astype(np.float32), lv4_t[:, None].astype(np.float32), lupi_t[:, None].astype(np.float32)]
    for nd_fn in ("val_neardup_copeland.npy", "val_neardup_xenc.npy"):
        nd_pv = GPU_OUT / "neardup_xenc_gpu" / nd_fn
        nd_pt = GPU_OUT / "neardup_xenc_gpu" / nd_fn.replace("val_", "test_")
        if nd_pv.exists() and nd_pt.exists():
            base_ex_v.append(np.load(nd_pv).astype(np.float32)[:, None])
            base_ex_t.append(np.load(nd_pt).astype(np.float32)[:, None])
            break
    if has_tg and tg_nh_v.std() > 1e-6:
        base_ex_v.append(tg_nh_v[:, None].astype(np.float32))
        base_ex_t.append(tg_nh_t[:, None].astype(np.float32))
    ex_v.append(feed_z(np.hstack(base_ex_v), m_v))
    ex_t.append(feed_z(np.hstack(base_ex_t), m_t))
    drift_keywords = ("emb_drift", "freshpack_v2", "edrift_v3", "bdrift", "ih583", "tr2cur_f_drift", "behav_metric_256")
    for vp, tp, cols in pack_specs:
        if not (vp.exists() and tp.exists()): continue
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        if any(kw in str(vp) for kw in drift_keywords):
            ex_v.append(feed_fresh_z(av, m_v, fr_v))
            ex_t.append(feed_fresh_z(at, m_t, fr_t))
        else:
            ex_v.append(feed_z(av, m_v))
            ex_t.append(feed_z(at, m_t))
    if a.with_v090_eb and a.eb_dir.exists():
        v90_eb_specs = [
            (a.eb_dir / "val_v090_itemeb10.npy", a.eb_dir / "test_v090_itemeb10.npy", [0, 1, 2, 4, 5, 6, 8, 9]),
            (a.eb_dir / "val_v090_usereb6.npy", a.eb_dir / "test_v090_usereb6.npy", None),
            (a.eb_dir / "val_v090_strong_krig14.npy", a.eb_dir / "test_v090_strong_krig14.npy", [13]),
            (a.eb_dir / "val_v090_veceb14.npy", a.eb_dir / "test_v090_veceb14.npy", [0, 1, 2, 10, 11, 13]),
            (a.eb_dir / "val_v090_user_trfeed8.npy", a.eb_dir / "test_v090_user_trfeed8.npy", [0, 1, 3, 4, 5, 6]),
            (a.eb_dir / "val_v090_behav256_hist18.npy", a.eb_dir / "test_v090_behav256_hist18.npy", [0, 6, 9, 10, 14, 16, 17]),
            (a.eb_dir / "val_v090_veceb_knn18.npy", a.eb_dir / "test_v090_veceb_knn18.npy", [11, 3, 10]),
        ]
        # Auto-include Stage-1 243k Soft Category Prior signals if present!
        cp_root = ROOT / "runs/v090/catprior_v1"
        if cp_root.exists():
            for cp_nm in ("S1_v090_CatPrior243k_LGB_item", "S1_v090_CatPrior243k_CB_item", "S1_v090_CatPrior243k_LGB_logp", "S1_v090_CatPrior243k_CB_logp"):
                cpv = cp_root / f"val_{cp_nm}.npy"
                cpt = cp_root / f"test_{cp_nm}.npy"
                if cpv.exists() and cpt.exists():
                    v90_eb_specs.append((cpv, cpt, None))
        # Auto-include P0.2 Zero-Training Dedup-TTA + Domain-Mix-TTA deltas if present!
        tta_root = ROOT / "runs/v090/p02_tta"
        if (tta_root / "val_v090_p02_tta_deltas.npy").exists() and (tta_root / "test_v090_p02_tta_deltas.npy").exists():
            v90_eb_specs.append((tta_root / "val_v090_p02_tta_deltas.npy", tta_root / "test_v090_p02_tta_deltas.npy", None))
        n_v90_cols = 0
        for vp, tp, cols in v90_eb_specs:
            if vp.exists() and tp.exists():
                av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
                if av.ndim == 1: av = av[:, None]
                if at.ndim == 1: at = at[:, None]
                if cols is not None:
                    av, at = av[:, cols], at[:, cols]
                ex_v.append(feed_fresh_z(av, m_v, fr_v))
                ex_t.append(feed_fresh_z(at, m_t, fr_t))
                n_v90_cols += av.shape[1]
        from tools.v090.train_s1_v090_wcat_godkd_cpu import compute_wcat12
        f32_dir = Path("/data/avito_v042/f32")
        wv = compute_wcat12(m_v, np.load(NN / "val/category_id.npy").astype(np.int32), [np.load(f32_dir / f"val_f{k}.npy") for k in range(1, 6)])
        wt = compute_wcat12(m_t, np.load(NN / "test/category_id.npy").astype(np.int32), [np.load(f32_dir / f"test_f{k}.npy") for k in range(1, 6)])
        ex_v.append(feed_fresh_z(wv, m_v, fr_v))
        ex_t.append(feed_fresh_z(wt, m_t, fr_t))
        n_v90_cols += wv.shape[1]
        # Also include orthogonal v090 Stage-1 Deconf/GodKD trees as freshness-neutral Stage-2 features!
        t_root = ROOT / "runs/v090/s1_trees_v090"
        if t_root.exists():
            if a.collapse_v090_trees:
                tv_cols, tt_cols = [], []
                for k_tr in ("S1_v090_TreeEns_Full", "S1_v090_TreeEns_Pop", "S1_v090_WithinCat_Ens", "S1_v090_ContentOnly_Ens"):
                    if k_tr in by_name:
                        tv_cols.append(by_name[k_tr][0].astype(np.float32)[:, None])
                        tt_cols.append(by_name[k_tr][2].astype(np.float32)[:, None])
                if tv_cols:
                    ex_v.append(feed_fresh_z(np.hstack(tv_cols), m_v, fr_v))
                    ex_t.append(feed_fresh_z(np.hstack(tt_cols), m_t, fr_t))
                    n_v90_cols += len(tv_cols)
                    print(f"[PILLAR 5 v090] Added +{len(tv_cols)} collapsed freshness-neutral S1_v090 TreeEns cols!", flush=True)
            else:
                tv_cols, tt_cols = [], []
                for vp in sorted(t_root.glob("val_*.npy")):
                    tp = t_root / f"test_{vp.stem[4:]}.npy"
                    if tp.exists():
                        tv_cols.append(fc(np.load(vp).astype(np.float64), m_v).astype(np.float32)[:, None])
                        tt_cols.append(fc(np.load(tp).astype(np.float64), m_t).astype(np.float32)[:, None])
                if tv_cols:
                    ex_v.append(feed_fresh_z(np.hstack(tv_cols), m_v, fr_v))
                    ex_t.append(feed_fresh_z(np.hstack(tt_cols), m_t, fr_t))
                    n_v90_cols += len(tv_cols)
                    print(f"[PILLAR 5 v090] Also added +{len(tv_cols)} freshness-neutral S1_v090 Deconf/GodKD tree cols!", flush=True)
        print(f"[PILLAR 5 v090] Added +{n_v90_cols} total freshness-neutral v090 EB + krig_self_m + wcat12 + S1_tree cols!", flush=True)
    if a.with_ctx_gates:
        # Mathematically zero-dfr contextual routing interactions: Pop vs Full gated by is_fresh, Trees vs NN gated by (M>120, H==0, is_fresh)!
        pop_idx = np.flatnonzero(is_pop)
        full_idx = np.flatnonzero(~is_pop)
        tr_idx = np.array([i for i, nm in enumerate(names) if any(k in nm for k in ("_LGB_", "_XGB_", "_CB_", "S1_v090_"))], dtype=np.int64)
        nn_idx = np.array([i for i, nm in enumerate(names) if i not in set(tr_idx.tolist()) and nm != "s1_44a"], dtype=np.int64)
        if len(pop_idx) > 0 and len(full_idx) > 0 and len(tr_idx) > 0 and len(nn_idx) > 0:
            def _ctx_cols(S_mat, m_arr, h_arr, fr_arr):
                d_pf = feed_fresh_z((S_mat[:, pop_idx].mean(1) - S_mat[:, full_idx].mean(1))[:, None], m_arr, fr_arr)[:, 0]
                d_tn = feed_fresh_z((S_mat[:, tr_idx].mean(1) - S_mat[:, nn_idx].mean(1))[:, None], m_arr, fr_arr)[:, 0]
                fr_f = fr_arr.astype(np.float32)
                m120 = np.repeat((m_arr > 120).astype(np.float32), m_arr)
                h0 = np.repeat((h_arr == 0).astype(np.float32), m_arr)
                h256 = np.repeat((h_arr == 256).astype(np.float32), m_arr)
                return np.column_stack([
                    fr_f * d_pf, (1.0 - fr_f) * d_pf,
                    m120 * d_pf, h0 * d_pf, h256 * d_pf,
                    fr_f * d_tn, m120 * d_tn, h0 * d_tn,
                ]).astype(np.float32)
            ex_v.append(_ctx_cols(Sv, m_v, h_v, fr_v))
            ex_t.append(_ctx_cols(St, m_t, h_t, fr_t))
            print(f"[PILLAR 5 CTX-GATES] Added +8 zero-dfr contextual routing cols (Pop-Full x fresh/M/H + Trees-NN x fresh/M/H)!", flush=True)
    XQv = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    XQt = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"[PILLAR 5 S2 ] XQv={XQv.shape} XQt={XQt.shape}", flush=True)

    # Structural H-Gating (proven Gen-10!)
    sl_v, _, sl_t = by_name.get("G6_SLATE_E52", by_name["SLATE_FTg4"])
    dc_v, _, dc_t = by_name.get("G6_DCN_E60", by_name["DCN_W1_FTbase"])
    si_v, _, si_t = by_name.get("G6_SIM_E34", by_name["SIM_E34_FTbase"])
    ni2_v, _, ni2_t = by_name.get("G6_NI2_E60", by_name["NI2_E60_FTg4"])
    m20_v, _, m20_t = by_name["MT20_tr"]
    mh0_v = np.repeat((h_v == 0).astype(np.float64), m_v); mh0_t = np.repeat((h_t == 0).astype(np.float64), m_t)
    mh1_v = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v); mh1_t = np.repeat(((h_t >= 1) & (h_t <= 15)).astype(np.float64), m_t)
    hg_v = fc(0.32 * mh0_v * (0.50 * sl_v + 0.25 * dc_v + 0.15 * si_v + 0.10 * s44_v - ni2_v) + 0.10 * mh1_v * (0.65 * m20_v + 0.35 * si_v - ni2_v), m_v)
    hg_t = fc(0.32 * mh0_t * (0.50 * sl_t + 0.25 * dc_t + 0.15 * si_t + 0.10 * s44_t - ni2_t) + 0.10 * mh1_t * (0.65 * m20_t + 0.35 * si_t - ni2_t), m_t)

    s1_std_tgt = float(ctx["s1_std"])
    neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)
    summary = {}

    modes = [(f"{a.tag}_solo", 0.35, a.reg_s1, rv_solo_v, rv_solo_t)]
    if not a.solo_only:
        modes.append((f"{a.tag}_priv", 0.46, max(a.reg_s1 * 1.5, 380.0), rv_priv_v, rv_priv_t))
    for mode, pop_tgt, reg_s1, rv_v, rv_t in modes:
        w_pr = p_hints.copy()
        w_pr[is_pop] *= pop_tgt / max(w_pr[is_pop].sum(), 1e-8)
        w_pr[~is_pop] *= (1.0 - pop_tgt) / max(w_pr[~is_pop].sum(), 1e-8)
        w_pr *= s1_std_tgt

        s1_oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        off_v = rv_v + cp_v + live_v + neg_v_pen
        for k in range(5):
            wk = fit_nonneg_simplex_qsm(Sv, y_v, m_v, (folds42 != k) & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v, obj=a.obj)
            ws.append(wk)
            pk = Sv @ wk
            for f in np.flatnonzero(folds42 == k):
                s1_oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_nonneg_simplex_qsm(Sw, y_v, m_v, early_v & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v, obj=a.obj)
        w_mu = np.mean(ws, axis=0)
        fac_s1 = s1_std_tgt / max(float(s1_oof.std()), 1e-8)
        s1_oof = fc(s1_oof * fac_s1, m_v)
        s1_fwd = fc((Sw @ w_fw) * (s1_std_tgt / max(float((Sw @ w_fw).std()), 1e-8)), m_v)
        s1_tst = fc((St @ w_mu) * fac_s1, m_t)

        pop_sh = w_mu[is_pop].sum() / max(w_mu.sum(), 1e-8)
        new_sh = sum(w_mu[i] for i, nm in enumerate(names) if nm.startswith(("V90_", "S1_v090_", "G6_", "NI2_512_", "LUPI4_", "OT2_", "S1_GPU1M", "S1_TabM", "S1_LGB_KD", "S1_XGB_KD", "S1_CB_KD"))) / max(w_mu.sum(), 1e-8)
        v90_sh = sum(w_mu[i] for i, nm in enumerate(names) if nm.startswith(("V90_", "S1_v090_"))) / max(w_mu.sum(), 1e-8)

        bvo = s1_oof + rv_v + cp_v + live_v
        bvf = s1_fwd + rv_v + cp_v + live_v
        bto = s1_tst + rv_t + cp_t + live_t

        # Unified fold42 Dual-Reg Stage-2 Ridge (exact equal-feed QSM matching v060 when obj=="qsm"!)
        s2_regs = (65000.0, 110000.0) if a.obj == "sum_sm" else (45000.0, 70000.0)
        ds_o, ds_f, ds_t = cv_unified_s2_dual(bvo + neg_v_pen, bvf + neg_v_pen, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=s2_regs, obj=("sum_sm" if a.obj == "sum_sm" else "qsm"))
        ds_t = fc(ds_t, m_t)

        anc_v = fc(bvo + ds_o + hg_v, m_v)
        anc_f = fc(bvf + ds_f + hg_v, m_v)
        anc_t = fc(bto + ds_t + hg_t, m_t)
        nocp_v = fc(s1_oof + rv_v + live_v + ds_o + hg_v, m_v)
        nocp_t = fc(s1_tst + rv_t + live_t + ds_t + hg_t, m_t)

        w_vs_s2 = compute_unbiased_witnesses(
            anc_v, anc_f, nocp_v, cp_v, anc_t, s2_ref_v, s2_ref_t, ref_nocp_v, ref_wcp_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        w_vs_s3 = compute_unbiased_witnesses(
            anc_v, anc_f, nocp_v, cp_v, anc_t, s3_ref_v, s2_ref_t, ref_nocp_v, ref_wcp_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        w_norm = w_mu / max(w_mu.sum(), 1e-8)
        top_w = ", ".join(f"{nm}:{100*w:.1f}%" for nm, w in sorted(zip(names, w_norm), key=lambda x: -x[1])[:12])
        print(f"\n[{mode:16s} pop={100*pop_sh:4.1f}% v90={100*v90_sh:4.1f}% new_all={100*new_sh:4.1f}%]", flush=True)
        print(f"  TOP-W  : {top_w}", flush=True)
        print(f"  vs S2  : ALL={w_vs_s2['ALL']:.5f} ({w_vs_s2['dALL']:+.5f}±{w_vs_s2['seALL']:.5f}) PUB={w_vs_s2['dPUB']:+.5f} PRV={w_vs_s2['dPRV']:+.5f} LA={w_vs_s2['LATE']:.5f} ({w_vs_s2['dLATE']:+.5f}) FWD={w_vs_s2['FWD']:.5f} ({w_vs_s2['dFWD']:+.5f})", flush=True)
        print(f"  SLICES : M80={w_vs_s2['dM80']:+.5f} H15={w_vs_s2['dH15']:+.5f} ~FUT={w_vs_s2['dNOFUT']:+.5f} X-COLD={w_vs_s2['dXCOLD']:+.5f} posW={w_vs_s2['dPOSW']:+.5f} | pD3={w_vs_s2['pD3']:+.5f}", flush=True)
        print(f"  vs v60F: ALL={w_vs_s3['dALL']:+.5f} PUB={w_vs_s3['dPUB']:+.5f} LA={w_vs_s3['dLATE']:+.5f} M80={w_vs_s3['dM80']:+.5f} H15={w_vs_s3['dH15']:+.5f} posW={w_vs_s3['dPOSW']:+.5f}", flush=True)
        print(f"  QSM/PUB: Q={w_vs_s2['Q']:.5f} Ql={w_vs_s2['Ql']:.5f} Qlf={w_vs_s2['Qlf']:.5f} H1={w_vs_s2['H1']:.5f} | df5={w_vs_s2['df5']:+.4f} dcp={w_vs_s2['dcp']:+.4f} dfr={w_vs_s2['dfr']:+.2f}% par={w_vs_s2['par']:.1f}%", flush=True)

        np.save(OUT / f"val_{mode}.npy", anc_v.astype(np.float32))
        np.save(OUT / f"val_{mode}_fwd.npy", anc_f.astype(np.float32))
        np.save(OUT / f"val_{mode}_nocp.npy", nocp_v.astype(np.float32))
        np.save(OUT / f"test_{mode}_nocp.npy", nocp_t.astype(np.float32))
        np.save(OUT / f"test_{mode}.npy", anc_t.astype(np.float32))
        summary[mode] = dict(vs_s2=w_vs_s2, vs_v60_final=w_vs_s3, pop_share=float(pop_sh), new_v80_share=float(new_sh))

        # Evaluate low-DOF Hybrid Stage-2 anchor (`(1-alpha)*v060_S2 + alpha*v080_s2`) strictly on smooth QSM!
        hyb_best = None
        for alpha in (0.35, 0.50, 0.65, 0.80, 1.00):
            hv = fc((1.0 - alpha) * s2_ref_v + alpha * anc_v, m_v)
            hf = fc((1.0 - alpha) * s2_ref_v + alpha * anc_f, m_v)
            hn = fc((1.0 - alpha) * ref_nocp_v + alpha * nocp_v, m_v)
            hc = (1.0 - alpha) * ref_wcp_v + alpha * cp_v
            ht = fc((1.0 - alpha) * s2_ref_t + alpha * anc_t, m_t)
            wh = compute_unbiased_witnesses(
                hv, hf, hn, hc, ht, s2_ref_v, s2_ref_t, ref_nocp_v, ref_wcp_v,
                y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
            )
            print(f"    [HYB a={alpha:.2f}] dALL={wh['dALL']:+.5f} dPUB={wh['dPUB']:+.5f} dLA={wh['dLATE']:+.5f} dM80={wh['dM80']:+.5f} dXC={wh['dXCOLD']:+.5f} Q={wh['Q']:.5f} Ql={wh['Ql']:.5f} Qlf={wh['Qlf']:.5f} dcp={wh['dcp']:+.3f} dfr={wh['dfr']:+.2f}%", flush=True)
            q_crit = 0.5 * wh["Q"] + 0.5 * wh["Qlf"]
            if hyb_best is None or q_crit < hyb_best[0]:
                hyb_best = (q_crit, alpha, hv, hf, hn, ht, wh)
        _, best_a, hv, hf, hn, ht, wh = hyb_best
        hmode = mode.replace(a.tag, f"{a.tag}_hyb")
        np.save(OUT / f"val_{hmode}.npy", hv.astype(np.float32))
        np.save(OUT / f"val_{hmode}_fwd.npy", hf.astype(np.float32))
        np.save(OUT / f"val_{hmode}_nocp.npy", hn.astype(np.float32))
        np.save(OUT / f"test_{hmode}.npy", ht.astype(np.float32))
        summary[hmode] = dict(alpha=float(best_a), vs_s2=wh)

    np.save(OUT / f"val_{a.tag}_cp.npy", cp_v.astype(np.float32))
    np.save(OUT / f"test_{a.tag}_cp.npy", cp_t.astype(np.float32))

    if a.solo_only:
        (OUT / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"\n[DONE {a.tag} (solo-only) in {time.time()-t0:.1f}s! Saved to {OUT}]", flush=True)
        return
    # Export clean rich v080 Panel for Full-Slate K=256 Stage-3!
    panel_keys = [nm for nm in names if nm in by_name] + [
        k for k in ("R14_LGB_Full", "R14_XGB_Full", "R14_CB_Full", "R14_POP", "R11_LGB_Full", "R12_XGB_Full", "R12_CB_Full", "R7_LGB", "R7_XGB", "R7_CB")
        if k in by_name
    ]
    pv_list = [by_name[k][0] for k in panel_keys] + [rv0_v, wcp0_v, v14_hv, v17_hv, cp_v, live_v]
    pt_list = [by_name[k][2] for k in panel_keys] + [rv0_t, wcp0_t, v14_ht, v17_ht, cp_t, live_t]
    if has_tg:
        pv_list.extend([tg_v, tg_nh_v])
        pt_list.extend([tg_t, tg_nh_t])
    np.save(OUT / f"val_{a.tag}_panel.npy", np.column_stack(pv_list).astype(np.float32))
    np.save(OUT / f"test_{a.tag}_panel.npy", np.column_stack(pt_list).astype(np.float32))
    # Also export clean 8-col freshness-neutral feed context (`fctx`) for Top-64 Meta-v4 GPU!
    def _build_fctx(sp_m, sp_h, sp_has, sp_cp, sp_panel, sp_ei):
        co_s = np.r_[0, np.cumsum(sp_m, dtype=np.int64)]
        pn_s = sp_panel / np.maximum(sp_panel.std(0, keepdims=True), 1e-4)
        out_f = np.zeros((len(sp_m), 8), dtype=np.float32)
        for fi in range(len(sp_m)):
            s0, e0 = int(co_s[fi]), int(co_s[fi + 1])
            hf = float(sp_h[fi])
            out_f[fi] = [
                np.log1p(hf), 1.0 if hf == 0.0 else 0.0, 1.0 if (1.0 <= hf <= 15.0) else 0.0,
                np.log1p(float(e0 - s0)), float(sp_has[s0:e0].mean()), float(sp_cp[s0:e0].std()),
                float(pn_s[s0:e0].std(axis=1).mean()), float((sp_ei[s0:e0] < 0).mean()),
            ]
        return out_f
    pv_mat = np.column_stack(pv_list).astype(np.float32)
    pt_mat = np.column_stack(pt_list).astype(np.float32)
    np.save(OUT / f"val_{a.tag}_fctx.npy", _build_fctx(m_v, h_v, has_v_m, cp_v, pv_mat, np.load(NN / "val/item_id__embedding_idx.npy")))
    np.save(OUT / f"test_{a.tag}_fctx.npy", _build_fctx(m_t, h_t, has_t_m, cp_t, pt_mat, np.load(NN / "test/item_id__embedding_idx.npy")))
    (OUT / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE {a.tag} in {time.time()-t0:.1f}s! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
