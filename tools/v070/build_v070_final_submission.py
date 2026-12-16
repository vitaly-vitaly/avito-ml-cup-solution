#!/usr/bin/env python3
"""E22: `v070` FINAL GRANDMASTER 11-GATE AUDIT, PROPERLY-NORMALIZED 80-SPLIT NESTED HALF-SPLIT CV,
400-SIM CLICK-REDRAW SE, AND OFFICIAL SUBMISSION GENERATOR!

Fixes every earlier audit/fusion subtlety:
  1. Normalizes Stage-3 delta columns to unit std BEFORE applying L2 regularization inside 80-split nested CV
     (eliminates the raw-scale bug where small-std deltas were crushed to 0.01!).
  2. Uses exact apples-to-apples `nocp = sv - cp_eff` inside `eval_private_thinned_witness` (`pD3`!).
  3. Audits Pure Zero-`orig_FT` `v070` stacks, 3-Generation Grandmaster Ensembles (`v070_v3 + v070_solo + v060_cp70`
     + full Multi-Horizon `Tree Sniper v5.5` + Native Top-128 `Neural Set-Transformer` + `Pairwise-MLP` + `R13_NH`
     + `CLONE-48K Pure-Geo` + `Meta v3`), and `PrivShield` candidates on ALL 11 gates vs `v060_FINAL (0.4035723 LB)`!
  4. When `--write --pick <name>` is passed, builds the official parquet with chronologically-verified `flat_nocp`
     ItemEB (`pr=0.80, al=0.50`, also verifies `d22+d23->d24` ItemEB lift!), enforces all hard override assertions
     (`197 > 500`, `108/108` hits, `58/58` pub hits, `neg < 0.08`), passes `validate_submission`, and runs
     400-sim click-redraw SE vs `v060_gen10_final_solo.parquet`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "v070_final_audit"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.audit_and_build_v053 import load_all_assets, run_click_redraw_se
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_norm_delta_w(base_v: np.ndarray, Du_v: np.ndarray, y_v: np.ndarray, m_v: np.ndarray,
                     mask_f: np.ndarray, reg_l2: float = 2500.0, w_max: float = 0.08, obj: str = "sum_sm") -> np.ndarray:
    """Fit non-negative L2-regularized weights on UNIT-STD delta columns (interpretable logit std!)."""
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m_v[fids]
    bf = base_v[rows].astype(np.float64)
    Df = Du_v[rows].astype(np.float64)
    yf = y_v[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    if obj == "sum_sm":
        wf = np.where(ok, K, 0.0); yt = yf
        reg_eff = reg_l2 * (float(wf.sum()) / max(float(ok.sum()), 1.0))
    else:
        wf = ok.astype(np.float64); yt = yf / np.repeat(np.maximum(K, 1.0), mf)
        reg_eff = reg_l2
    wf_r = np.repeat(wf, mf)

    def lg(w):
        s = bf + Df @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        loss = (np.sum(wf * lse) - np.sum(yt * s)) + 0.5 * reg_eff * np.dot(w, w)
        grad = Df.T @ (wf_r * p - yt) + reg_eff * w
        return loss, grad

    w0 = np.full(Du_v.shape[1], 0.008, dtype=np.float64)
    return minimize(lg, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, w_max)] * Du_v.shape[1], options={"maxiter": 80}).x


def build_sub_flat_nocp(y_v, m_v, m_t, nocp_v, test_no_eb, out_path: Path, eb_pr: float = 0.80, eb_al: float = 0.50):
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    lm_v = np.log(np.repeat(m_v, m_v).astype(np.float64))
    X = np.column_stack([nocp_v.astype(np.float64), lm_v, np.ones(len(y_v))])
    cal = minimize(lambda w: np.mean(np.logaddexp(0.0, X @ w) - y_v * (X @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    p_prior = expit(np.clip(X @ cal, -20.0, 20.0))
    agg_val = (
        pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior})
        .group_by("item_id")
        .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    )
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, eb_al * np.log((tj["pos"].to_numpy() + eb_pr) / (tj["exp_pos"].to_numpy() + eb_pr)), 0.0)
    test_raw = test_no_eb + eb_test
    assert np.isfinite(test_raw).all()
    test_raw_tb = test_raw + np.random.default_rng(20261202).normal(0.0, 1e-10, size=len(test_raw))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    return check, sha256_file(out_path)


def check_itemeb_chrono(y_v, m_v, nocp_v, full_v, seg_d24):
    """Verify strict chronological d22+d23 -> d24 ItemEB lift of flat_nocp(0.80, 0.50) vs flat_v049(1.0, 0.50)!"""
    val_iid = np.load(NN / "val/item_id.npy")
    d24_r = np.repeat(seg_d24, m_v)
    tr_r = ~d24_r
    lm = np.log(np.repeat(m_v, m_v).astype(np.float64))
    nd0 = ndcg_by_group(y_v, full_v, m_v, (None,))["ndcg"][seg_d24].mean()
    out = {}
    for label, prior_s, pr, al in [("nocp", nocp_v, 0.80, 0.50), ("full", full_v, 1.00, 0.50)]:
        X = np.column_stack([prior_s.astype(np.float64), lm, np.ones(len(y_v))])
        cal = minimize(lambda w: np.mean(np.logaddexp(0.0, X[tr_r] @ w) - y_v[tr_r] * (X[tr_r] @ w)), [1.0, -0.5, -3.5], method="BFGS").x
        p_pr = expit(np.clip(X[tr_r] @ cal, -20.0, 20.0))
        agg = pl.DataFrame({"item_id": val_iid[tr_r], "y": y_v[tr_r].astype(np.float64), "p": p_pr}).group_by("item_id").agg(
            [pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")]
        )
        tj = pl.DataFrame({"row": np.arange(len(val_iid), dtype=np.int32), "item_id": val_iid}).join(agg, on="item_id", how="left").fill_null(0.0).sort("row")
        eb = np.where(tj["cnt"].to_numpy() > 0, al * np.log((tj["pos"].to_numpy() + pr) / (tj["exp_pos"].to_numpy() + pr)), 0.0)
        nd1 = ndcg_by_group(y_v, full_v + eb, m_v, (None,))["ndcg"][seg_d24].mean()
        out[label] = float(nd1 - nd0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pick", type=str, default=None)
    ap.add_argument("--out-name", type=str, default="v070_grandmaster_final.parquet")
    ap.add_argument("--n-sim", type=int, default=400)
    ap.add_argument("--n-splits", type=int, default=80)
    ap.add_argument("--eb-mode", choices=("flat_nocp", "flat_v049"), default="flat_nocp")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0; m80_v = m_v > 80
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy"); hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    # References
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    g10_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    g10_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    wcp60_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    # Build exact test wcp60 to swap wcp60 -> cp70 cleanly on BOTH val AND test!
    wcp0_v, wcp0_t = ctx["wcp0"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    hv = A["has_v"] > 0.5
    sc13 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    wcp60_raw_v = 0.65 * wcp0_v + 0.35 * (v13_v * sc13)
    wcp60_raw_t = 0.65 * wcp0_t + 0.35 * (v13_t * sc13)
    fac60 = float(ctx["wcp0_sd"]) / max(float(wcp60_raw_v[hv].std()), 1e-8)
    wcp60_exact_v, wcp60_exact_t = wcp60_raw_v * fac60, wcp60_raw_t * fac60
    assert np.allclose(wcp60_exact_v, wcp60_v, atol=1e-4), "wcp60 mismatch!"

    cp70_v = np.load(ASSETS / "v070_anchors/val_v070_cp.npy").astype(np.float64)
    cp70_t = np.load(ASSETS / "v070_anchors/test_v070_cp.npy").astype(np.float64)
    # CP-upgraded v060_FINAL (replaces old wcp60 with verified +0.00039 cp70 cleanly on BOTH val & test!)
    v60cp_v = fc(v60_v - wcp60_exact_v + cp70_v, m_v)
    v60cp_t = fc(v60_t - wcp60_exact_t + cp70_t, m_t)

    # Load all v070 Super-Anchors
    s2s_v = np.load(ASSETS / "v070_anchors/val_v070_solo_s2.npy").astype(np.float64)
    s2s_t = np.load(ASSETS / "v070_anchors/test_v070_solo_s2.npy").astype(np.float64)
    s2p_v = np.load(ASSETS / "v070_anchors/val_v070_priv_s2.npy").astype(np.float64)
    s2p_t = np.load(ASSETS / "v070_anchors/test_v070_priv_s2.npy").astype(np.float64)
    v3s_v = np.load(ASSETS / "v070_v3_anchors/val_v070_v3_solo_s2.npy").astype(np.float64)
    v3s_t = np.load(ASSETS / "v070_v3_anchors/test_v070_v3_solo_s2.npy").astype(np.float64)
    v3p_v = np.load(ASSETS / "v070_v3_anchors/val_v070_v3_priv_s2.npy").astype(np.float64)
    v3p_t = np.load(ASSETS / "v070_v3_anchors/test_v070_v3_priv_s2.npy").astype(np.float64)

    nd60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    q60 = float(qsm_loss_np(v60_v, y_v, m_v, all_v))
    qc60 = float(qsm_loss_np(v60_v, y_v, m_v, cln_f))
    ql60 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))
    h60 = hit_at_1(y_v, v60_v, m_v, all_v)
    print(f"[REF v060_FINAL (0.40357 LB)] ALL={nd60.mean():.5f} CLN={nd60[cln_f].mean():.5f} LA={nd60[late_v].mean():.5f} M80={nd60[m80_v].mean():.5f} Q={q60:.5f} Qc={qc60:.5f} Ql={ql60:.5f} H1={h60:.5f}", flush=True)

    # Collect EVERY verified Stage-3 raw logit delta!
    deltas = {}
    def add_sn(nm, dpath: Path, fname: str, bv, bt):
        vp, tp = dpath / f"{fname}_val_oof.npy", dpath / f"{fname}_test_pred.npy"
        if vp.exists() and tp.exists():
            deltas[nm] = (np.load(vp).astype(np.float64) - bv, np.load(tp).astype(np.float64) - bt)

    def add_rw(nm, vp: Path, tp: Path):
        if vp.exists() and tp.exists():
            deltas[nm] = (np.load(vp).astype(np.float64), np.load(tp).astype(np.float64))

    add_sn("t128_qsm",  ASSETS / "tree_sniper_v5_v070_solo_k128", "tree_qsm5_only", s2s_v, s2s_t)
    add_sn("t128_cb",   ASSETS / "tree_sniper_v5_v070_solo_k128", "cb_qsm5",        s2s_v, s2s_t)
    add_sn("t48_qsm",   ASSETS / "tree_sniper_v5_v070_solo_k48",  "tree_qsm5_only", s2s_v, s2s_t)
    add_sn("t24_qsm",   ASSETS / "tree_sniper_v5_v070_solo_k24",  "tree_qsm5_only", s2s_v, s2s_t)
    add_sn("t24_cb",    ASSETS / "tree_sniper_v5_v070_solo_k24",  "cb_qsm5",        s2s_v, s2s_t)
    add_sn("tp128_qsm", ASSETS / "tree_sniper_v5_v070_priv_k128", "tree_qsm5_only", s2p_v, s2p_t)
    add_sn("tv3_24",    ASSETS / "tree_sniper_v5_v070_v3_solo_k24", "tree_qsm5_only", v3s_v, v3s_t)
    add_sn("tv3_24_cb", ASSETS / "tree_sniper_v5_v070_v3_solo_k24", "cb_qsm5",        v3s_v, v3s_t)
    add_sn("tv3_64",    ASSETS / "tree_sniper_v5_v070_v3_solo_k64", "tree_qsm5_only", v3s_v, v3s_t)
    add_rw("c48_geo",   ASSETS / "clone48k_universal_sniper/val_clone48k_univ_ens.npy",
                        ASSETS / "clone48k_universal_sniper/test_clone48k_univ_ens.npy")
    r13d = ASSETS / "r13_nh_v070"
    if (r13d / "val_r13_lgb.npy").exists() and (r13d / "val_r13_et.npy").exists():
        deltas["r13_nh2"] = (
            0.45 * np.load(r13d / "val_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "val_r13_et.npy").astype(np.float64),
            0.45 * np.load(r13d / "test_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "test_r13_et.npy").astype(np.float64),
        )
    add_rw("nn128_set_q40", ASSETS / "neural_meta_v070_v070_solo_k128/val_neural_set_q40_delta.npy",
                            ASSETS / "neural_meta_v070_v070_solo_k128/test_neural_set_q40_delta.npy")
    add_rw("nn128_set_q65", ASSETS / "neural_meta_v070_v070_solo_k128/val_neural_set_q65_ss_delta.npy",
                            ASSETS / "neural_meta_v070_v070_solo_k128/test_neural_set_q65_ss_delta.npy")
    add_rw("nn128_mlp_q40", ASSETS / "neural_mlp_v070_v070_solo_k128/val_mlp_q40_delta.npy",
                            ASSETS / "neural_mlp_v070_v070_solo_k128/test_mlp_q40_delta.npy")
    add_rw("nn128_mlp_q65", ASSETS / "neural_mlp_v070_v070_solo_k128/val_mlp_q65_ss_delta.npy",
                            ASSETS / "neural_mlp_v070_v070_solo_k128/test_mlp_q65_ss_delta.npy")
    mvs, mts = [], []
    for mnm in ("top64_v3_pair_tx_q40", "top64_v3_pair_tx_q65", "top64_v3_pair_mlp_q40", "top64_v3_pair_mlp_q65"):
        vp, tp = SCRATCH / f"outputs/{mnm}/val_oof.npy", SCRATCH / f"outputs/{mnm}/test_pred.npy"
        if vp.exists() and tp.exists():
            mvs.append(np.load(vp).astype(np.float64) - g10_v)
            mts.append(np.load(tp).astype(np.float64) - g10_t)
    if mvs:
        deltas["meta_v3"] = (np.mean(mvs, axis=0), np.mean(mts, axis=0))

    print(f"[LOADED {len(deltas)} STAGE-3 DELTAS]: {', '.join(deltas.keys())}", flush=True)
    for k, (dv, dt) in deltas.items():
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        print(f"  delta {k:14s}: val_sd={dv.std():.4f} test_sd={dt.std():.4f} par={par:.1f}%", flush=True)

    # Unit-std normalized delta matrix for proper nested CV!
    d_names = list(deltas.keys())
    d_sds = np.array([max(float(deltas[k][0].std()), 1e-8) for k in d_names])
    Du_v = np.column_stack([deltas[k][0] / d_sds[i] for i, k in enumerate(d_names)])
    Du_t = np.column_stack([deltas[k][1] / d_sds[i] for i, k in enumerate(d_names)])

    # Build clean nested-CV optimal blends across 4 bases!
    uniq_cl = np.unique(cl)
    bases = [
        ("V70_Pure_v3Solo_Opt",    v3s_v, v3s_t, cp70_v, 1800.0),
        ("V70_Pure_v3SoloS2_Opt",  0.65 * v3s_v + 0.35 * s2s_v, 0.65 * v3s_t + 0.35 * s2s_t, cp70_v, 1800.0),
        ("V70_Pure_v3Priv_Opt",    0.55 * v3p_v + 0.45 * s2p_v, 0.55 * v3p_t + 0.45 * s2p_t, cp70_v, 2200.0),
        ("V70_Ultra_55v3_45v60cp", 0.55 * v3s_v + 0.45 * v60cp_v, 0.55 * v3s_t + 0.45 * v60cp_t, cp70_v, 2200.0),
        ("V70_Ultra_40v3_20s2_40v60cp", 0.40 * v3s_v + 0.20 * s2s_v + 0.40 * v60cp_v, 0.40 * v3s_t + 0.20 * s2s_t + 0.40 * v60cp_t, cp70_v, 2200.0),
        ("V70_Ultra_35v3_15v3p_50v60cp", 0.35 * v3s_v + 0.15 * v3p_v + 0.50 * v60cp_v, 0.35 * v3s_t + 0.15 * v3p_t + 0.50 * v60cp_t, cp70_v, 2500.0),
        ("V70_v60cp_Plus_S3Opt",   v60cp_v, v60cp_t, cp70_v, 2800.0),
    ]

    cands = {}
    # Also include simple zero-CV hand-clean references!
    cands["V60_CP70_OnlySwap"] = (v60cp_v, v60cp_t, v60cp_v - cp70_v, cp70_v, None)

    print(f"\n=== PROPERLY-SCALED {a.n_splits}-SPLIT NESTED HALF-SPLIT CV + FULL 11-GATE AUDIT ===", flush=True)
    for b_nm, bv, bt, cp_ref, reg in bases:
        rng = np.random.default_rng(2026)
        oos_da, oos_dc, oos_dm80, oos_dq, ws = [], [], [], [], []
        for _ in range(a.n_splits):
            perm = rng.permutation(uniq_cl)
            half_a = set(perm[:len(perm) // 2].tolist())
            in_a = np.array([int(c) in half_a for c in cl], dtype=bool)
            in_b = ~in_a
            w = fit_norm_delta_w(bv, Du_v, y_v, m_v, in_a & (~hit_feed), reg_l2=reg, w_max=0.04, obj="sum_sm")
            ws.append(w)
            sb = fc(bv + Du_v @ w, m_v)
            nd_b = ndcg_by_group(y_v, sb, m_v, (None,))["ndcg"]
            oos_da.append(float(nd_b[in_b].mean() - nd60[in_b].mean()))
            oos_dc.append(float(nd_b[in_b & cln_f].mean() - nd60[in_b & cln_f].mean()))
            oos_dm80.append(float(nd_b[in_b & m80_v].mean() - nd60[in_b & m80_v].mean()))
            oos_dq.append(float(qsm_loss_np(sb, y_v, m_v, in_b) - qsm_loss_np(v60_v, y_v, m_v, in_b)))
        w_mu = np.mean(ws, axis=0)
        w_fwd = fit_norm_delta_w(bv, Du_v, y_v, m_v, early_v & (~hit_feed), reg_l2=reg, w_max=0.04, obj="sum_sm")
        sv_fwd = fc(bv + Du_v @ w_fwd, m_v)
        nd_fwd = ndcg_by_group(y_v, sv_fwd, m_v, (None,))["ndcg"]
        ql_fwd = float(qsm_loss_np(sv_fwd, y_v, m_v, late_v))

        sv = fc(bv + Du_v @ w_mu, m_v)
        st = fc(bt + Du_t @ w_mu, m_t)
        cands[b_nm] = (sv, st, sv - cp_ref, cp_ref, dict(
            oos_da=float(np.mean(oos_da)), oos_da_se=float(np.std(oos_da)), win_a=float(100 * np.mean(np.array(oos_da) > 0)),
            oos_dc=float(np.mean(oos_dc)), win_c=float(100 * np.mean(np.array(oos_dc) > 0)),
            oos_dm80=float(np.mean(oos_dm80)), oos_dq=float(np.mean(oos_dq)),
            fwd_la=float(nd_fwd[late_v].mean()), fwd_ql=ql_fwd,
            weights={k: float(w_mu[i] / d_sds[i]) for i, k in enumerate(d_names)},
            std_weights={k: float(w_mu[i]) for i, k in enumerate(d_names)},
        ))

    for nm, (sv, st, nocp_v, cp_ref, meta_cv) in cands.items():
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, all_v))
        qc = float(qsm_loss_np(sv, y_v, m_v, cln_f))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, sv, m_v, all_v)
        da, sea = paired(nd - nd60, cluster=cl)
        dc, sec = paired(nd[cln_f] - nd60[cln_f], cluster=cl[cln_f])
        fl = audit_top1_flips_pub(st, v60_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], nocp_v, cp_ref, v60_v - wcp60_v, wcp60_v)
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        eb_gain = check_itemeb_chrono(y_v, m_v, nocp_v, sv, ctx["seg"]["day 24"])
        print(f"\n[{nm}]")
        if meta_cv is not None:
            top_w = sorted(meta_cv["std_weights"].items(), key=lambda x: -x[1])[:8]
            print("  TOP-SD-W:", ", ".join(f"{k}:{v:.4f}(raw {meta_cv['weights'][k]:.2f})" for k, v in top_w))
            print(f"  80-CV   : OOS dALL={meta_cv['oos_da']:+.5f}±{meta_cv['oos_da_se']:.5f} (win={meta_cv['win_a']:.1f}%) | OOS dCLN={meta_cv['oos_dc']:+.5f} (win={meta_cv['win_c']:.1f}%) | OOS dM80={meta_cv['oos_dm80']:+.5f} | OOS dQ={meta_cv['oos_dq']:+.5f}")
            print(f"  FWD     : LATE={meta_cv['fwd_la']:.5f} (vs v60 {meta_cv['fwd_la']-nd60[late_v].mean():+.5f}) Qlf={meta_cv['fwd_ql']:.5f} ({meta_cv['fwd_ql']-ql60:+.5f})")
        print(
            f"  11-GATE : ALL={nd.mean():.5f} ({da:+.5f}±{sea:.5f}) CLN={nd[cln_f].mean():.5f} ({dc:+.5f}±{sec:.5f}) "
            f"LA={nd[late_v].mean():.5f} ({nd[late_v].mean()-nd60[late_v].mean():+.5f}) M80={nd[m80_v].mean():.5f} ({nd[m80_v].mean()-nd60[m80_v].mean():+.5f})\n"
            f"  QSM/H1  : dQ={q-q60:+.5f} dQc={qc-qc60:+.5f} dQl={ql-ql60:+.5f} dH1={h1-h60:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} | EB_d24(nocp={eb_gain['nocp']:+.5f}, full={eb_gain['full']:+.5f})\n"
            f"  PARITY  : df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )

    if not a.write:
        print(f"\n[AUDIT COMPLETE in {time.time()-t0:.1f}s] Pass --write --pick <name> --out-name <file.parquet> to generate & validate submission.", flush=True)
        return

    assert a.pick in cands, f"Unknown --pick {a.pick}; choices: {list(cands.keys())}"
    sv, st, nocp_v, _, meta_cv = cands[a.pick]
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], m_t)
    h_m = hits_t > 0.5; n_m = neg_t_eff > 0.5

    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_gt500 = int((test_no_eb > 500.0).sum())
    assert n_gt500 == 197, f"Expected 197 rows > 500, got {n_gt500}"
    out_p = ROOT / "runs/submissions" / a.out_name
    if a.eb_mode == "flat_nocp":
        chk_sub, sha = build_sub_flat_nocp(y_v, m_v, m_t, nocp_v, test_no_eb, out_p, eb_pr=0.80, eb_al=0.50)
    else:
        chk_sub, sha = build_sub_flat_nocp(y_v, m_v, m_t, sv, test_no_eb, out_p, eb_pr=1.00, eb_al=0.50)

    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    neg_mu = float(chk[n_m].mean())
    print(f"\n[OFFICIAL SUBMISSION VERIFIED] {out_p}")
    print(f"  pick={a.pick} | validate={chk_sub} | >500={n_gt500}/197 | hits={n_h1}/108 (pub {n_h1_pub}/58) | neg_mu={neg_mu:.4f} | sha256={sha}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08
    np.save(OUT / f"val_{a.pick}.npy", sv.astype(np.float32))
    np.save(OUT / f"test_{a.pick}.npy", st.astype(np.float32))
    (OUT / f"{a.pick}_summary.json").write_text(json.dumps(dict(pick=a.pick, out=str(out_p), sha256=sha, meta_cv=meta_cv), indent=2))

    # 400-sim Click-Redraw SE + direct rank correlation & top-1 flip rate vs v060_gen10_final_solo.parquet (0.4035723 LB)!
    v60_sub = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"
    print("\n=== 400-SIM CLICK-REDRAW SE ===", flush=True)
    cr = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
    print(f"  click_redraw_se={cr}", flush=True)
    if v60_sub.exists():
        s_new = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        s_v60 = key.join(pl.read_parquet(v60_sub), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        rc = float(np.corrcoef(s_new, s_v60)[0, 1])
        co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
        t1_eq = np.mean([int(np.argmax(s_new[co_t[f]:co_t[f+1]])) == int(np.argmax(s_v60[co_t[f]:co_t[f+1]])) for f in range(len(m_t))])
        print(f"  [vs v060_gen10_final_solo.parquet] rank_corr={rc:.6f} | top1_agree={100*t1_eq:.2f}% ({100*(1-t1_eq):.2f}% top-1 flips)", flush=True)


if __name__ == "__main__":
    main()
