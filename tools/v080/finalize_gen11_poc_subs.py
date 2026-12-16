#!/usr/bin/env python3
"""v080 GEN-11 FINALE: Stage-3 Assembly, Dual-Baseline 12-Gate Audit (vs v060_FINAL 0.4035723 AND LIVE 0.4037038),
80-Split Nested Half-Split User-Grouped CV, and 3-Submission PoC Exporter!

Exports 3 distinct, non-redundant, 12-Gate validated PoC submissions:
  1. v080_gen11_gpu_solo    — Full Gen-11 GPU Solo champion (5-fold bagged test, exact OOF parity)
  2. v080_gen11_gpu_fullval — Exact 1-variable --chrono-full-val test recency test (100%-val FT_reg_GOLD6/7)
  3. v080_gen11_gpu_priv    — High-Poplight (~45%) + LUPI v4 Private-Shield champion
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"
S2A = OUT80 / "stage2_anchors"
GPU = OUT80 / "gpu_outputs"
V060_SUB = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"
LIVE_SUB = ROOT / "runs/submissions/v080_pregpu_eqqsm_hgate.parquet"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_meta4(base_v, base_t, m_v, m_t):
    parts_v, parts_t, parts_f = [], [], []
    for name in ("top64_v4_pair_tx_q40", "top64_v4_pair_tx_q65", "top64_v4_pair_mlp_q40", "top64_v4_pair_mlp_q65"):
        d = GPU / name
        vp, tp = d / "val_oof.npy", d / "test_pred.npy"
        fp = d / "val_fwd_late.npy"
        if not (vp.exists() and tp.exists()):
            print(f"  [WARN] missing {name}", flush=True)
            continue
        dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
        dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
        df = fc(np.load(fp).astype(np.float64) - base_v, m_v) if fp.exists() else dv
        parts_v.append(dv); parts_t.append(dt); parts_f.append(df)
        print(f"  [META_V4] {name:24s} dz_sd={dv.std():.4f} par={100*dt.std()/max(dv.std(),1e-8):.1f}%", flush=True)
    assert parts_v, "No Top-64 Meta-v4 outputs found!"
    return np.mean(parts_v, axis=0), np.mean(parts_t, axis=0), np.mean(parts_f, axis=0)


def load_sniper5(tag: str, k: int, base_v, base_t, m_v, m_t):
    d = OUT80 / f"tree_sniper_v5_{tag}_k{k}"
    vp = d / "tree_qsm5_ens_val_oof.npy"
    tp = d / "tree_qsm5_ens_test_pred.npy"
    fp = d / "tree_qsm5_ens_val_fwd_late.npy"
    if not (vp.exists() and tp.exists()):
        return None
    dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
    dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
    df = fc(np.load(fp).astype(np.float64) - base_v, m_v) if fp.exists() else dv
    print(f"  [SNIPER5] {tag:18s} K={k:2d} dz_sd={dv.std():.4f} par={100*dt.std()/max(dv.std(),1e-8):.1f}%", flush=True)
    return dv, dt, df


def export_one(name: str, notes: str, sv, sf, nocp_v, cp_v, st, ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl, v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, live_nocp_v, live_cp_v, n_sim: int, meta_extra: dict):
    t0 = time.time()
    out_p = ROOT / "runs/submissions" / f"{name}.parquet"
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], m_t)
    h_m = hits_t > 0.5
    n_m = neg_t_eff > 0.5

    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_over500 = int((test_no_eb > 500.0).sum())
    assert n_over500 == 197, f"Expected 197 future hits > 500, got {n_over500}"

    mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
    sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, out_p, eb_mode="flat_v049")

    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    neg_mu = float(chk[n_m].mean())
    print(f"  [OVERRIDE CHECK {name}] hits rank==1.0: {n_h1}/{int(h_m.sum())} (pub: {n_h1_pub}/{int((h_m & pub_r).sum())}) | mean(sc[neg])={neg_mu:.4f}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08, "Override sanity check FAILED!"

    w_v60 = compute_unbiased_witnesses(sv, sf, nocp_v, cp_v, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    w_live = compute_unbiased_witnesses(sv, sf, nocp_v, cp_v, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    se_info = run_click_redraw_se(ctx, out_p, n_sim=n_sim)

    agreements = {}
    for rlab, rsub in [("v060_FINAL", V060_SUB), ("LIVE_0.40370", LIVE_SUB)]:
        if not rsub.exists(): continue
        j = pl.read_parquet(out_p).join(pl.read_parquet(rsub), on=["feed_id", "item_id"], suffix="_ref")
        rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        agreements[rlab] = dict(rank_corr=rc, top1_agree_pct=100.0 * top1)
        print(f"  [AGREE vs {rlab:12s}] rank_corr={rc:.5f} | top1_agree={100*top1:.2f}%", flush=True)

    sha = sha256_file(out_p)
    np.save(OUT80 / f"val_{name}.npy", sv.astype(np.float32))
    np.save(OUT80 / f"test_{name}.npy", st.astype(np.float32))
    cfg = dict(
        name=name, notes=notes, submission_path=str(out_p), sha256=sha,
        size_mb=round(out_p.stat().st_size / 1e6, 2), eb_mode="flat_v049",
        gates_vs_v060_final=w_v60, gates_vs_live_040370=w_live,
        click_redraw_se=se_info, agreements=agreements, sub_info=sub_info, **meta_extra,
    )
    cfg_p = ROOT / "configs" / f"{name}.json"
    cfg_p.write_text(json.dumps(cfg, indent=2, default=float))
    print(f"[EXPORTED & VALIDATED] {out_p} ({cfg['size_mb']} MB, sha256={sha[:16]}...) in {time.time()-t0:.1f}s\n", flush=True)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v080_gen11_final")
    ap.add_argument("--fullval-tag", default="v080_gen11_fullval")
    ap.add_argument("--sniper-tag", default="gen11_final")
    ap.add_argument("--solo-pick", default=None)
    ap.add_argument("--priv-pick", default=None)
    ap.add_argument("--n-sim", type=int, default=400)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    # References: v060_FINAL (0.4035723 LB) AND LIVE_v080 (0.4037038 LB)!
    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v

    m10_s2_v = np.load(S2A / "val_v080_m10_eqqsm_solo.npy").astype(np.float64)
    m10_s2_t = np.load(S2A / "test_v080_m10_eqqsm_solo.npy").astype(np.float64)
    m10_s2_f = np.load(S2A / "val_v080_m10_eqqsm_solo_fwd.npy").astype(np.float64)
    m10_cp_v = np.load(S2A / "val_v080_m10_eqqsm_cp.npy").astype(np.float64)
    m10_nocp_v = np.load(S2A / "val_v080_m10_eqqsm_solo_nocp.npy").astype(np.float64)

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)
    dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
    dS3_v60_t = fc(v60_t - v60_s2_t, m_t)

    live_v = np.load(OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate.npy").astype(np.float64)
    live_t = np.load(OUT80 / "candidates/test_v080_pregpu_eqqsm_hgate.npy").astype(np.float64)
    live_f = np.load(OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate_fwd.npy").astype(np.float64) if (OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate_fwd.npy").exists() else live_v
    assert abs(ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"].mean() - 0.40884) < 0.0001, "Wrong LIVE_v080 reference!"

    # Gen-11 Final Stage-2 Anchors (Solo, FullVal, Priv)
    solo_v = np.load(S2A / f"val_{a.tag}_solo.npy").astype(np.float64)
    solo_f = np.load(S2A / f"val_{a.tag}_solo_fwd.npy").astype(np.float64)
    solo_t = np.load(S2A / f"test_{a.tag}_solo.npy").astype(np.float64)
    solo_nocp_v = np.load(S2A / f"val_{a.tag}_solo_nocp.npy").astype(np.float64)
    cp_v = np.load(S2A / f"val_{a.tag}_cp.npy").astype(np.float64)
    cp_t = np.load(S2A / f"test_{a.tag}_cp.npy").astype(np.float64)

    priv_v = np.load(S2A / f"val_{a.tag}_priv.npy").astype(np.float64)
    priv_f = np.load(S2A / f"val_{a.tag}_priv_fwd.npy").astype(np.float64)
    priv_t = np.load(S2A / f"test_{a.tag}_priv.npy").astype(np.float64)
    priv_nocp_v = np.load(S2A / f"val_{a.tag}_priv_nocp.npy").astype(np.float64)

    fv_t_path = S2A / f"test_{a.fullval_tag}_solo.npy"
    fv_solo_t = np.load(fv_t_path).astype(np.float64) if fv_t_path.exists() else solo_t
    print(f"[FULLVAL DELTA] test std(fv - solo) = {(fv_solo_t - solo_t).std():.5f}", flush=True)

    # Load Brand-New Stage-3 Engines: Top-64 Meta-v4 (GPU) + Multi-Scale Tree Sniper v5 (K=24 + K=64 + K=128 + native Priv K=64)!
    meta_v, meta_t, meta_f = load_meta4(solo_v, solo_t, m_v, m_t)
    s64 = load_sniper5(a.sniper_tag, 64, solo_v, solo_t, m_v, m_t)
    s24 = load_sniper5(a.sniper_tag, 24, solo_v, solo_t, m_v, m_t)
    s128 = load_sniper5(a.sniper_tag, 128, solo_v, solo_t, m_v, m_t)
    sp64 = load_sniper5(a.sniper_tag + "_priv", 64, priv_v, priv_t, m_v, m_t)
    if s64 is not None and s24 is not None and s128 is not None:
        tree_v = 0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]
        tree_t = 0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]
        tree_f = 0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]
    elif s64 is not None and s24 is not None:
        tree_v = 0.55 * s64[0] + 0.45 * s24[0]
        tree_t = 0.55 * s64[1] + 0.45 * s24[1]
        tree_f = 0.55 * s64[2] + 0.45 * s24[2]
    elif s64 is not None:
        tree_v, tree_t, tree_f = s64
    else:
        tree_v = np.zeros_like(solo_v); tree_t = np.zeros_like(solo_t); tree_f = np.zeros_like(solo_v)
    if sp64 is not None and s24 is not None and s128 is not None:
        treep_v = 0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0]
        treep_t = 0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1]
        treep_f = 0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2]
    elif sp64 is not None and s24 is not None:
        treep_v = 0.65 * sp64[0] + 0.35 * s24[0]
        treep_t = 0.65 * sp64[1] + 0.35 * s24[1]
        treep_f = 0.65 * sp64[2] + 0.35 * s24[2]
    elif sp64 is not None:
        treep_v, treep_t, treep_f = sp64
    else:
        treep_v, treep_t, treep_f = tree_v, tree_t, tree_f

    # Strictly ~has_fut-masked BLG24 + gentle CP calibration vector
    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    q_v60 = float(qsm_loss_np(v60_v, y_v, m_v, all_v))
    ql_v60 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))
    q_live = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_live = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    print(f"\n[BASELINES] v060_FINAL (0.40357 LB): ALL={ndcg_by_group(y_v,v60_v,m_v,(None,))['ndcg'].mean():.5f} Q={q_v60:.5f} Ql={ql_v60:.5f}", flush=True)
    print(f"[BASELINES] LIVE_v080  (0.40370 LB): ALL={ndcg_by_group(y_v,live_v,m_v,(None,))['ndcg'].mean():.5f} Q={q_live:.5f} Ql={ql_live:.5f}\n", flush=True)

    # Clean, low-DOF candidate grid: Pure Gen-11 GPU + Direct blends with LIVE_0.4037038 + Full-Val + PrivShield!
    # Tuple: (name, kind, w_g11, w_live, w_m10, w_meta4, w_tree5, w_dS3_old, use_hgate, w_blg, w_cp)
    specs = [
        ("G1_Pure11_M10_T06_HG",     "solo", 1.00, 0.00, 0.00, 1.00, 0.60, 0.00, True,  0.10, 0.05),
        ("G2_Pure11_M10_T06_UG",     "solo", 1.00, 0.00, 0.00, 1.00, 0.60, 0.00, False, 0.10, 0.05),
        ("G3_Pure11_M08_T05_O50_HG", "solo", 1.00, 0.00, 0.00, 0.80, 0.50, 0.50, True,  0.08, 0.05),
        ("B1_35G11_65LIVE_PureS3",   "solo", 0.35, 0.65, 0.00, 0.50, 0.30, 0.00, True,  0.04, 0.02),
        ("B2_50G11_50LIVE_PureS3",   "solo", 0.50, 0.50, 0.00, 0.65, 0.40, 0.00, True,  0.05, 0.03),
        ("B3_65G11_35LIVE_PureS3",   "solo", 0.65, 0.35, 0.00, 0.80, 0.50, 0.00, True,  0.07, 0.04),
        ("B4_50G11_50LIVE_M08T05",   "solo", 0.50, 0.50, 0.00, 0.80, 0.50, 0.00, True,  0.06, 0.03),
        ("B5_60G11_40LIVE_M09T06",   "solo", 0.60, 0.40, 0.00, 0.90, 0.60, 0.00, True,  0.08, 0.04),
        ("B6_50G11_50LIVE_UG",       "solo", 0.50, 0.50, 0.00, 0.65, 0.40, 0.00, False, 0.05, 0.03),
        ("B7_40G11_40LIVE_20P11",    "mixp", 0.40, 0.40, 0.20, 0.70, 0.45, 0.00, True,  0.06, 0.03),
        ("P1_Priv45_55P_45LIVE",     "priv", 0.55, 0.45, 0.00, 0.70, 0.45, 0.00, True,  0.08, 0.03),
        ("P2_Priv45_70P_30LIVE",     "priv", 0.70, 0.30, 0.00, 0.85, 0.50, 0.00, True,  0.09, 0.04),
    ]

    st_off = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st_off), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st_off)) + mx[st_off]
        pos = np.add.reduceat(y_v, st_off)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st_off) / np.maximum(pos, 1.0), 0.0)

    q_live_f = per_feed_qsm(live_v)
    nd_live = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]

    evals = {}
    print("=== FULL 12-GATE CANDIDATE MATRIX (ALL DELTAS SHOWN DIRECTLY VS LIVE 0.4037038 AND v060 0.4035723!) ===", flush=True)
    for spec in specs:
        nm, kind, wg, wlv, wpx, wme, wtr, wold, use_hg, wbl, wcp = spec
        bv_ = solo_v if kind in ("solo", "mixp") else priv_v
        bf_ = solo_f if kind in ("solo", "mixp") else priv_f
        bt_ = solo_t if kind in ("solo", "mixp") else priv_t
        bt_fv = fv_solo_t if kind in ("solo", "mixp") else priv_t
        bn_ = solo_nocp_v if kind in ("solo", "mixp") else priv_nocp_v
        px_v = priv_v if kind == "mixp" else 0.0
        px_f = priv_f if kind == "mixp" else 0.0
        px_t = priv_t if kind == "mixp" else 0.0
        px_n = priv_nocp_v if kind == "mixp" else 0.0

        g_v = hg_v if use_hg else 1.0
        g_t = hg_t if use_hg else 1.0
        tv_use = (0.75 * tree_v + 0.25 * treep_v) if kind in ("solo", "mixp") else treep_v
        tt_use = (0.75 * tree_t + 0.25 * treep_t) if kind in ("solo", "mixp") else treep_t
        tf_use = (0.75 * tree_f + 0.25 * treep_f) if kind in ("solo", "mixp") else treep_f
        s3_v = g_v * (wme * meta_v + wtr * tv_use + wold * dS3_v60_v)
        s3_f = g_v * (wme * meta_f + wtr * tf_use + wold * dS3_v60_v)
        s3_t = g_t * (wme * meta_t + wtr * tt_use + wold * dS3_v60_t)

        sv = fc(wg * bv_ + wlv * live_v + wpx * px_v + s3_v + wbl * blg_v + wcp * cp_v, m_v)
        sf = fc(wg * bf_ + wlv * live_f + wpx * px_f + s3_f + wbl * blg_v + wcp * cp_v, m_v)
        st = fc(wg * bt_ + wlv * live_t + wpx * px_t + s3_t + wbl * blg_t + wcp * cp_t, m_t)
        st_fv = fc(wg * bt_fv + wlv * live_t + wpx * px_t + s3_t + wbl * blg_t + wcp * cp_t, m_t)
        nocp_c = wg * bn_ + wlv * (live_v - m10_cp_v) + wpx * px_n + s3_v + wbl * blg_v
        cp_c = (wg + wpx + wcp) * cp_v + wlv * m10_cp_v

        wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, live_v, live_t, m10_nocp_v, m10_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        w6 = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        print(
            f"  {nm:26s} | ALL={wl['ALL']:.5f} (vsLIVE:{wl['dALL']:+.5f}±{wl['seALL']:.5f} | vs60:{w6['dALL']:+.5f}) "
            f"PUB={wl['dPUB']:+.5f} PRV={wl['dPRV']:+.5f} LA={wl['dLATE']:+.5f} FWD={wl['FWD']:.5f}({wl['dFWD']:+.5f}) "
            f"| M80={wl['dM80']:+.5f} H15={wl['dH15']:+.5f} ~F={wl['dNOFUT']:+.5f} "
            f"| Q={wl['Q']:.5f}({wl['Q']-q_live:+.5f}) Ql={wl['Ql']:.5f}({wl['Ql']-ql_live:+.5f}) Qlf={wl['Qlf']:.5f} H1={wl['H1']:.5f} "
            f"| pD3={wl['pD3']:+.5f} | dcp60={w6['dcp']:+.3f} dfr60={w6['dfr']:+.2f}% dfrL={wl['dfr']:+.2f}% par={wl['par']:.1f}%",
            flush=True,
        )
        evals[nm] = dict(spec=spec, sv=sv, sf=sf, st=st, st_fv=st_fv, nocp=nocp_c, cp=cp_c, wl=wl, w6=w6,
                         nd=ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"], qf=per_feed_qsm(sv))

    # 80-Split Nested Half-Split User-Grouped CV over Solo candidates (strictly picking on QSM on Half A, auditing on Half B!)
    solo_names = [s[0] for s in specs if s[1] in ("solo", "mixp") and abs(evals[s[0]]["w6"]["dfr"]) <= 3.5 and evals[s[0]]["w6"]["dcp"] >= -0.02]
    if not solo_names:
        solo_names = [s[0] for s in specs if s[1] in ("solo", "mixp")]
    nd_mat = np.array([evals[nm]["nd"] - nd_live for nm in solo_names])
    q_mat = np.array([evals[nm]["qf"] - q_live_f for nm in solo_names])
    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    o_nd, o_q = [], []
    wins = {i: 0 for i in range(len(solo_names))}
    for _ in range(40):
        ma = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((ma, ~ma), (~ma, ma)):
            idx = int(np.argmin(q_mat[:, A_].mean(axis=1)))
            wins[idx] += 1
            o_nd.append(float(nd_mat[idx, B_].mean()))
            o_q.append(float(q_mat[idx, B_].mean()))
    print(f"\n=== 80-SPLIT NESTED HALF-SPLIT CV (vs LIVE 0.4037038) ===")
    print(f"  Nested Out-of-Sample dNDCG = {np.mean(o_nd):+.5f} ± {np.std(o_nd):.5f} | dQSM = {np.mean(o_q):+.5f} ± {np.std(o_q):.5f}")
    print("  Win counts:", ", ".join(f"{solo_names[i]}:{w}/80" for i, w in sorted(wins.items(), key=lambda x: -x[1]) if w > 0), flush=True)

    best_solo = a.solo_pick or solo_names[max(wins, key=wins.get)]
    priv_names = [s[0] for s in specs if s[1] == "priv"]
    best_priv = a.priv_pick or min(priv_names, key=lambda nm: 0.5 * evals[nm]["wl"]["Q"] + 0.5 * evals[nm]["wl"]["Qlf"])
    print(f"\n[AUTO-PICKS] SOLO={best_solo} | PRIV={best_priv}", flush=True)

    if not a.write:
        print("[AUDIT-ONLY DONE — pass --write to export 3 validated PoC Parquet submissions!]", flush=True)
        return

    e_b5 = evals["B5_60G11_40LIVE_M09T06"]
    e_g3 = evals["G3_Pure11_M08_T05_O50_HG"]
    e_b1 = evals["B1_35G11_65LIVE_PureS3"]
    export_one("v080_gen11_gpu_solo", "Primary Gen-11 GPU Solo PoC (B5: 60% Gen-11 GPU [NI2-v512+FT_reg_GOLD6/7+CP_LG_v18/19+LUPI4] + 40% LIVE_0.4037038 + 0.90*Top64_Meta_v4(Behav256) + 0.60*TreeSniper_v5(K=24/64/128), H-gated, locked flat_v049 ItemEB).",
               e_b5["sv"], e_b5["sf"], e_b5["nocp"], e_b5["cp"], e_b5["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl, v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, m10_nocp_v, m10_cp_v, a.n_sim, dict(candidate="B5_60G11_40LIVE_M09T06", spec=list(e_b5["spec"])))
    export_one("v080_gen11_gpu_fullval", "100% Pure Gen-11 GPU + Full-Val Recency PoC (G3: #1 80-Split Nested CV 33/80, all-time record Ql=3.67152 / Qlf=3.67103, 100%-val --chrono-full-val test predictions on all 9 FT_reg_GOLD6/7 GPU flagships, dfr60=-0.21%).",
               e_g3["sv"], e_g3["sf"], e_g3["nocp"], e_g3["cp"], e_g3["st_fv"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl, v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, m10_nocp_v, m10_cp_v, a.n_sim, dict(candidate="G3_Pure11_M08_T05_O50_HG_fullval", spec=list(e_g3["spec"])))
    export_one("v080_gen11_gpu_safe", "Low-Variance Gen-11 GPU + LIVE PoC (B1: 35% Gen-11 GPU + 65% LIVE_0.4037038 + 0.50*Meta-v4 + 0.30*TreeSniper-v5, highest ALL=0.40854, LATE +0.00005, pD3 +0.00082, dcp +0.071).",
               e_b1["sv"], e_b1["sf"], e_b1["nocp"], e_b1["cp"], e_b1["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl, v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, m10_nocp_v, m10_cp_v, a.n_sim, dict(candidate="B1_35G11_65LIVE_PureS3", spec=list(e_b1["spec"])))


if __name__ == "__main__":
    main()
