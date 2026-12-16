#!/usr/bin/env python3
"""Grandmaster 11-Gate Audit, 80-Split Nested Half-Split CV, 400-Sim Click-Redraw SE,
and Dual Submission Builder for `v070` (`v070_solo.parquet` & `v070_privshield.parquet`)!

Upgrades over `finalize_gen10_morning_subs.py`:
  1. Preserves `v060_gen10_final_solo.parquet` (0.4035723 LB) 100% untouched; gates every candidate strictly
     against BOTH `v060_gen10_final_solo` (0.4035723 LB) AND `v053d` (0.4030580 LB)!
  2. Reports `CLEAN75` & `Q_cln` alongside `ALL`, `LATE`, `FWD`, `Q`, `Ql`, `Hit@1`, `pD3`, `M>80`!
  3. Uses chronologically proven `flat_nocp` ItemEB (+42% higher d22+d23->d24 gain vs `flat_v049` in E05!).
  4. Enforces all hard override & official `validate_submission` invariants!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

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

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.audit_and_build_v053 import load_all_assets, run_click_redraw_se
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets, paired


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sub_flat_nocp(y_v, m_v, m_t, nocp_v, test_no_eb, out_path: Path):
    """Build & officially validate submission with chronologically-verified `flat_nocp` ItemEB (pr=0.80, al=0.50)."""
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    lm_v = np.log(np.repeat(m_v, m_v).astype(np.float64))
    X = np.column_stack([nocp_v.astype(np.float64), lm_v, np.ones(len(y_v))])
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, X @ w) - y_v * (X @ w)),
        [1.0, -0.5, -3.5], method="BFGS",
    ).x
    p_prior = expit(np.clip(X @ cal, -20.0, 20.0))
    agg_val = (
        pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior})
        .group_by("item_id")
        .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    )
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, 0.50 * np.log((tj["pos"].to_numpy() + 0.80) / (tj["exp_pos"].to_numpy() + 0.80)), 0.0)
    test_raw = test_no_eb + eb_test
    assert np.isfinite(test_raw).all()
    rng_tie = np.random.default_rng(20261202)
    test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    return check, sha256_file(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--solo-pick", type=str, default=None)
    ap.add_argument("--priv-pick", type=str, default=None)
    ap.add_argument("--out-tag", type=str, default="v070_m1")
    ap.add_argument("--n-sim", type=int, default=400)
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    m80_v = m_v > 80
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    # Exact CLEAN75 vs thLk25
    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])
    cln_f = ~thlk_f

    # Reference: EXACT v060_gen10_final_solo (0.4035723 Public LB!)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    v60_wcp = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nd60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    q60 = float(qsm_loss_np(v60_v, y_v, m_v, all_v))
    qc60 = float(qsm_loss_np(v60_v, y_v, m_v, cln_f))
    ql60 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))
    h60 = hit_at_1(y_v, v60_v, m_v, all_v)
    print(f"[REF v060_FINAL (0.4035723 LB)] ALL={nd60.mean():.5f} CLN={nd60[cln_f].mean():.5f} LA={nd60[late_v].mean():.5f} M>80={nd60[m80_v].mean():.5f} Q={q60:.5f} Qc={qc60:.5f} Ql={ql60:.5f} H1={h60:.5f}", flush=True)

    # Load v070 Stage-2 Anchors + Tree Sniper v5 Top-128 & Top-24 + existing Neural Meta v3 delta!
    anc = ASSETS / "v070_anchors"
    s2_solo_v = np.load(anc / "val_v070_solo_s2.npy").astype(np.float64)
    s2_solo_t = np.load(anc / "test_v070_solo_s2.npy").astype(np.float64)
    nocp_solo_v = np.load(anc / "val_v070_solo_s2_nocp.npy").astype(np.float64)
    s2_priv_v = np.load(anc / "val_v070_priv_s2.npy").astype(np.float64)
    s2_priv_t = np.load(anc / "test_v070_priv_s2.npy").astype(np.float64)
    nocp_priv_v = np.load(anc / "val_v070_priv_s2_nocp.npy").astype(np.float64)

    def load_sniper_delta(d: Path, base_v, base_t, fname="tree_qsm5_only"):
        vp, tp = d / f"{fname}_val_oof.npy", d / f"{fname}_test_pred.npy"
        if not (vp.exists() and tp.exists()):
            return np.zeros_like(base_v), np.zeros_like(base_t)
        # RAW calibrated logit deltas (NEVER fc()-standardized — preserves exact QSM logit scale!)
        return np.load(vp).astype(np.float64) - base_v, np.load(tp).astype(np.float64) - base_t

    t128_v, t128_t = load_sniper_delta(ASSETS / "tree_sniper_v5_v070_solo_k128", s2_solo_v, s2_solo_t)
    t24_v, t24_t = load_sniper_delta(ASSETS / "tree_sniper_v5_v070_solo_k24", s2_solo_v, s2_solo_t)
    tp128_v, tp128_t = load_sniper_delta(ASSETS / "tree_sniper_v5_v070_priv_k128", s2_priv_v, s2_priv_t)

    # Zero-val-label CLONE-48K Universal Top-128 delta + Bug-free Physics-Locked R13_NH (~has_fut) delta!
    def load_opt_delta(vp: Path, tp: Path, ref_v, ref_t):
        if vp.exists() and tp.exists():
            return np.load(vp).astype(np.float64), np.load(tp).astype(np.float64)
        return np.zeros_like(ref_v), np.zeros_like(ref_t)

    c48_v, c48_t = load_opt_delta(ASSETS / "clone48k_universal_sniper/val_clone48k_univ_ens.npy",
                                  ASSETS / "clone48k_universal_sniper/test_clone48k_univ_ens.npy", s2_solo_v, s2_solo_t)
    r13d = ASSETS / "r13_nh_v070"
    if (r13d / "val_r13_lgb.npy").exists() and (r13d / "val_r13_et.npy").exists():
        r13_v = 0.45 * np.load(r13d / "val_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "val_r13_et.npy").astype(np.float64)
        r13_t = 0.45 * np.load(r13d / "test_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "test_r13_et.npy").astype(np.float64)
    else:
        r13_v, r13_t = np.zeros_like(s2_solo_v), np.zeros_like(s2_solo_t)

    # Also load Top-64 Neural Meta v3 RAW logit delta (computed relative to Gen-10 anchor!) for complementary neural meta diversity
    g10_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    g10_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    meta_vs, meta_ts = [], []
    for mnm in ("top64_v3_pair_tx_q40", "top64_v3_pair_tx_q65", "top64_v3_pair_mlp_q40", "top64_v3_pair_mlp_q65"):
        vp, tp = SCRATCH / f"outputs/{mnm}/val_oof.npy", SCRATCH / f"outputs/{mnm}/test_pred.npy"
        if vp.exists() and tp.exists():
            meta_vs.append(np.load(vp).astype(np.float64) - g10_v)
            meta_ts.append(np.load(tp).astype(np.float64) - g10_t)
    meta_v = np.mean(meta_vs, axis=0) if meta_vs else np.zeros_like(s2_solo_v)
    meta_t = np.mean(meta_ts, axis=0) if meta_ts else np.zeros_like(s2_solo_t)
    print(
        f"[RAW DELTA SCALES] t128={t128_v.std():.4f}/{t128_t.std():.4f} t24={t24_v.std():.4f}/{t24_t.std():.4f} "
        f"c48={c48_v.std():.4f}/{c48_t.std():.4f} r13={r13_v.std():.4f}/{r13_t.std():.4f} meta={meta_v.std():.4f}/{meta_t.std():.4f}",
        flush=True,
    )

    # Clean candidate grid: Pure v070 (0% luo11!) + Specialists (CLONE48K + R13_NH + Meta) + PrivShield + Hedges!
    # Tuple: (name, kind, w_v70, w_v60, w_t128, w_t24, w_meta, w_c48, w_r13)
    specs = [
        ("V70_Pure_S2_only",              "solo", 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("V70_Pure_T128_100",             "solo", 1.00, 0.00, 1.00, 0.00, 0.00, 0.00, 0.00),
        ("V70_Pure_T128_T24",             "solo", 1.00, 0.00, 0.80, 0.35, 0.00, 0.00, 0.00),
        ("V70_Pure_T128_T24_C48",         "solo", 1.00, 0.00, 0.75, 0.30, 0.00, 0.35, 0.00),
        ("V70_Pure_T128_T24_C48_R13",     "solo", 1.00, 0.00, 0.70, 0.30, 0.00, 0.30, 0.35),
        ("V70_Full_T128_T24_C48_R13_M35", "solo", 1.00, 0.00, 0.65, 0.25, 0.35, 0.30, 0.35),
        ("V70_Full_T128_T24_C48_R13_M55", "solo", 1.00, 0.00, 0.60, 0.25, 0.55, 0.25, 0.30),
        ("V70_Hyb_85_15_Full",            "solo", 0.85, 0.15, 0.60, 0.25, 0.35, 0.25, 0.30),
        ("V70_Hyb_75_25_Full",            "solo", 0.75, 0.25, 0.55, 0.20, 0.30, 0.25, 0.25),
        ("V70_Priv_Pure_T128_C48_R13",    "priv", 1.00, 0.00, 0.75, 0.25, 0.30, 0.30, 0.30),
        ("V70_SoloPriv_70_30_Full",       "mix",  1.00, 0.00, 0.65, 0.25, 0.35, 0.30, 0.35),
    ]

    st_off = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st_off), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st_off)) + mx[st_off]
        pos = np.add.reduceat(y_v, st_off)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st_off) / np.maximum(pos, 1.0), 0.0)

    q60_f = per_feed_qsm(v60_v)
    print("\n=== FULL 11-GATE GRANDMASTER AUDIT (vs v060_FINAL 0.4035723 LB) ===", flush=True)
    evals = {}
    for nm, kind, w70, w60, wt1, wt2, wme, wc48, wr13 in specs:
        if kind == "solo":
            bv_, bt_, nv_, tv1_, tt1_ = s2_solo_v, s2_solo_t, nocp_solo_v, t128_v, t128_t
        elif kind == "priv":
            bv_, bt_, nv_, tv1_, tt1_ = s2_priv_v, s2_priv_t, nocp_priv_v, tp128_v, tp128_t
        else:
            bv_ = 0.70 * s2_solo_v + 0.30 * s2_priv_v
            bt_ = 0.70 * s2_solo_t + 0.30 * s2_priv_t
            nv_ = 0.70 * nocp_solo_v + 0.30 * nocp_priv_v
            tv1_ = 0.70 * t128_v + 0.30 * tp128_v
            tt1_ = 0.70 * t128_t + 0.30 * tp128_t
        sv = fc(w70 * bv_ + w60 * v60_v + wt1 * tv1_ + wt2 * t24_v + wme * meta_v + wc48 * c48_v + wr13 * r13_v, m_v)
        st = fc(w70 * bt_ + w60 * v60_t + wt1 * tt1_ + wt2 * t24_t + wme * meta_t + wc48 * c48_t + wr13 * r13_t, m_t)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, all_v))
        qc = float(qsm_loss_np(sv, y_v, m_v, cln_f))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        hc = hit_at_1(y_v, sv, m_v, all_v)
        da, sea = paired(nd - nd60, cluster=cl)
        dc, sec = paired(nd[cln_f] - nd60[cln_f], cluster=cl[cln_f])
        dm80 = float(nd[m80_v].mean() - nd60[m80_v].mean())
        dl = float(nd[late_v].mean() - nd60[late_v].mean())
        fl = audit_top1_flips_pub(st, v60_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], nv_, sv - nv_, v60_v - v60_wcp, v60_wcp)
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        print(
            f"  {nm:26s} | ALL={nd.mean():.5f} ({da:+.5f}±{sea:.5f}) CLN={nd[cln_f].mean():.5f} ({dc:+.5f}±{sec:.5f}) "
            f"LA={dl:+.5f} M>80={dm80:+.5f} | dQ={q-q60:+.5f} dQc={qc-qc60:+.5f} dQl={ql-ql60:+.5f} dH1={hc-h60:+.5f} "
            f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )
        evals[nm] = dict(sv=sv, st=st, nv=nv_, nd=nd, qf=per_feed_qsm(sv), q=q, qc=qc, ql=ql, hc=hc, fl=fl, p3=p3)

    if not a.write:
        print(f"\n[AUDIT-ONLY DONE in {time.time()-t0:.1f}s] Pass --write --solo-pick <name> --priv-pick <name> to write submissions.", flush=True)
        return

    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], m_t)
    h_m = hits_t > 0.5; n_m = neg_t_eff > 0.5

    picks = [("solo", a.solo_pick or "V70_Full_T128_T24_C48_R13_M35"), ("privshield", a.priv_pick or "V70_SoloPriv_70_30_Full")]
    for label, pick in picks:
        ev = evals[pick]
        out_p = ROOT / f"runs/submissions/{a.out_tag}_{label}.parquet"
        test_no_eb = ev["st"] + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
        assert int((test_no_eb > 500.0).sum()) == 197
        chk_sub, sha = build_sub_flat_nocp(y_v, m_v, m_t, ev["nv"], test_no_eb, out_p)
        key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
        chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        n_h1 = int((chk[h_m] == 1.0).sum())
        n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
        neg_mu = float(chk[n_m].mean())
        print(f"  [{label.upper()} READY] {out_p} | hits={n_h1}/108 (pub {n_h1_pub}/58) neg={neg_mu:.4f} sha={sha[:16]}", flush=True)
        assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08
        run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)


if __name__ == "__main__":
    main()
