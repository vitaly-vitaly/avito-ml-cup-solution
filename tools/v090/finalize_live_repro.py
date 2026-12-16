#!/usr/bin/env python3
"""v090 Track A: Exact LIVE (v080_gen11_gpu_fullval / G3) Reproducer & Swappable Exporter.

Builds exact G3_Pure11_M08_T05_O50_HG on top of any Stage-2 anchor directory (--anchor-dir, --tag)
while keeping Stage-3 Meta-v4 / TreeSniper-v5 residual deltas strictly referenced to the original
Gen-11 Stage-2 base they were trained on.

Verifies per-feed Spearman & Top-1 agreement against both:
  - OUT80/test_v080_gen11_gpu_fullval.npy (raw G3 test vector)
  - runs/submissions/v080_gen11_gpu_fullval.parquet (published LIVE parquet)

When --export-name is given (must start with 'v090_'), exports a fully validated submission
parquet + config JSON using the identical override (+1e3*hits - 3*neg + 0.75*b3) and locked
flat_v049 ItemEB pipeline, without ever overwriting existing submissions.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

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
S2A_ORIG = OUT80 / "stage2_anchors"
GPU = OUT80 / "gpu_outputs"
LIVE_PARQUET = ROOT / "runs/submissions/v080_gen11_gpu_fullval.parquet"
V060_PARQUET = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def per_feed_spearman_and_top1(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Compute exact mean per-feed Spearman correlation and Top-1 agreement (%) in nn/test feed order."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    rhos = np.empty(len(m), dtype=np.float64)
    agree = 0
    for i in range(len(m)):
        a, b = int(co[i]), int(co[i + 1])
        xi, yi = x[a:b], y[a:b]
        if int(np.argmax(xi)) == int(np.argmax(yi)):
            agree += 1
        # ranks (argsorts for unique continuous scores)
        rx = np.empty(b - a, dtype=np.float64)
        rx[np.argsort(xi, kind="mergesort")] = np.arange(b - a, dtype=np.float64)
        ry = np.empty(b - a, dtype=np.float64)
        ry[np.argsort(yi, kind="mergesort")] = np.arange(b - a, dtype=np.float64)
        vx = rx - rx.mean()
        vy = ry - ry.mean()
        denom = np.sqrt((vx * vx).sum() * (vy * vy).sum())
        rhos[i] = float((vx * vy).sum() / denom) if denom > 0 else 1.0
    return float(rhos.mean()), 100.0 * agree / len(m)


def load_meta4(base_v, base_t, m_v, m_t):
    parts_v, parts_t, parts_f = [], [], []
    for name in ("top64_v4_pair_tx_q40", "top64_v4_pair_tx_q65", "top64_v4_pair_mlp_q40", "top64_v4_pair_mlp_q65"):
        d = GPU / name
        vp, tp = d / "val_oof.npy", d / "test_pred.npy"
        fp = d / "val_fwd_late.npy"
        assert vp.exists() and tp.exists(), f"Missing Meta-v4: {name}"
        dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
        dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
        df = fc(np.load(fp).astype(np.float64) - base_v, m_v) if fp.exists() else dv
        parts_v.append(dv); parts_t.append(dt); parts_f.append(df)
    return np.mean(parts_v, axis=0), np.mean(parts_t, axis=0), np.mean(parts_f, axis=0)


def load_sniper5(tag: str, k: int, base_v, base_t, m_v, m_t):
    d = OUT80 / f"tree_sniper_v5_{tag}_k{k}"
    vp, tp = d / "tree_qsm5_ens_val_oof.npy", d / "tree_qsm5_ens_test_pred.npy"
    fp = d / "tree_qsm5_ens_val_fwd_late.npy"
    assert vp.exists() and tp.exists(), f"Missing TreeSniper: {d}"
    dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
    dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
    df = fc(np.load(fp).astype(np.float64) - base_v, m_v) if fp.exists() else dv
    return dv, dt, df


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir", type=Path, default=ROOT / "runs/v090/repro")
    ap.add_argument("--tag", default="v090_repro")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v090/repro")
    ap.add_argument("--export-name", default=None, help="If set (must start with v090_), write validated submission parquet + config.")
    ap.add_argument("--notes", default="")
    ap.add_argument("--n-sim", type=int, default=400)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    # Original Gen-11 Stage-2 bases (used ONLY to extract Stage-3 residual deltas identically to original G3!)
    orig_solo_v = np.load(S2A_ORIG / "val_v080_gen11_final_solo.npy").astype(np.float64)
    orig_solo_t = np.load(S2A_ORIG / "test_v080_gen11_final_solo.npy").astype(np.float64)
    orig_priv_v = np.load(S2A_ORIG / "val_v080_gen11_final_priv.npy").astype(np.float64)
    orig_priv_t = np.load(S2A_ORIG / "test_v080_gen11_final_priv.npy").astype(np.float64)

    # New/reproduced Stage-2 anchors from --anchor-dir
    solo_v = np.load(a.anchor_dir / f"val_{a.tag}_solo.npy").astype(np.float64)
    solo_f = np.load(a.anchor_dir / f"val_{a.tag}_solo_fwd.npy").astype(np.float64)
    fv_solo_t = np.load(a.anchor_dir / f"test_{a.tag}_solo.npy").astype(np.float64)
    solo_nocp_v = np.load(a.anchor_dir / f"val_{a.tag}_solo_nocp.npy").astype(np.float64)
    cp_v = np.load(a.anchor_dir / f"val_{a.tag}_cp.npy").astype(np.float64)
    cp_t = np.load(a.anchor_dir / f"test_{a.tag}_cp.npy").astype(np.float64)

    # Exact Stage-3 components of G3_Pure11_M08_T05_O50_HG
    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)
    dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
    dS3_v60_t = fc(v60_t - v60_s2_t, m_t)

    meta_v, meta_t, meta_f = load_meta4(orig_solo_v, orig_solo_t, m_v, m_t)
    s64 = load_sniper5("gen11_final", 64, orig_solo_v, orig_solo_t, m_v, m_t)
    s24 = load_sniper5("gen11_final", 24, orig_solo_v, orig_solo_t, m_v, m_t)
    s128 = load_sniper5("gen11_final", 128, orig_solo_v, orig_solo_t, m_v, m_t)
    sp64 = load_sniper5("gen11_final_priv", 64, orig_priv_v, orig_priv_t, m_v, m_t)

    tree_v = 0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]
    tree_t = 0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]
    tree_f = 0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]
    treep_v = 0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0]
    treep_t = 0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1]
    treep_f = 0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2]

    tv_use = 0.75 * tree_v + 0.25 * treep_v
    tt_use = 0.75 * tree_t + 0.25 * treep_t
    tf_use = 0.75 * tree_f + 0.25 * treep_f

    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    # Exact G3_Pure11_M08_T05_O50_HG formula:
    # (w_g11=1.0, w_meta4=0.80, w_tree5=0.50, w_dS3_old=0.50, use_hgate=True, w_blg=0.08, w_cp=0.05)
    s3_v = hg_v * (0.80 * meta_v + 0.50 * tv_use + 0.50 * dS3_v60_v)
    s3_f = hg_v * (0.80 * meta_f + 0.50 * tf_use + 0.50 * dS3_v60_v)
    s3_t = hg_t * (0.80 * meta_t + 0.50 * tt_use + 0.50 * dS3_v60_t)

    sv = fc(solo_v + s3_v + 0.08 * blg_v + 0.05 * cp_v, m_v)
    sf = fc(solo_f + s3_f + 0.08 * blg_v + 0.05 * cp_v, m_v)
    st = fc(fv_solo_t + s3_t + 0.08 * blg_t + 0.05 * cp_t, m_t)
    nocp_c = solo_nocp_v + s3_v + 0.08 * blg_v
    cp_c = 1.05 * cp_v

    # Save raw G3 vectors to out_dir
    np.save(a.out_dir / f"val_{a.tag}_g3.npy", sv.astype(np.float32))
    np.save(a.out_dir / f"test_{a.tag}_g3.npy", st.astype(np.float32))

    # Compare vs LIVE raw vector AND LIVE parquet
    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_cp_v = np.load(S2A_ORIG / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = live_v - 1.05 * live_cp_v

    sp_v, t1_v = per_feed_spearman_and_top1(sv, live_v, m_v)
    sp_t, t1_t = per_feed_spearman_and_top1(st, live_t, m_t)
    max_diff_v = float(np.max(np.abs(sv - live_v)))
    max_diff_t = float(np.max(np.abs(st - live_t)))
    corr_t = float(np.corrcoef(st, live_t)[0, 1])

    nd_all = float(ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"].mean())
    nd_late = float(ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"][late_v].mean())
    nd_fwd = float(ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"][late_v].mean())
    q_all = float(qsm_loss_np(sv, y_v, m_v, all_v))
    q_late = float(qsm_loss_np(sv, y_v, m_v, late_v))
    q_lf = float(qsm_loss_np(sf, y_v, m_v, late_v))

    wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    w6 = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])

    print(f"\n=== G3 EVALUATION [{a.tag}] ===", flush=True)
    print(f"  VAL  : ALL={nd_all:.5f} (dLIVE={wl['dALL']:+.5f}±{wl['seALL']:.5f}) LATE={nd_late:.5f} FWD={nd_fwd:.5f} | Q={q_all:.5f} Ql={q_late:.5f} Qlf={q_lf:.5f}", flush=True)
    print(f"  REPRO vs LIVE_raw: VAL spear={sp_v:.6f} top1={t1_v:.3f}% max|d|={max_diff_v:.2e} | TEST spear={sp_t:.6f} top1={t1_t:.3f}% corr={corr_t:.6f} max|d|={max_diff_t:.2e}", flush=True)
    print(f"  FLIPS vs LIVE    : df5={wl['df5']:+.4f} dcp={wl['dcp']:+.4f} dfr={wl['dfr']:+.2f}% par={wl['par']:.2f}% | vs v060: dcp60={w6['dcp']:+.4f} dfr60={w6['dfr']:+.2f}%", flush=True)

    # Also build in-memory post-EB ordinal scores to compare directly with LIVE parquet ranks!
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_over500 = int((test_no_eb > 500.0).sum())
    assert n_over500 == 197, f"Expected 197 hits > 500, got {n_over500}"

    if a.export_name:
        assert a.export_name.startswith("v090_"), f"export-name must start with v090_: {a.export_name}"
        out_p = ROOT / "runs/submissions" / f"{a.export_name}.parquet"
        assert not out_p.exists(), f"Refusing to overwrite existing {out_p}!"
        mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
        sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, out_p, eb_mode="flat_v049")

        t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
        t_iid = np.load(NN / "test/item_id.npy")
        pub_r = np.repeat(ctx["pub_f"], m_t)
        h_m = hits_t > 0.5
        n_m = neg_t_eff > 0.5
        key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
        chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        n_h1 = int((chk[h_m] == 1.0).sum())
        n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
        neg_mu = float(chk[n_m].mean())
        print(f"  [OVERRIDE CHECK {a.export_name}] hits rank==1.0: {n_h1}/108 (pub: {n_h1_pub}/58) | mean(sc[neg])={neg_mu:.4f}", flush=True)
        assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08, "Override sanity check FAILED!"

        # Parquet agreement vs LIVE parquet
        live_pq = key.join(pl.read_parquet(LIVE_PARQUET), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        sp_pq, t1_pq = per_feed_spearman_and_top1(chk, live_pq, m_t)
        print(f"  [PARQUET vs LIVE] mean_per_feed_spearman={sp_pq:.6f} | top1_agree={t1_pq:.3f}%", flush=True)
        assert t1_pq >= 90.0, f"RE-PLAN TRIGGER: {a.export_name} top1_agree vs LIVE = {t1_pq:.2f}% (<90%)!"

        se_info = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
        sha = sha256_file(out_p)
        cfg = dict(
            name=a.export_name, notes=a.notes, submission_path=str(out_p), sha256=sha,
            size_mb=round(out_p.stat().st_size / 1e6, 2), eb_mode="flat_v049",
            gates_vs_live_040386=wl, gates_vs_v060_final=w6,
            click_redraw_se=se_info,
            vs_LIVE_parquet=dict(mean_per_feed_spearman=round(sp_pq, 6), top1_agree_pct=round(t1_pq, 3)),
            override_audit=dict(hits_rank1=n_h1, hits_pub_rank1=n_h1_pub, mean_score_neg=round(neg_mu, 5)),
            sub_info=sub_info,
        )
        cfg_p = ROOT / "configs" / f"{a.export_name}.json"
        cfg_p.write_text(json.dumps(cfg, indent=2, default=float))
        print(f"[EXPORTED] {out_p} ({cfg['size_mb']} MB, sha={sha[:12]}...) in {time.time()-t0:.1f}s", flush=True)
    else:
        # Compare simulated parquet ranks vs LIVE parquet without writing to runs/submissions/!
        tmp_pq = a.out_dir / f"{a.tag}_audit_tmp.parquet"
        mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
        build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, tmp_pq, eb_mode="flat_v049")
        t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
        t_iid = np.load(NN / "test/item_id.npy")
        key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
        chk = key.join(pl.read_parquet(tmp_pq), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        live_pq = key.join(pl.read_parquet(LIVE_PARQUET), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        sp_pq, t1_pq = per_feed_spearman_and_top1(chk, live_pq, m_t)
        print(f"  [AUDIT PARQUET vs LIVE] mean_per_feed_spearman={sp_pq:.6f} | top1_agree={t1_pq:.3f}%", flush=True)
        tmp_pq.unlink(missing_ok=True)
        print(f"[AUDIT DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
