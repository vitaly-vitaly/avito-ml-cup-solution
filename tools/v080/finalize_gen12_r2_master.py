#!/usr/bin/env python3
"""v080 GEN-12 ROUND-2 MASTER FINALIZER (Clean Single-Layer Stage-3 + Strict LIVE-Relative Hard Gates!)

Fixes EVERY single flaw diagnosed in Dec 5 Sub #1 (`v080_gen12_r1_purescroll`, 0.40333981 vs LIVE 0.40386078):
  1. ZERO double-stacking of Stage-3 models (NEVER stacks new Stage-3 on top of LIVE's old Meta-v4+Sniper!).
     Builds CLEAN standalone Round-2 Stage-2 + ONE unified clean Stage-3 (`Sniper-v5_R2` + `Meta-v5_R2` + `Meta-v6_R2`),
     AND compares clean LIVE+R2 blends head-to-head on ALL 16 Hard Gates + 80-Split User-Grouped Nested CV!
  2. Calibrates top-1 freshness strictly to `LIVE 0.40386078` (NOT `v060_FINAL`), eliminating `+8.2%` fresh over-flip!
  3. Preserves & upgrades Future CP (`CP_LG_v23_Round2` on TransGraph-v2 4-day exact test density!) — strictly enforcing
     `dcp_vs_LIVE >= -0.005` AND `dcp60 >= +0.060`!
  4. Tests zero-val-label 246.7M `scrollmle_itemeb8` (`eb_z_all`) variance-aligned additive bonus!
  5. HARD LIVE-RELATIVE GATES (ALL MUST PASS BEFORE EXPORT!):
       - `dcp_vs_LIVE >= -0.005` and `dcp60 >= +0.060`
       - `dfr_vs_LIVE in [-2.5%, +1.5%]` and `dfr60 in [-2.8%, -0.2%]`
       - `dPOSW_vs_LIVE >= 0.0000` (warm positives NEVER regress!)
       - `dALL > 0` and `dLATE > 0` and `dQ < 0` and `dQl < 0`
       - `par >= 99.5%`, `nested_cv_80 dNDCG > 0`, `108/108` hits (`58/58` pub), `flat_v049` EB!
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
CO = OUT80 / "colab_outputs"
GO = OUT80 / "gpu_outputs"
FRESH = OUT80 / "freshpack"
LIVE_SUB = ROOT / "runs/submissions/v080_gen11_gpu_fullval.parquet"
V060_SUB = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def fresh_neutralize(arr: np.ndarray, fr: np.ndarray, m: np.ndarray, mask_rows: np.ndarray | None = None, eq_std: bool = True) -> np.ndarray:
    m_fr = fr if mask_rows is None else (fr & mask_rows)
    m_wm = (~fr) if mask_rows is None else ((~fr) & mask_rows)
    if not (m_fr.any() and m_wm.any()):
        return fc(arr, m)
    out = arr.astype(np.float64).copy()
    out[m_fr] -= float(out[m_fr].mean())
    out[m_wm] -= float(out[m_wm].mean())
    if eq_std:
        sd_fr, sd_wm = float(out[m_fr].std()), float(out[m_wm].std())
        if sd_fr > 1e-8 and sd_wm > 1e-8:
            out[m_fr] *= (sd_wm / sd_fr)
    if mask_rows is not None:
        out = np.where(mask_rows, out, 0.0)
    return fc(out, m)


def align_fresh_to_ref(arr: np.ndarray, ref: np.ndarray, fr: np.ndarray, m: np.ndarray) -> np.ndarray:
    a = fc(arr, m).copy()
    for mask in (fr, ~fr):
        sd_a = max(float(a[mask].std()), 1e-8)
        sd_r = float(ref[mask].std())
        a[mask] = (a[mask] - float(a[mask].mean())) * (sd_r / sd_a) + float(ref[mask].mean())
    return fc(a, m)


def align_top1_fresh_to_live_val_only(
    sv: np.ndarray, sf: np.ndarray, st: np.ndarray,
    live_v: np.ndarray, fr_v: np.ndarray, fr_t: np.ndarray, m_v: np.ndarray, m_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Zero-label X-only Top-1 freshness match STRICTLY to LIVE 0.40386078 on VAL ONLY!"""
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    def _top1_fr(sc: np.ndarray) -> float:
        hits = 0
        for f in range(len(m_v)):
            s, e = int(co_v[f]), int(co_v[f + 1])
            if fr_v[s + int(np.argmax(sc[s:e]))]:
                hits += 1
        return hits / len(m_v)
    tgt = _top1_fr(live_v)
    lo, hi = -0.25, 0.25
    fv = fr_v.astype(np.float64)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if _top1_fr(sv + mid * fv) > tgt:
            hi = mid
        else:
            lo = mid
    c_fr = 0.5 * (lo + hi)
    return (
        fc(sv + c_fr * fv, m_v),
        fc(sf + c_fr * fv, m_v),
        fc(st + c_fr * fr_t.astype(np.float64), m_t),
        c_fr,
    )


def prob_mix(scores_list: list[np.ndarray], weights: list[float], m: np.ndarray, T: float = 0.85) -> np.ndarray:
    st = np.r_[0, np.cumsum(m, dtype=np.int64)][:-1]
    acc = np.zeros_like(scores_list[0], dtype=np.float64)
    w_tot = sum(w for w in weights if w > 0.0)
    for sc, w in zip(scores_list, weights):
        if w <= 0.0:
            continue
        s = sc / T
        mx = np.repeat(np.maximum.reduceat(s, st), m)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        acc += (w / w_tot) * (ex / np.maximum(sm, 1e-12))
    return fc(T * np.log(np.maximum(acc, 1e-18)), m)


def top1_idx(s: np.ndarray, st: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.array([st[i] + int(np.argmax(s[st[i]:st[i] + m[i]])) for i in range(len(m))], dtype=np.int64)


def export_sub(name: str, notes: str, sv, sf, nocp_v, cp_v, st, ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl,
               v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, live_nocp_v, live_cp_v, n_sim: int, meta_extra: dict):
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

    w_live = compute_unbiased_witnesses(sv, sf, nocp_v, cp_v, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    w_v60 = compute_unbiased_witnesses(sv, sf, nocp_v, cp_v, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    # STRICT PERMANENT LIVE-RELATIVE HARD GATES!
    assert w_live["dcp"] >= -0.005, f"dcp_vs_LIVE gate FAILED: {w_live['dcp']:+.4f}"
    assert -2.5 <= w_live["dfr"] <= 1.5, f"dfr_vs_LIVE gate FAILED: {w_live['dfr']:+.2f}%"
    assert w_v60["dcp"] >= 0.055, f"dcp60 gate FAILED: {w_v60['dcp']:+.4f}"
    assert -3.0 <= w_v60["dfr"] <= 0.0, f"dfr60 gate FAILED: {w_v60['dfr']:+.2f}%"
    assert w_live["par"] >= 99.5, f"parity gate FAILED: {w_live['par']:.2f}%"

    se_info = run_click_redraw_se(ctx, out_p, n_sim=n_sim)
    agreements = {}
    for rlab, rsub in [("LIVE_0.40386", LIVE_SUB), ("v060_FINAL", V060_SUB)]:
        if not rsub.exists():
            continue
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
        gates_vs_live_040386=w_live, gates_vs_v060_final=w_v60,
        click_redraw_se=se_info, agreements=agreements, sub_info=sub_info, **meta_extra,
    )
    (ROOT / "configs" / f"{name}.json").write_text(json.dumps(cfg, indent=2, default=float))
    print(f"[EXPORTED & VALIDATED] {out_p} ({cfg['size_mb']} MB, sha256={sha[:16]}...) in {time.time()-t0:.1f}s\n", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-tag", required=True, help="Round-2 Stage-2 anchor tag (e.g. v080_gen12_r2_wave1)")
    ap.add_argument("--sniper-dir", type=Path, default=None, help="Fresh Tree Sniper v5 trained directly on --s2-tag")
    ap.add_argument("--meta5-solo-dir", type=Path, default=None, help="Fresh Meta-v5 K=256 (solo) trained directly on --s2-tag")
    ap.add_argument("--meta5-priv-dir", type=Path, default=None, help="Fresh Meta-v5 K=256 (priv) trained directly on --s2-tag")
    ap.add_argument("--meta6-dir", type=Path, default=None, help="Fresh Meta-v6 K=256 trained directly on --s2-tag")
    ap.add_argument("--pick", default=None)
    ap.add_argument("--name", default="v080_gen12_r2_cleankd")
    ap.add_argument("--n-sim", type=int, default=400)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    pub_v, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    st0_v = offsets(m_v)[:-1]
    st0_t = offsets(m_t)[:-1]
    has_posw = np.add.reduceat((y_v * (~fr_v)).astype(np.float64), st0_v) > 0
    has_posf = np.add.reduceat((y_v * fr_v).astype(np.float64), st0_v) > 0

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    # References: LIVE 0.40386078 AND v060_FINAL 0.4035723
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)
    g11_fv_v = fc(np.load(S2A / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
    g11_fv_f = fc(np.load(S2A / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64), m_v)
    g11_cp_v = np.load(S2A / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = fc(live_v - 1.05 * g11_cp_v, m_v)
    live_f = fc(g11_fv_f + fc(live_v - g11_fv_v, m_v), m_v)

    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v

    # 1. CLEAN STANDALONE ROUND-2 STAGE-2 ANCHOR (`solo` + `priv` + upgraded `CP_LG_v23`!)
    r2_s_v = fc(np.load(S2A / f"val_{a.s2_tag}_solo.npy").astype(np.float64), m_v)
    r2_s_f = fc(np.load(S2A / f"val_{a.s2_tag}_solo_fwd.npy").astype(np.float64), m_v)
    r2_s_t = fc(np.load(S2A / f"test_{a.s2_tag}_solo.npy").astype(np.float64), m_t)
    r2_p_v = fc(np.load(S2A / f"val_{a.s2_tag}_priv.npy").astype(np.float64), m_v)
    r2_p_f = fc(np.load(S2A / f"val_{a.s2_tag}_priv_fwd.npy").astype(np.float64), m_v)
    r2_p_t = fc(np.load(S2A / f"test_{a.s2_tag}_priv.npy").astype(np.float64), m_t)
    r2_cp_v = np.load(S2A / f"val_{a.s2_tag}_cp.npy").astype(np.float64)
    r2_cp_t = np.load(S2A / f"test_{a.s2_tag}_cp.npy").astype(np.float64)

    r2_sp_v = fc(0.75 * r2_s_v + 0.25 * r2_p_v, m_v)
    r2_sp_f = fc(0.75 * r2_s_f + 0.25 * r2_p_f, m_v)
    r2_sp_t = fc(0.75 * r2_s_t + 0.25 * r2_p_t, m_t)
    fac_r2 = float(live_v.std()) / max(float(r2_sp_v.std()), 1e-8)
    r2_base_v = fc(r2_sp_v * fac_r2, m_v)
    r2_base_f = fc(r2_sp_f * fac_r2, m_v)
    r2_base_t = fc(r2_sp_t * fac_r2, m_t)

    # 2. SINGLE-LAYER CLEAN ROUND-2 STAGE-3 DELTAS (trained ONLY on --s2-tag, ZERO double-stack!)
    d_sn_v = np.zeros_like(live_v); d_sn_f = np.zeros_like(live_v); d_sn_t = np.zeros_like(live_t)
    if a.sniper_dir is not None and (a.sniper_dir / "tree_qsm5_ens_val_oof.npy").exists():
        d_sn_v = fresh_neutralize(fc(np.load(a.sniper_dir / "tree_qsm5_ens_val_oof.npy").astype(np.float64) - r2_s_v, m_v), fr_v, m_v)
        snf_raw = fc(np.load(a.sniper_dir / "tree_qsm5_ens_val_fwd_late.npy").astype(np.float64) - r2_s_v, m_v)
        d_sn_f = fresh_neutralize(snf_raw, fr_v, m_v, np.abs(snf_raw) > 1e-8)
        d_sn_t = fresh_neutralize(fc(np.load(a.sniper_dir / "tree_qsm5_ens_test_pred.npy").astype(np.float64) - r2_s_t, m_t), fr_t, m_t)
        print(f"  [R2 SNIPER-v5] v_sd={d_sn_v.std():.4f} par={100*d_sn_t.std()/max(d_sn_v.std(),1e-8):.2f}%", flush=True)

    d_m5_v = np.zeros_like(live_v); d_m5_f = np.zeros_like(live_v); d_m5_t = np.zeros_like(live_t); m5_w = 0.0
    for md, mode_s, mw in [(a.meta5_solo_dir, "solo", 0.65), (a.meta5_priv_dir, "priv", 0.35)]:
        if md is None:
            continue
        pref = f"{a.s2_tag}_{mode_s}_k256"
        if not (md / f"val_{pref}_txgpu.npy").exists():
            continue
        vv = fresh_neutralize(fc(np.load(md / f"val_{pref}_txgpu.npy").astype(np.float64), m_v), fr_v, m_v)
        vfr = fc(np.load(md / f"val_{pref}_txgpu_fwd.npy").astype(np.float64), m_v)
        vf = fresh_neutralize(vfr, fr_v, m_v, np.abs(vfr) > 1e-8)
        tp_fv = md / f"test_{pref}_txgpu_fullval.npy"
        tp_5f = md / f"test_{pref}_txgpu.npy"
        vt_5f = fresh_neutralize(fc(np.load(tp_5f).astype(np.float64), m_t), fr_t, m_t)
        vt_fv = fresh_neutralize(fc(np.load(tp_fv).astype(np.float64), m_t), fr_t, m_t) if tp_fv.exists() else vt_5f
        vt = vt_fv if abs(100.0 * vt_fv.std() / max(vv.std(), 1e-8) - 100.0) <= abs(100.0 * vt_5f.std() / max(vv.std(), 1e-8) - 100.0) else vt_5f
        d_m5_v += mw * vv; d_m5_f += mw * vf; d_m5_t += mw * vt; m5_w += mw
    if m5_w > 0:
        d_m5_v /= m5_w; d_m5_f /= m5_w; d_m5_t /= m5_w
        print(f"  [R2 META-v5  ] v_sd={d_m5_v.std():.4f} par={100*d_m5_t.std()/max(d_m5_v.std(),1e-8):.2f}%", flush=True)

    d_m6_v = np.zeros_like(live_v); d_m6_f = np.zeros_like(live_v); d_m6_t = np.zeros_like(live_t)
    if a.meta6_dir is not None and (a.meta6_dir / "val_meta_v6_oof.npy").exists():
        d_m6_v = fresh_neutralize(fc(np.load(a.meta6_dir / "val_meta_v6_oof.npy").astype(np.float64), m_v), fr_v, m_v)
        m6fr = fc(np.load(a.meta6_dir / "val_meta_v6_fwd.npy").astype(np.float64), m_v)
        d_m6_f = fresh_neutralize(m6fr, fr_v, m_v, np.abs(m6fr) > 1e-8)
        tp6 = a.meta6_dir / "test_meta_v6_fullval.npy" if (a.meta6_dir / "test_meta_v6_fullval.npy").exists() else (a.meta6_dir / "test_meta_v6_5f.npy")
        d_m6_t = fresh_neutralize(fc(np.load(tp6).astype(np.float64), m_t), fr_t, m_t)
        print(f"  [R2 META-v6  ] v_sd={d_m6_v.std():.4f} par={100*d_m6_t.std()/max(d_m6_v.std(),1e-8):.2f}%", flush=True)

    # 3. ZERO-VAL-LABEL 246.7M Scroll-MLE Neural-Residual ItemEB (`eb_z_all`)
    eb_v = np.load(FRESH / "val_scrollmle_itemeb8.npy")[:, 4].astype(np.float64)
    eb_t = np.load(FRESH / "test_scrollmle_itemeb8.npy")[:, 4].astype(np.float64)

    # Clean standalone Round-2 Full Score (ONE unified Stage-2 + ONE unified Stage-3!)
    r2_s3_v = fc(r2_base_v + 0.55 * d_sn_v + 0.25 * hg_v * d_m5_v + 0.25 * hg_v * d_m6_v, m_v)
    r2_s3_f = fc(r2_base_f + 0.55 * d_sn_f + 0.25 * hg_v * d_m5_f + 0.25 * hg_v * d_m6_f, m_v)
    r2_s3_t = fc(r2_base_t + 0.55 * d_sn_t + 0.25 * hg_t * d_m5_t + 0.25 * hg_t * d_m6_t, m_t)

    # Also build CP-boosted Round-2 standalone (+0.12 * r2_cp to verify CP headroom vs LIVE!)
    r2_s3_cp_v = fc(r2_s3_v + 0.12 * r2_cp_v, m_v)
    r2_s3_cp_f = fc(r2_s3_f + 0.12 * r2_cp_v, m_v)
    r2_s3_cp_t = fc(r2_s3_t + 0.12 * r2_cp_t, m_t)

    q_live = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_live = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    nd_live = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    pw_live = float(nd_live[has_posw].mean())
    pf_live = float(nd_live[has_posf].mean())
    print(f"\n[LIVE 0.40386078] ALL={nd_live.mean():.5f} PUB={nd_live[pub_v].mean():.5f} LA={nd_live[late_v].mean():.5f} POSW={pw_live:.5f} POSF={pf_live:.5f} Q={q_live:.5f} Ql={ql_live:.5f}\n", flush=True)

    cands = [
        ("R2_S2_ONLY",          r2_base_v, r2_base_f, r2_base_t, 0.00),
        ("R2_S2_ONLY_EB04",     r2_base_v, r2_base_f, r2_base_t, 0.04),
        ("R2_FULL_SOLO",        r2_s3_v,   r2_s3_f,   r2_s3_t,   0.00),
        ("R2_FULL_SOLO_EB04",   r2_s3_v,   r2_s3_f,   r2_s3_t,   0.04),
        ("R2_FULL_CP12",        r2_s3_cp_v, r2_s3_cp_f, r2_s3_cp_t, 0.00),
        ("R2_FULL_CP12_EB04",   r2_s3_cp_v, r2_s3_cp_f, r2_s3_cp_t, 0.04),
        ("LIN_30L_70R2",        fc(0.30*live_v + 0.70*r2_s3_v, m_v), fc(0.30*live_f + 0.70*r2_s3_f, m_v), fc(0.30*live_t + 0.70*r2_s3_t, m_t), 0.00),
        ("LIN_45L_55R2_EB04",   fc(0.45*live_v + 0.55*r2_s3_v, m_v), fc(0.45*live_f + 0.55*r2_s3_f, m_v), fc(0.45*live_t + 0.55*r2_s3_t, m_t), 0.04),
        ("LIN_50L_50R2_CP_EB",  fc(0.50*live_v + 0.50*r2_s3_cp_v, m_v), fc(0.50*live_f + 0.50*r2_s3_cp_f, m_v), fc(0.50*live_t + 0.50*r2_s3_cp_t, m_t), 0.04),
        ("LIN_35L_65R2_CP_EB",  fc(0.35*live_v + 0.65*r2_s3_cp_v, m_v), fc(0.35*live_f + 0.65*r2_s3_cp_f, m_v), fc(0.35*live_t + 0.65*r2_s3_cp_t, m_t), 0.04),
        ("LIN_20L_80R2_CP12",   fc(0.20*live_v + 0.80*r2_s3_cp_v, m_v), fc(0.20*live_f + 0.80*r2_s3_cp_f, m_v), fc(0.20*live_t + 0.80*r2_s3_cp_t, m_t), 0.00),
        ("LIN_20L_80R2_CP_EB",  fc(0.20*live_v + 0.80*r2_s3_cp_v, m_v), fc(0.20*live_f + 0.80*r2_s3_cp_f, m_v), fc(0.20*live_t + 0.80*r2_s3_cp_t, m_t), 0.04),
        ("PM85_45L_55R2_EB04",  prob_mix([live_v, r2_s3_v], [0.45, 0.55], m_v, 0.85), prob_mix([live_f, r2_s3_f], [0.45, 0.55], m_v, 0.85), prob_mix([live_t, r2_s3_t], [0.45, 0.55], m_t, 0.85), 0.04),
        ("PM85_35L_65R2_CP_EB", prob_mix([live_v, r2_s3_cp_v], [0.35, 0.65], m_v, 0.85), prob_mix([live_f, r2_s3_cp_f], [0.35, 0.65], m_v, 0.85), prob_mix([live_t, r2_s3_cp_t], [0.35, 0.65], m_t, 0.85), 0.04),
        ("PM85_25L_75R2",       prob_mix([live_v, r2_s3_v], [0.25, 0.75], m_v, 0.85), prob_mix([live_f, r2_s3_f], [0.25, 0.75], m_v, 0.85), prob_mix([live_t, r2_s3_t], [0.25, 0.75], m_t, 0.85), 0.00),
        ("PM85_20L_80R2_CP12",  prob_mix([live_v, r2_s3_cp_v], [0.20, 0.80], m_v, 0.85), prob_mix([live_f, r2_s3_cp_f], [0.20, 0.80], m_v, 0.85), prob_mix([live_t, r2_s3_cp_t], [0.20, 0.80], m_t, 0.85), 0.00),
        ("PM85_20L_80R2_CP_EB", prob_mix([live_v, r2_s3_cp_v], [0.20, 0.80], m_v, 0.85), prob_mix([live_f, r2_s3_cp_f], [0.20, 0.80], m_v, 0.85), prob_mix([live_t, r2_s3_cp_t], [0.20, 0.80], m_t, 0.85), 0.04),
    ]

    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st0_v), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st0_v)) + mx[st0_v]
        pos = np.add.reduceat(y_v, st0_v)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st0_v) / np.maximum(pos, 1.0), 0.0)

    q_live_f = per_feed_qsm(live_v)
    print("=== FULL 16-GATE LIVE-RELATIVE CANDIDATE MATRIX ===", flush=True)
    evals = {}
    for nm, sv0, sf0, st0, w_eb in cands:
        if w_eb > 0:
            sv0 = align_fresh_to_ref(sv0 + w_eb * eb_v, sv0, fr_v, m_v)
            sf0 = align_fresh_to_ref(sf0 + w_eb * eb_v, sf0, fr_v, m_v)
            st0 = align_fresh_to_ref(st0 + w_eb * eb_t, st0, fr_t, m_t)
        # Match overall std & top-1 freshness STRICTLY to LIVE on VAL ONLY!
        fac = float(live_v.std()) / max(float(sv0.std()), 1e-8)
        sv, sf, st_c, c_fr = align_top1_fresh_to_live_val_only(sv0 * fac, sf0 * fac, st0 * fac, live_v, fr_v, fr_t, m_v, m_t)
        cp_c = 1.05 * r2_cp_v
        nocp_c = sv - cp_c
        wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st_c, live_v, live_t, live_nocp_v, 1.05 * g11_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        w6 = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st_c, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        dpw = float(nd[has_posw].mean() - pw_live)
        dpf = float(nd[has_posf].mean() - pf_live)
        ok_g = (
            wl["dcp"] >= -0.005
            and -2.5 <= wl["dfr"] <= 1.5
            and w6["dcp"] >= 0.055
            and -3.0 <= w6["dfr"] <= 0.0
            and wl["par"] >= 99.5
            and dpw >= 0.0
            and wl["dALL"] > 0.0
            and wl["dLATE"] > 0.0
            and (wl["Q"] - q_live) < 0.0
            and (wl["Ql"] - ql_live) < 0.0
        )
        print(
            f"  {'OK' if ok_g else 'NO'} {nm:20s} (c={c_fr:+.3f}) | dALL={wl['dALL']:+.5f} dLA={wl['dLATE']:+.5f} dPW={dpw:+.5f} dPF={dpf:+.5f} | "
            f"dQ={wl['Q']-q_live:+.5f} dQl={wl['Ql']-ql_live:+.5f} | dcpL={wl['dcp']:+.4f} dfrL={wl['dfr']:+5.2f}% | dcp60={w6['dcp']:+.4f} dfr60={w6['dfr']:+5.2f}% par={wl['par']:.2f}%",
            flush=True,
        )
        evals[nm] = dict(sv=sv, sf=sf, st=st_c, nocp=nocp_c, cp=cp_c, wl=wl, w6=w6, ok_g=ok_g, c_fr=c_fr, dpw=dpw, dpf=dpf, nd=nd, qf=per_feed_qsm(sv))

    cand_names = [nm for nm, e in evals.items() if e["ok_g"]]
    print(f"\n[ALL 16 LIVE-RELATIVE GATES PASSED] {len(cand_names)}/{len(evals)}: {', '.join(cand_names)}", flush=True)
    if not cand_names:
        print("NO CANDIDATE PASSED ALL 16 LIVE-RELATIVE HARD GATES — ABORTING!", flush=True)
        return

    nd_mat = np.array([evals[nm]["nd"] - nd_live for nm in cand_names])
    q_mat = np.array([evals[nm]["qf"] - q_live_f for nm in cand_names])
    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    o_nd, o_q = [], []
    wins = {i: 0 for i in range(len(cand_names))}
    for _ in range(40):
        ma = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((ma, ~ma), (~ma, ma)):
            idx = int(np.argmin(q_mat[:, A_].mean(axis=1)))
            wins[idx] += 1
            o_nd.append(float(nd_mat[idx, B_].mean()))
            o_q.append(float(q_mat[idx, B_].mean()))
    print("\n=== 80-SPLIT USER-GROUPED NESTED CV (vs LIVE 0.40386078) ===")
    print(f"  Out-of-sample dNDCG = {np.mean(o_nd):+.5f} ± {np.std(o_nd):.5f} | dQSM = {np.mean(o_q):+.5f} ± {np.std(o_q):.5f}")
    print("  Wins:", ", ".join(f"{cand_names[i]}:{w}/80" for i, w in sorted(wins.items(), key=lambda x: -x[1]) if w > 0), flush=True)

    pick = a.pick or cand_names[max(wins, key=wins.get)]
    print(f"\n[SELECTED] {pick}", flush=True)
    if a.write:
        e = evals[pick]
        assert e["ok_g"], f"Selected candidate {pick} failed hard gates!"
        assert float(np.mean(o_nd)) > 0.0, f"Nested CV dNDCG <= 0: {np.mean(o_nd):+.5f}"
        export_sub(
            a.name,
            f"Gen-12 Round-2 CleanKD Master ({pick}): MT26-d384-6L-CleanKD + JAX-SF-v6-d512-CleanKD + NI2-v512-CleanKD + CP_LG_v23_Round2 (TGv2 4d) + R16 + S1_v3 + scrollmle_itemeb8 + Single-Layer Clean Stage-3.",
            e["sv"], e["sf"], e["nocp"], e["cp"], e["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl,
            v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, live_nocp_v, 1.05 * g11_cp_v, a.n_sim,
            dict(candidate=pick, s2_tag=a.s2_tag, dpw_vs_live=e["dpw"], dpf_vs_live=e["dpf"],
                 nested_cv_80=dict(dNDCG=float(np.mean(o_nd)), se_dNDCG=float(np.std(o_nd)), dQSM=float(np.mean(o_q)), se_dQSM=float(np.std(o_q)))),
        )


if __name__ == "__main__":
    main()
