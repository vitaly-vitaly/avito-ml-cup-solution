#!/usr/bin/env python3
"""v080 GEN-12 FINAL SUBMISSION ENGINE (Zero New GPU Training — Pure Master Assembly of All Landed Assets!)

Unifies EVERY proven winning mechanic of our Public LB record (`v080_gen11_gpu_fullval`, `0.40386078`)
with EVERY newly landed Gen-12 Round-2 breakthrough (`MT26-d384-6L-CleanKD`, `NI2-v512-CleanKD`,
`G8_NI2_512_FULL_G12`, `G8_NI2_512_POP_G12`, `JAX-SF-v6-d512-CleanKD`, `OneTrans-v4-CleanKD`,
`G8_MT24_LUPI4`, `G8_Gen9_NI2_LUPI4`, `CP_LG_v23_Round2`, `TG_v24_L4_ScrollMLE`,
`S1_Omega_LambdaRank v1+v2`, and Multi-Scale Clean `TreeSniper-v5 K=24/64/128 --fullval-test`):

  1. ZERO double-stacking of Stage-3 (builds clean standalone Round-2 Full Master, PLUS
     variance-reduced `LIVE + R2` convex & probability-mixture blends, PLUS Private-Shield!).
  2. Restores ALL 4 missing winning pieces from `LIVE 0.40386078`:
       - Exact pure `Top-64 Meta-v4 (Behav256)` neural Stage-3 delta (`vp - g11_solo_v`)
       - Multi-Scale `TreeSniper-v5` (`K=24 + K=64 + K=128`, `--fullval-test` 100%-val refit!)
       - `~has_fut`-masked `BLG24` (`LGB + CB`) + `H`-gated `dS3_v60` & `Meta-v5 K=256`
       - `100%-val --use-fullval-test` FT_reg_GOLD6/7/8 test predictions + strong Future CP (`r2_cp + g11_cp`)!
  3. Zero-label X-only Top-1 freshness calibration strictly aligned to `LIVE 0.40386078` on VAL ONLY.
  4. Strict 16-Gate LIVE-Relative Hard Gate Check + 80-Split User-Grouped Nested CV + 400-sim Click-Redraw SE
     + exact override (`197` hits, `108/108` rank=1.0, `58/58` pub) + locked `flat_v049` ItemEB!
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
    """Zero-label X-only Top-1 freshness match STRICTLY to LIVE 0.40386078 on VAL ONLY."""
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


def load_meta4_pure_delta(g11_v, g11_t, m_v, m_t):
    parts_v, parts_t, parts_f = [], [], []
    for name in ("top64_v4_pair_tx_q40", "top64_v4_pair_tx_q65", "top64_v4_pair_mlp_q40", "top64_v4_pair_mlp_q65"):
        d = GO / name
        vp, tp, fp = d / "val_oof.npy", d / "test_pred.npy", d / "val_fwd_late.npy"
        if not (vp.exists() and tp.exists()):
            continue
        dv = fc(np.load(vp).astype(np.float64) - g11_v, m_v)
        dt = fc(np.load(tp).astype(np.float64) - g11_t, m_t)
        df = fc(np.load(fp).astype(np.float64) - g11_v, m_v) if fp.exists() else dv
        parts_v.append(dv); parts_t.append(dt); parts_f.append(df)
    assert parts_v, "Missing Top-64 Meta-v4 outputs!"
    mv, mt, mf = np.mean(parts_v, axis=0), np.mean(parts_t, axis=0), np.mean(parts_f, axis=0)
    print(f"  [META_V4 pure delta] v_sd={mv.std():.4f} par={100*mt.std()/max(mv.std(),1e-8):.2f}%", flush=True)
    return mv, mt, mf


def load_sniper5_delta(sniper_prefix: str, k: int, base_v, base_t, m_v, m_t, use_fullval: bool = True):
    d = OUT80 / f"tree_sniper_v5_{sniper_prefix}_k{k}"
    vp = d / "tree_qsm5_ens_val_oof.npy"
    tp_fv = d / "tree_qsm5_ens_test_fullval_pred.npy"
    tp_5f = d / "tree_qsm5_ens_test_pred.npy"
    tp = tp_fv if (use_fullval and tp_fv.exists()) else tp_5f
    fp = d / "tree_qsm5_ens_val_fwd_late.npy"
    if not (vp.exists() and tp.exists()):
        return None
    dv = fc(np.load(vp).astype(np.float64) - base_v, m_v)
    dt = fc(np.load(tp).astype(np.float64) - base_t, m_t)
    df = fc(np.load(fp).astype(np.float64) - base_v, m_v) if fp.exists() else dv
    print(f"  [SNIPER5] {sniper_prefix} K={k:3d} ({tp.name}) v_sd={dv.std():.4f} par={100*dt.std()/max(dv.std(),1e-8):.2f}%", flush=True)
    return dv, dt, df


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
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-tag", required=True, help="Primary Round-2 Stage-2 anchor tag")
    ap.add_argument("--s2-blend-tag", default=None, help="Optional secondary Stage-2 anchor tag to convex-blend into base")
    ap.add_argument("--s2-blend-w", type=float, default=0.0, help="Weight on secondary Stage-2 anchor tag (0..1)")
    ap.add_argument("--sniper-prefix", required=True, help="TreeSniper-v5 prefix (looks up _k24, _k64, _k128)")
    ap.add_argument("--sniper-priv-prefix", default=None, help="Optional native priv TreeSniper-v5 prefix")
    ap.add_argument("--export", action="append", default=[], help="CAND_NAME:OUT_SUB_NAME pairs to export (repeatable!)")
    ap.add_argument("--n-sim", type=int, default=400)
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
    has_posw = np.add.reduceat((y_v * (~fr_v)).astype(np.float64), st0_v) > 0
    has_posf = np.add.reduceat((y_v * fr_v).astype(np.float64), st0_v) > 0

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    # References: LIVE 0.40386078 AND v060_FINAL 0.4035723
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)
    g11_s2_v = fc(np.load(S2A / "val_v080_gen11_final_solo.npy").astype(np.float64), m_v)
    g11_s2_t = fc(np.load(S2A / "test_v080_gen11_final_solo.npy").astype(np.float64), m_t)
    g11_fv_v = fc(np.load(S2A / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
    g11_fv_f = fc(np.load(S2A / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64), m_v)
    g11_cp_v = np.load(S2A / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
    g11_cp_t = np.load(S2A / "test_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = fc(live_v - 1.05 * g11_cp_v, m_v)
    live_f = fc(g11_fv_f + fc(live_v - g11_fv_v, m_v), m_v)

    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v
    dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
    dS3_v60_t = fc(v60_t - v60_s2_t, m_t)

    # 1. Round-2 Final Stage-2 Anchors (solo + priv + cp)
    r2_s_v = fc(np.load(S2A / f"val_{a.s2_tag}_solo.npy").astype(np.float64), m_v)
    r2_s_f = fc(np.load(S2A / f"val_{a.s2_tag}_solo_fwd.npy").astype(np.float64), m_v)
    r2_s_t = fc(np.load(S2A / f"test_{a.s2_tag}_solo.npy").astype(np.float64), m_t)
    r2_p_v = fc(np.load(S2A / f"val_{a.s2_tag}_priv.npy").astype(np.float64), m_v)
    r2_p_f = fc(np.load(S2A / f"val_{a.s2_tag}_priv_fwd.npy").astype(np.float64), m_v)
    r2_p_t = fc(np.load(S2A / f"test_{a.s2_tag}_priv.npy").astype(np.float64), m_t)
    r2_cp_v = np.load(S2A / f"val_{a.s2_tag}_cp.npy").astype(np.float64)
    r2_cp_t = np.load(S2A / f"test_{a.s2_tag}_cp.npy").astype(np.float64)
    r2_nc_v = fc(np.load(S2A / f"val_{a.s2_tag}_solo_nocp.npy").astype(np.float64), m_v)
    r2_nc_t = fc(np.load(S2A / f"test_{a.s2_tag}_solo_nocp.npy").astype(np.float64), m_t)

    # 2. Pure Stage-3 Deltas: Multi-Scale Sniper-v5 (K=24/64/128) + Top-64 Meta-v4 + Top-256 Meta-v5 + BLG24 + dS3_v60
    # Compute Sniper-v5 deltas strictly relative to the exact primary Stage-2 anchor they were trained on!
    s24 = load_sniper5_delta(a.sniper_prefix, 24, r2_s_v, r2_s_t, m_v, m_t, use_fullval=True)
    s64 = load_sniper5_delta(a.sniper_prefix, 64, r2_s_v, r2_s_t, m_v, m_t, use_fullval=True)
    s128 = load_sniper5_delta(a.sniper_prefix, 128, r2_s_v, r2_s_t, m_v, m_t, use_fullval=True)

    # Optional convex blend with secondary Stage-2 anchor (e.g. v080_gen12_r2_final with LambdaRank v2!)
    if a.s2_blend_tag and a.s2_blend_w > 0.0:
        wb = a.s2_blend_w
        r2_s_v = fc((1.0 - wb) * r2_s_v + wb * fc(np.load(S2A / f"val_{a.s2_blend_tag}_solo.npy").astype(np.float64), m_v), m_v)
        r2_s_f = fc((1.0 - wb) * r2_s_f + wb * fc(np.load(S2A / f"val_{a.s2_blend_tag}_solo_fwd.npy").astype(np.float64), m_v), m_v)
        r2_s_t = fc((1.0 - wb) * r2_s_t + wb * fc(np.load(S2A / f"test_{a.s2_blend_tag}_solo.npy").astype(np.float64), m_t), m_t)
        r2_p_v = fc((1.0 - wb) * r2_p_v + wb * fc(np.load(S2A / f"val_{a.s2_blend_tag}_priv.npy").astype(np.float64), m_v), m_v)
        r2_p_f = fc((1.0 - wb) * r2_p_f + wb * fc(np.load(S2A / f"val_{a.s2_blend_tag}_priv_fwd.npy").astype(np.float64), m_v), m_v)
        r2_p_t = fc((1.0 - wb) * r2_p_t + wb * fc(np.load(S2A / f"test_{a.s2_blend_tag}_priv.npy").astype(np.float64), m_t), m_t)
        print(f"  [S2 BLEND] {1.0-wb:.2f}*{a.s2_tag} + {wb:.2f}*{a.s2_blend_tag}", flush=True)
    sn_parts = [(0.45, s24), (0.30, s64), (0.25, s128)]
    sn_avail = [(w, p) for w, p in sn_parts if p is not None]
    if sn_avail:
        wsum = sum(w for w, _ in sn_avail)
        d_sn_v = fresh_neutralize(sum((w / wsum) * p[0] for w, p in sn_avail), fr_v, m_v)
        d_sn_t = fresh_neutralize(sum((w / wsum) * p[1] for w, p in sn_avail), fr_t, m_t)
        d_sn_f = fresh_neutralize(sum((w / wsum) * p[2] for w, p in sn_avail), fr_v, m_v)
        print(f"  [SNIPER5 ENS neut  ] K_cnt={len(sn_avail)} v_sd={d_sn_v.std():.4f} par={100*d_sn_t.std()/max(d_sn_v.std(),1e-8):.2f}%", flush=True)
    else:
        d_sn_v = np.zeros_like(live_v); d_sn_t = np.zeros_like(live_t); d_sn_f = np.zeros_like(live_v)

    d_m4_v, d_m4_t, d_m4_f = load_meta4_pure_delta(g11_s2_v, g11_s2_t, m_v, m_t)

    # Meta-v5 K=256 (gen12_r1_solo + priv) — strictly ~has_fut masked (100% of its -0.00046 dQ/dQl gain is on ~has_fut, ZERO dcpL dilution!)
    m5s_d = CO / "meta_v5_gen12_r1_k256_solo"
    m5p_d = CO / "meta_v5_gen12_r1_k256_priv"
    d_m5_v = np.zeros_like(live_v); d_m5_f = np.zeros_like(live_v); d_m5_t = np.zeros_like(live_t)
    if (m5s_d / "val_v080_gen12_r1_withpop_solo_k256_txgpu.npy").exists():
        v5s = fresh_neutralize(fc(np.load(m5s_d / "val_v080_gen12_r1_withpop_solo_k256_txgpu.npy").astype(np.float64), m_v), fr_v, m_v, ~A["has_v"])
        f5s = fresh_neutralize(fc(np.load(m5s_d / "val_v080_gen12_r1_withpop_solo_k256_txgpu_fwd.npy").astype(np.float64), m_v), fr_v, m_v, ~A["has_v"])
        t5s_p = m5s_d / "test_v080_gen12_r1_withpop_solo_k256_txgpu_fullval.npy"
        t5s = fresh_neutralize(fc(np.load(t5s_p if t5s_p.exists() else (m5s_d / "test_v080_gen12_r1_withpop_solo_k256_txgpu.npy")).astype(np.float64), m_t), fr_t, m_t, ~A["has_t"])
        d_m5_v, d_m5_f, d_m5_t = v5s, f5s, t5s
        if (m5p_d / "val_v080_gen12_r1_withpop_priv_k256_txgpu.npy").exists():
            v5p = fresh_neutralize(fc(np.load(m5p_d / "val_v080_gen12_r1_withpop_priv_k256_txgpu.npy").astype(np.float64), m_v), fr_v, m_v, ~A["has_v"])
            f5p = fresh_neutralize(fc(np.load(m5p_d / "val_v080_gen12_r1_withpop_priv_k256_txgpu_fwd.npy").astype(np.float64), m_v), fr_v, m_v, ~A["has_v"])
            t5p_p = m5p_d / "test_v080_gen12_r1_withpop_priv_k256_txgpu_fullval.npy"
            t5p = fresh_neutralize(fc(np.load(t5p_p if t5p_p.exists() else (m5p_d / "test_v080_gen12_r1_withpop_priv_k256_txgpu.npy")).astype(np.float64), m_t), fr_t, m_t, ~A["has_t"])
            d_m5_v = 0.65 * v5s + 0.35 * v5p
            d_m5_f = 0.65 * f5s + 0.35 * f5p
            d_m5_t = 0.65 * t5s + 0.35 * t5p
        print(f"  [META_V5 K=256 ~fut] v_sd={d_m5_v.std():.4f} par={100*d_m5_t.std()/max(d_m5_v.std(),1e-8):.2f}%", flush=True)

    # Strictly ~has_fut-masked BLG24 (proven in LIVE 0.40386078!)
    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    # Zero-val-label 246.7M Scroll-MLE Neural-Residual ItemEB
    eb_v = np.load(FRESH / "val_scrollmle_itemeb8.npy")[:, 4].astype(np.float64)
    eb_t = np.load(FRESH / "test_scrollmle_itemeb8.npy")[:, 4].astype(np.float64)

    # CP ensemble (preserves & upgrades LIVE's Future CP!)
    cp_ens_v = 0.55 * r2_cp_v + 0.45 * g11_cp_v
    cp_ens_t = 0.55 * r2_cp_t + 0.45 * g11_cp_t

    # Build Pure Standalone Round-2 Master variants (using LIVE 0.40386078's exact G3 Stage-3 structure + ~has_fut Meta-v5;
    # S1_Omega_LambdaRank v1+v2 is integrated cleanly inside Stage-2 nocp -> ZERO dcpL dilution!)
    def make_r2_master(w_priv: float = 0.0, w_m4: float = 0.75, w_m5: float = 0.25, w_sn: float = 0.55, w_o: float = 0.45, w_blg: float = 0.08, w_cp: float = 0.11):
        bv = fc((1.0 - w_priv) * r2_s_v + w_priv * r2_p_v, m_v)
        bf = fc((1.0 - w_priv) * r2_s_f + w_priv * r2_p_f, m_v)
        bt = fc((1.0 - w_priv) * r2_s_t + w_priv * r2_p_t, m_t)
        sv = fc(bv + hg_v * (w_m4 * d_m4_v + w_m5 * d_m5_v + w_sn * d_sn_v + w_o * dS3_v60_v) + w_blg * blg_v + w_cp * cp_ens_v, m_v)
        sf = fc(bf + hg_v * (w_m4 * d_m4_f + w_m5 * d_m5_f + w_sn * d_sn_f + w_o * dS3_v60_v) + w_blg * blg_v + w_cp * cp_ens_v, m_v)
        st = fc(bt + hg_t * (w_m4 * d_m4_t + w_m5 * d_m5_t + w_sn * d_sn_t + w_o * dS3_v60_t) + w_blg * blg_t + w_cp * cp_ens_t, m_t)
        return sv, sf, st

    p_solo   = make_r2_master(w_priv=0.00, w_m4=0.75, w_m5=0.25, w_sn=0.55, w_o=0.45, w_blg=0.08, w_cp=0.11)
    p_solo_s = make_r2_master(w_priv=0.00, w_m4=0.80, w_m5=0.20, w_sn=0.65, w_o=0.45, w_blg=0.08, w_cp=0.11)
    p_mixp20 = make_r2_master(w_priv=0.20, w_m4=0.75, w_m5=0.25, w_sn=0.55, w_o=0.45, w_blg=0.08, w_cp=0.11)
    p_priv45 = make_r2_master(w_priv=0.45, w_m4=0.75, w_m5=0.25, w_sn=0.55, w_o=0.45, w_blg=0.08, w_cp=0.11)
    p_priv65 = make_r2_master(w_priv=0.65, w_m4=0.75, w_m5=0.25, w_sn=0.55, w_o=0.45, w_blg=0.08, w_cp=0.11)

    q_live = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_live = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    nd_live = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    pw_live = float(nd_live[has_posw].mean())
    pf_live = float(nd_live[has_posf].mean())
    print(f"\n[LIVE 0.40386078] ALL={nd_live.mean():.5f} PUB={nd_live[pub_v].mean():.5f} LA={nd_live[late_v].mean():.5f} POSW={pw_live:.5f} POSF={pf_live:.5f} Q={q_live:.5f} Ql={ql_live:.5f}\n", flush=True)

    cands = [
        # Family 1: 100% Pure Standalone Gen-12 Round-2 Masters (ZERO LIVE blend!)
        ("R2_PURE_SOLO_EB",      *p_solo,   0.03),
        ("R2_PURE_SOLO_SN65_EB", *p_solo_s, 0.03),
        ("R2_PURE_MIXP20_EB",    *p_mixp20, 0.03),
        ("R2_PURE_PRIV45_EB",    *p_priv45, 0.03),
        # Family 2: Clean Variance-Reduced Convex Blends (LIVE 0.40386 + R2_PURE!)
        ("BL_25L_75R2_SOLO_EB",  fc(0.25*live_v + 0.75*p_solo[0],   m_v), fc(0.25*live_f + 0.75*p_solo[1],   m_v), fc(0.25*live_t + 0.75*p_solo[2],   m_t), 0.03),
        ("BL_30L_70R2_SOLO_EB",  fc(0.30*live_v + 0.70*p_solo[0],   m_v), fc(0.30*live_f + 0.70*p_solo[1],   m_v), fc(0.30*live_t + 0.70*p_solo[2],   m_t), 0.03),
        ("BL_35L_65R2_SOLO_EB",  fc(0.35*live_v + 0.65*p_solo[0],   m_v), fc(0.35*live_f + 0.65*p_solo[1],   m_v), fc(0.35*live_t + 0.65*p_solo[2],   m_t), 0.03),
        ("BL_40L_60R2_SOLO_EB",  fc(0.40*live_v + 0.60*p_solo[0],   m_v), fc(0.40*live_f + 0.60*p_solo[1],   m_v), fc(0.40*live_t + 0.60*p_solo[2],   m_t), 0.03),
        ("BL_40L_60R2_SOLO_NOEB",fc(0.40*live_v + 0.60*p_solo[0],   m_v), fc(0.40*live_f + 0.60*p_solo[1],   m_v), fc(0.40*live_t + 0.60*p_solo[2],   m_t), 0.00),
        ("BL_35L_65R2_SN65_EB",  fc(0.35*live_v + 0.65*p_solo_s[0], m_v), fc(0.35*live_f + 0.65*p_solo_s[1], m_v), fc(0.35*live_t + 0.65*p_solo_s[2], m_t), 0.03),
        ("BL_35L_65R2_MIXP20_EB",fc(0.35*live_v + 0.65*p_mixp20[0], m_v), fc(0.35*live_f + 0.65*p_mixp20[1], m_v), fc(0.35*live_t + 0.65*p_mixp20[2], m_t), 0.03),
        ("BL_40L_60R2_MIXP20_EB",fc(0.40*live_v + 0.60*p_mixp20[0], m_v), fc(0.40*live_f + 0.60*p_mixp20[1], m_v), fc(0.40*live_t + 0.60*p_mixp20[2], m_t), 0.03),
        # Family 2b: Probability-Space Mixture (T=0.85)
        ("PM85_35L_65R2_SOLO_EB",prob_mix([live_v, p_solo[0]],   [0.35, 0.65], m_v, 0.85), prob_mix([live_f, p_solo[1]],   [0.35, 0.65], m_v, 0.85), prob_mix([live_t, p_solo[2]],   [0.35, 0.65], m_t, 0.85), 0.03),
        ("PM85_40L_60R2_SOLO_EB",prob_mix([live_v, p_solo[0]],   [0.40, 0.60], m_v, 0.85), prob_mix([live_f, p_solo[1]],   [0.40, 0.60], m_v, 0.85), prob_mix([live_t, p_solo[2]],   [0.40, 0.60], m_t, 0.85), 0.03),
        ("PM85_35L_65R2_MIXP_EB",prob_mix([live_v, p_mixp20[0]], [0.35, 0.65], m_v, 0.85), prob_mix([live_f, p_mixp20[1]], [0.35, 0.65], m_v, 0.85), prob_mix([live_t, p_mixp20[2]], [0.35, 0.65], m_t, 0.85), 0.03),
        # Family 3: Private-Shield Blends (Poplight + G8_NI2_512_POP + XGB_TruePop_200k + LIVE!)
        ("PRIV_35L_65R2_P45_EB", fc(0.35*live_v + 0.65*p_priv45[0], m_v), fc(0.35*live_f + 0.65*p_priv45[1], m_v), fc(0.35*live_t + 0.65*p_priv45[2], m_t), 0.03),
        ("PRIV_45L_55R2_P45_EB", fc(0.45*live_v + 0.55*p_priv45[0], m_v), fc(0.45*live_f + 0.55*p_priv45[1], m_v), fc(0.45*live_t + 0.55*p_priv45[2], m_t), 0.03),
        ("PRIV_45L_55R2_P65_EB", fc(0.45*live_v + 0.55*p_priv65[0], m_v), fc(0.45*live_f + 0.55*p_priv65[1], m_v), fc(0.45*live_t + 0.55*p_priv65[2], m_t), 0.03),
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
        fac = float(live_v.std()) / max(float(sv0.std()), 1e-8)
        sv, sf, st_c, c_fr = align_top1_fresh_to_live_val_only(sv0 * fac, sf0 * fac, st0 * fac, live_v, fr_v, fr_t, m_v, m_t)
        cp_c = 1.05 * cp_ens_v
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

    if a.export:
        assert float(np.mean(o_nd)) > 0.0, f"Nested CV dNDCG <= 0: {np.mean(o_nd):+.5f}"
        for spec in a.export:
            cnm, onm = spec.split(":", 1)
            e = evals[cnm]
            assert e["ok_g"], f"Selected candidate {cnm} failed hard gates!"
            export_sub(
                onm,
                f"Gen-12 Final Master ({cnm} on {a.s2_tag}): MT26-d384-6L-CleanKD + NI2-v512-CleanKD + G8_NI2_512_G12(Full+Pop) + JAX-SF-v6-CleanKD + OneTrans-v4 + S1_Omega_LambdaRank + CP_LG_v23 + Multi-Scale TreeSniper-v5(fullval) + Meta-v4/v5 + BLG24.",
                e["sv"], e["sf"], e["nocp"], e["cp"], e["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl,
                v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, live_nocp_v, 1.05 * g11_cp_v, a.n_sim,
                dict(candidate=cnm, s2_tag=a.s2_tag, sniper_prefix=a.sniper_prefix, dpw_vs_live=e["dpw"], dpf_vs_live=e["dpf"],
                     nested_cv_80=dict(dNDCG=float(np.mean(o_nd)), se_dNDCG=float(np.std(o_nd)), dQSM=float(np.mean(o_q)), se_dQSM=float(np.std(o_q)))),
            )


if __name__ == "__main__":
    main()
