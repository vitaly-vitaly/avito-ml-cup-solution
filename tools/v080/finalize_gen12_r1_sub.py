#!/usr/bin/env python3
"""v080 GEN-12 ROUND-1 (Pure Scroll-MLE v2 + Meta-v6 K=256) Audit & Submission Exporter!

Audits directly against BOTH:
  1. LIVE ALL-TIME RECORD: v080_gen11_gpu_fullval (0.40386078 LB, ALL=0.40819, LA=0.40680, Q=3.67554, Ql=3.67152)
  2. v060_FINAL (0.4035723 LB)

Enforces ALL 12 Hard Competition Invariants + 80-Split User-Grouped Nested CV + validate_submission!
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


def fresh_neutralize(arr: np.ndarray, fr: np.ndarray, m: np.ndarray, mask_rows: np.ndarray | None = None) -> np.ndarray:
    m_fr = fr if mask_rows is None else (fr & mask_rows)
    m_wm = (~fr) if mask_rows is None else ((~fr) & mask_rows)
    if not (m_fr.any() and m_wm.any()):
        return fc(arr, m)
    gap = float(arr[m_fr].mean() - arr[m_wm].mean())
    out = arr - gap * fr.astype(np.float64)
    if mask_rows is not None:
        out = np.where(mask_rows, out, 0.0)
    return fc(out, m)


def load_meta_delta(d: Path, pref: str, m_v: np.ndarray, m_t: np.ndarray, fr_v: np.ndarray, fr_t: np.ndarray, use_fullval: bool = True):
    """Load Meta-v5 or Meta-v6 OOF/FWD/TEST delta and freshness-neutralize cleanly."""
    candidates = [
        (d / f"val_{pref}_txgpu.npy", d / f"val_{pref}_txgpu_fwd.npy", d / f"test_{pref}_txgpu.npy", d / f"test_{pref}_txgpu_fullval.npy"),
        (d / "val_meta_v6_oof.npy", d / "val_meta_v6_fwd.npy", d / "test_meta_v6_5f.npy", d / "test_meta_v6_fullval.npy"),
        (d / "val_oof_delta.npy", d / "val_fwd_delta.npy", d / "test_delta_5f.npy", d / "test_delta_fullval.npy"),
        (d / "val_delta_oof.npy", d / "val_delta_fwd.npy", d / "test_delta.npy", d / "test_delta_fullval.npy"),
    ]
    found = None
    for vp, fp, tp5, tpf in candidates:
        if vp.exists() and tp5.exists():
            found = (vp, fp, tp5, tpf)
            break
    if found is None:
        return None
    vp, fp, tp5, tpf = found
    v5_raw = fc(np.load(vp).astype(np.float64), m_v)
    vf_raw = fc(np.load(fp).astype(np.float64), m_v) if fp.exists() else v5_raw.copy()
    t_use = tpf if (use_fullval and tpf.exists()) else tp5
    tt_raw = fc(np.load(t_use).astype(np.float64), m_t)
    nz_vf = np.abs(vf_raw) > 1e-8
    v5 = fresh_neutralize(v5_raw, fr_v, m_v)
    vf = fresh_neutralize(vf_raw, fr_v, m_v, nz_vf)
    tt = fresh_neutralize(tt_raw, fr_t, m_t)
    par = 100.0 * tt.std() / max(v5.std(), 1e-8)
    print(f"  [META-FN] {d.name:28s} v_sd={v5.std():.4f} vf_sd={vf[nz_vf].std():.4f} t_sd={tt.std():.4f} ({'FV' if t_use==tpf else '5F'}) par={par:.1f}%", flush=True)
    return v5, vf, tt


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
    assert abs(w_v60["dfr"]) <= 3.0, f"dfr60 gate FAILED: {w_v60['dfr']:+.2f}%"
    assert w_v60["dcp"] >= 0.0, f"dcp60 gate FAILED: {w_v60['dcp']:+.4f}"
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
    ap.add_argument("--s2-tag", default="v080_gen12_r1")
    ap.add_argument("--meta6-dir", default="meta_v6_pre292k_gen12_r1_solo")
    ap.add_argument("--meta6-pref", default="v080_gen12_r1_solo")
    ap.add_argument("--pick", default=None)
    ap.add_argument("--name", default="v080_gen12_r1_purescroll")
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
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    # References: LIVE 0.40386078 AND v060_FINAL 0.4035723
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)
    g11_s2_v = fc(np.load(S2A / "val_v080_gen11_final_solo.npy").astype(np.float64), m_v)
    g11_s2_f = fc(np.load(S2A / "val_v080_gen11_final_solo_fwd.npy").astype(np.float64), m_v)
    g11_s2_t = fc(np.load(S2A / "test_v080_gen11_final_solo.npy").astype(np.float64), m_t)
    g11_cp_v = np.load(S2A / "val_v080_gen11_final_cp.npy").astype(np.float64)
    g11_nocp_v = live_v - 1.05 * g11_cp_v
    # Extract LIVE Stage-3 delta (Meta-v4 + Sniper v5) cleanly!
    live_s3_v = fc(live_v - g11_s2_v, m_v)
    live_s3_t = fc(live_t - g11_s2_t, m_t)
    live_f = fc(g11_s2_f + live_s3_v, m_v)

    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v

    # Load Gen-12 Stage-2 Solo & Priv anchors
    g12_s_v = fc(np.load(S2A / f"val_{a.s2_tag}_solo.npy").astype(np.float64), m_v)
    g12_s_f = fc(np.load(S2A / f"val_{a.s2_tag}_solo_fwd.npy").astype(np.float64), m_v)
    g12_s_t = fc(np.load(S2A / f"test_{a.s2_tag}_solo.npy").astype(np.float64), m_t)
    g12_p_v = fc(np.load(S2A / f"val_{a.s2_tag}_priv.npy").astype(np.float64), m_v)
    g12_p_f = fc(np.load(S2A / f"val_{a.s2_tag}_priv_fwd.npy").astype(np.float64), m_v)
    g12_p_t = fc(np.load(S2A / f"test_{a.s2_tag}_priv.npy").astype(np.float64), m_t)
    g12_cp_v = np.load(S2A / f"val_{a.s2_tag}_cp.npy").astype(np.float64)
    g12_nocp_v = np.load(S2A / f"val_{a.s2_tag}_solo_nocp.npy").astype(np.float64)
    # Match scale to LIVE Stage-2 before delta mixing
    fac12 = float(g11_s2_v.std()) / max(float(g12_s_v.std()), 1e-8)
    g12_s_v *= fac12; g12_s_f *= fac12; g12_s_t *= fac12
    g12_p_v *= fac12; g12_p_f *= fac12; g12_p_t *= fac12

    # Balanced Solo+Priv Gen-12 Stage-2 (75% Solo + 25% Priv for private LB fresh robustness!)
    g12_sp_v = 0.75 * g12_s_v + 0.25 * g12_p_v
    g12_sp_f = 0.75 * g12_s_f + 0.25 * g12_p_f
    g12_sp_t = 0.75 * g12_s_t + 0.25 * g12_p_t

    # Load ALL available Stage-3 Meta engines (Meta-v6 K=256 + Meta-v5 K=256 + K=128)
    m6_main = load_meta_delta(CO / a.meta6_dir, a.meta6_pref, m_v, m_t, fr_v, fr_t, True)
    m6_mt24 = load_meta_delta(CO / "meta_v6_pre292k_mt24_solo", "v080_gen115_solo", m_v, m_t, fr_v, fr_t, True)
    m5_s = load_meta_delta(CO / "meta_v5_l4_k256_solo", "v080_gen11_fullval_solo_k256", m_v, m_t, fr_v, fr_t, True)
    m5_p = load_meta_delta(CO / "meta_v5_l4_k256_priv", "v080_gen11_fullval_priv_k256", m_v, m_t, fr_v, fr_t, True)
    m5_115 = load_meta_delta(CO / "meta_v5_l4_gen115_k256_solo", "v080_gen115_solo_k256", m_v, m_t, fr_v, fr_t, True)
    m5_128 = load_meta_delta(CO / "meta_v5_k128_ndcg_solo", "v080_gen11_fullval_solo_k128", m_v, m_t, fr_v, fr_t, True)

    m5_parts = [x for x in (m5_s, m5_p, m5_115, m5_128) if x is not None]
    w5 = [0.35, 0.20, 0.25, 0.20][:len(m5_parts)]
    w5 = [w / sum(w5) for w in w5]
    e5_v = sum(w * x[0] for w, x in zip(w5, m5_parts)) if m5_parts else np.zeros_like(live_v)
    e5_f = sum(w * x[1] for w, x in zip(w5, m5_parts)) if m5_parts else np.zeros_like(live_v)
    e5_t = sum(w * x[2] for w, x in zip(w5, m5_parts)) if m5_parts else np.zeros_like(live_t)

    m6_parts = [x for x in (m6_main, m6_mt24) if x is not None]
    if m6_parts:
        w6m = [0.65, 0.35][:len(m6_parts)]
        w6m = [w / sum(w6m) for w in w6m]
        e6_v = sum(w * x[0] for w, x in zip(w6m, m6_parts))
        e6_f = sum(w * x[1] for w, x in zip(w6m, m6_parts))
        e6_t = sum(w * x[2] for w, x in zip(w6m, m6_parts))
    else:
        e6_v, e6_f, e6_t = np.zeros_like(live_v), np.zeros_like(live_v), np.zeros_like(live_t)

    # Zero-shot Meta-v6 K=256 (100% ZERO val labels, trained ONLY on 243k train_292k feeds!)
    zs_v, zs_t = np.zeros_like(live_v), np.zeros_like(live_t)
    for zd in (CO / a.meta6_dir, CO / "meta_v6_pre292k_mt24_solo"):
        if (zd / "val_zeroshot.npy").exists() and (zd / "test_zeroshot.npy").exists():
            zv = fresh_neutralize(fc(np.load(zd / "val_zeroshot.npy").astype(np.float64), m_v), fr_v, m_v)
            zt = fresh_neutralize(fc(np.load(zd / "test_zeroshot.npy").astype(np.float64), m_t), fr_t, m_t)
            zs_v, zs_t = zv, zt
            print(f"  [META6-ZS] loaded {zd.name} v_sd={zv.std():.4f} t_sd={zt.std():.4f} par={100*zt.std()/max(zv.std(),1e-8):.1f}%", flush=True)
            break

    q_live = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_live = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    nd_live = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    print(f"\n[LIVE 0.40386078] ALL={nd_live.mean():.5f} LA={nd_live[late_v].mean():.5f} Q={q_live:.5f} Ql={ql_live:.5f}\n", flush=True)

    # Candidate grid: (name, w_g12_s2, use_sp, w_live_s3, w_m5, w_m6, w_zs, use_hg)
    specs = [
        ("G12_PURE_S2_SOLO",       1.00, False, 0.00, 0.00, 0.00, 0.00, False),
        ("G12_S2_SOLO_LIVES3",     1.00, False, 1.00, 0.00, 0.00, 0.00, False),
        ("G12_S2_SOLO_M5_22",      1.00, False, 0.85, 0.22, 0.00, 0.00, True),
        ("G12_S2_SP_M5_25",        1.00, True,  0.85, 0.25, 0.00, 0.00, True),
        ("G12_S2_SOLO_M5M6",       1.00, False, 0.75, 0.18, 0.22, 0.00, True),
        ("G12_S2_SP_M5M6_HG",      1.00, True,  0.75, 0.18, 0.22, 0.00, True),
        ("G12_S2_SP_M5M6_UG",      1.00, True,  0.75, 0.16, 0.22, 0.00, False),
        ("G12_S2_SP_M6_HEAVY",     1.00, True,  0.60, 0.12, 0.35, 0.00, True),
        ("G12_S2_SP_M5M6_ZS",      1.00, True,  0.70, 0.16, 0.22, 0.15, True),
        ("HYB_75G12_25G11_M5M6",   0.75, True,  0.80, 0.18, 0.22, 0.00, True),
        ("HYB_60G12_40G11_M5M6",   0.60, True,  0.85, 0.20, 0.20, 0.00, True),
    ]

    st_off = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st_off), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st_off)) + mx[st_off]
        pos = np.add.reduceat(y_v, st_off)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st_off) / np.maximum(pos, 1.0), 0.0)

    q_live_f = per_feed_qsm(live_v)
    evals = {}
    for nm, wg12, use_sp, wls3, wm5, wm6, wzs, use_hg in specs:
        if wm6 > 0 and not m6_parts:
            continue
        if wzs > 0 and zs_v.std() < 1e-8:
            continue
        gv = hg_v if use_hg else 1.0
        gt = hg_t if use_hg else 1.0
        base_v = wg12 * (g12_sp_v if use_sp else g12_s_v) + (1.0 - wg12) * g11_s2_v
        base_f = wg12 * (g12_sp_f if use_sp else g12_s_f) + (1.0 - wg12) * g11_s2_f
        base_t = wg12 * (g12_sp_t if use_sp else g12_s_t) + (1.0 - wg12) * g11_s2_t
        dv = wls3 * live_s3_v + gv * (wm5 * e5_v + wm6 * e6_v) + wzs * zs_v
        df = wls3 * live_s3_v + gv * (wm5 * e5_f + wm6 * e6_f) + wzs * zs_v
        dt = wls3 * live_s3_t + gt * (wm5 * e5_t + wm6 * e6_t) + wzs * zs_t
        sv = fc(base_v + dv, m_v)
        sf = fc(base_f + df, m_v)
        st = fc(base_t + dt, m_t)
        cp_c = wg12 * g12_cp_v + (1.0 - wg12) * 1.05 * g11_cp_v
        nocp_c = sv - cp_c

        wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, live_v, live_t, g11_nocp_v, 1.05 * g11_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        w6 = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        print(
            f"  {nm:24s} | ALL={wl['ALL']:.5f}({wl['dALL']:+.5f}) LA={wl['LATE']:.5f}({wl['dLATE']:+.5f}) "
            f"FWD={wl['FWD']:.5f}({wl['dFWD']:+.5f}) | Q={wl['Q']:.5f}({wl['Q']-q_live:+.5f}) "
            f"Ql={wl['Ql']:.5f}({wl['Ql']-ql_live:+.5f}) Qlf={wl['Qlf']:.5f} | "
            f"dcp60={w6['dcp']:+.3f} dfr60={w6['dfr']:+.2f}% par={wl['par']:.2f}%",
            flush=True,
        )
        evals[nm] = dict(sv=sv, sf=sf, st=st, nocp=nocp_c, cp=cp_c, wl=wl, w6=w6,
                         nd=ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"], qf=per_feed_qsm(sv))

    cand_names = [nm for nm, e in evals.items() if abs(e["w6"]["dfr"]) <= 3.0 and e["w6"]["dcp"] >= 0.0 and e["wl"]["par"] >= 99.5]
    if not cand_names:
        cand_names = list(evals.keys())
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
    print(f"\n=== 80-SPLIT NESTED CV (vs LIVE 0.40386078) ===")
    print(f"  Out-of-sample dNDCG = {np.mean(o_nd):+.5f} ± {np.std(o_nd):.5f} | dQSM = {np.mean(o_q):+.5f} ± {np.std(o_q):.5f}")
    print("  Wins:", ", ".join(f"{cand_names[i]}:{w}/80" for i, w in sorted(wins.items(), key=lambda x: -x[1]) if w > 0), flush=True)

    pick = a.pick or cand_names[max(wins, key=wins.get)]
    print(f"\n[SELECTED] {pick}", flush=True)
    if a.write:
        e = evals[pick]
        export_sub(
            a.name,
            f"Gen-12 R1 Pure Scroll-MLE v2 ({a.s2_tag}) + Stage-3 Meta-v6/v5 K=256 ({pick}) strictly audited vs LIVE 0.40386078 & v060_FINAL.",
            e["sv"], e["sf"], e["nocp"], e["cp"], e["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl,
            v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, g11_nocp_v, 1.05 * g11_cp_v, a.n_sim,
            dict(candidate=pick, s2_tag=a.s2_tag),
        )


if __name__ == "__main__":
    main()
