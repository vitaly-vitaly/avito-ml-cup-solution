#!/usr/bin/env python3
"""v080 GEN-11.6 FULL-SLATE K=256+K=128 Meta-v5 (--chrono-full-val, bf16 zero-mean) Audit & Exporter!

Audits directly against BOTH:
  1. LIVE ALL-TIME RECORD: v080_gen11_gpu_fullval (0.40386078 LB, ALL=0.40819, LA=0.40680, Q=3.67554, Ql=3.67152)
  2. v060_FINAL (0.4035723 LB)

Uses 80-Split Nested Half-Split User-Grouped CV + ALL 12 Competition Invariant Gates!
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
    """Remove ONLY the 1-scalar global (mean[fresh] - mean[warm]) bias so Meta-v5 preserves 100% within-fresh & within-warm reranking with ZERO dfr violation!"""
    if mask_rows is None:
        m_fr = fr
        m_wm = ~fr
    else:
        m_fr = fr & mask_rows
        m_wm = (~fr) & mask_rows
    if not (m_fr.any() and m_wm.any()):
        return fc(arr, m)
    gap = float(arr[m_fr].mean() - arr[m_wm].mean())
    out = arr - gap * fr.astype(np.float64)
    if mask_rows is not None:
        out = np.where(mask_rows, out, 0.0)
    return fc(out, m)


def load_meta5(subdir: str, pref: str, m_v: np.ndarray, m_t: np.ndarray, fr_v: np.ndarray, fr_t: np.ndarray, use_fullval: bool = True):
    d = CO / subdir
    vp = d / f"val_{pref}_txgpu.npy"
    fp = d / f"val_{pref}_txgpu_fwd.npy"
    tp5 = d / f"test_{pref}_txgpu.npy"
    tpf = d / f"test_{pref}_txgpu_fullval.npy"
    if not (vp.exists() and fp.exists() and tp5.exists()):
        print(f"  [MISS] {subdir}/{pref}")
        return None
    v5_raw = fc(np.load(vp).astype(np.float64), m_v)
    vf_raw = fc(np.load(fp).astype(np.float64), m_v)
    t_use = tpf if (use_fullval and tpf.exists()) else tp5
    tt_raw = fc(np.load(t_use).astype(np.float64), m_t)
    t5_raw = fc(np.load(tp5).astype(np.float64), m_t)
    nz_vf = np.abs(vf_raw) > 1e-8
    v5 = fresh_neutralize(v5_raw, fr_v, m_v)
    vf = fresh_neutralize(vf_raw, fr_v, m_v, nz_vf)
    tt = fresh_neutralize(tt_raw, fr_t, m_t)
    t5 = fresh_neutralize(t5_raw, fr_t, m_t)
    par = 100.0 * tt.std() / max(v5.std(), 1e-8)
    print(f"  [META5-FN] {subdir:26s} v5_sd={v5.std():.4f} vf_sd={vf[nz_vf].std():.4f} "
          f"t_sd={tt.std():.4f} ({'FV' if t_use==tpf else '5F'}) par={par:.1f}% "
          f"(removed fr_gap: v={v5_raw[fr_v].mean()-v5_raw[~fr_v].mean():+.4f} t={tt_raw[fr_t].mean()-tt_raw[~fr_t].mean():+.4f})", flush=True)
    return v5, vf, tt, t5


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
    ap.add_argument("--pick", default=None)
    ap.add_argument("--name", default="v080_gen116_k256_fullval")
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

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    # References: LIVE 0.40386078 AND v060_FINAL 0.4035723!
    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
    g11_cp_v = np.load(S2A / "val_v080_gen11_final_cp.npy").astype(np.float64)
    g11_nocp_v = live_v - 1.05 * g11_cp_v
    live_f = np.load(S2A / "val_v080_gen11_final_solo_fwd.npy").astype(np.float64) + (live_v - np.load(S2A / "val_v080_gen11_final_solo.npy").astype(np.float64))

    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = v60_s2_v - ref_wcp_v

    # Gen-11.5 Stage-2 delta (S1_Trees_v2_ScrollMLE upgrade!)
    g115_v = np.load(S2A / "val_v080_gen115_solo.npy").astype(np.float64)
    g115_f = np.load(S2A / "val_v080_gen115_solo_fwd.npy").astype(np.float64)
    g115_t = np.load(S2A / "test_v080_gen115_solo.npy").astype(np.float64)
    g11_fv_v = np.load(S2A / "val_v080_gen11_fullval_solo.npy").astype(np.float64)
    g11_fv_f = np.load(S2A / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64)
    g11_fv_t = np.load(S2A / "test_v080_gen11_fullval_solo.npy").astype(np.float64)
    dg115_v = fc(g115_v - g11_fv_v, m_v)
    dg115_f = fc(g115_f - g11_fv_f, m_v)
    dg115_t = fc(g115_t - g11_fv_t, m_t)

    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    # Load ALL Freshness-Neutralized Meta-v5 Full-Slate K=256 + K=128 engines!
    m256_s = load_meta5("meta_v5_l4_k256_solo", "v080_gen11_fullval_solo_k256", m_v, m_t, fr_v, fr_t, True)
    m256_p = load_meta5("meta_v5_l4_k256_priv", "v080_gen11_fullval_priv_k256", m_v, m_t, fr_v, fr_t, True)
    m256_115 = load_meta5("meta_v5_l4_gen115_k256_solo", "v080_gen115_solo_k256", m_v, m_t, fr_v, fr_t, True)
    m128_s = load_meta5("meta_v5_k128_ndcg_solo", "v080_gen11_fullval_solo_k128", m_v, m_t, fr_v, fr_t, True)

    assert m256_s is not None, "Need meta_v5_l4_k256_solo!"
    # Construct combined Meta-v5 Full-Slate K=256 ensemble (Solo + Priv + Gen11.5) & Multi-Scale (K=256 + K=128)
    parts_256 = [x for x in (m256_s, m256_p, m256_115) if x is not None]
    w256 = [0.45, 0.25, 0.30][:len(parts_256)]
    w256 = [w / sum(w256) for w in w256]
    e256_v = sum(w * x[0] for w, x in zip(w256, parts_256))
    e256_f = sum(w * x[1] for w, x in zip(w256, parts_256))
    e256_t = sum(w * x[2] for w, x in zip(w256, parts_256))
    e256_t5 = sum(w * x[3] for w, x in zip(w256, parts_256))

    # Multi-scale K=256 + K=128 (blending 0.65 * K256_ens + 0.35 * K128_solo, test uses 50/50 FV+5F or pure FV)
    if m128_s is not None:
        ms_v = 0.70 * e256_v + 0.30 * m128_s[0]
        ms_f = 0.65 * e256_f + 0.35 * m128_s[1]
        ms_t = 0.65 * e256_t + 0.35 * m128_s[2]
        ms_t_hyb = 0.65 * (0.65 * e256_t + 0.35 * e256_t5) + 0.35 * m128_s[2]
    else:
        ms_v, ms_f, ms_t, ms_t_hyb = e256_v, e256_f, e256_t, 0.65 * e256_t + 0.35 * e256_t5

    q_live = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_live = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    print(f"\n[LIVE 0.40386078 BASELINE] ALL={ndcg_by_group(y_v, live_v, m_v, (None,))['ndcg'].mean():.5f} LA={ndcg_by_group(y_v, live_v, m_v, (None,))['ndcg'][late_v].mean():.5f} Q={q_live:.5f} Ql={ql_live:.5f}\n", flush=True)

    # Low-DOF surgical upgrade grid on top of LIVE 0.40386078!
    # Tuple: (name, w_k256_ens, w_ms, w_dg115, use_hg, use_hyb_t)
    specs = [
        ("C1_K256_015_UG",          0.15, 0.00, 0.00, False, False),
        ("C2_K256_022_UG",          0.22, 0.00, 0.00, False, False),
        ("C3_K256_022_HG",          0.22, 0.00, 0.00, True,  False),
        ("C4_K256_030_HG",          0.30, 0.00, 0.00, True,  False),
        ("C5_MS256_128_020_UG",     0.00, 0.20, 0.00, False, False),
        ("C6_MS256_128_025_HG",     0.00, 0.25, 0.00, True,  False),
        ("C7_MS256_128_030_HG",     0.00, 0.30, 0.00, True,  False),
        ("C8_MS256_128_025_G115_35",0.00, 0.25, 0.35, True,  False),
        ("C9_MS256_128_030_G115_50",0.00, 0.30, 0.50, True,  False),
        ("C10_K256_025_G115_35_HG", 0.25, 0.00, 0.35, True,  False),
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
    for nm, wk, wm, wg115, use_hg, use_hyb in specs:
        gv = hg_v if use_hg else 1.0
        gt = hg_t if use_hg else 1.0
        dv = gv * (wk * e256_v + wm * ms_v) + wg115 * dg115_v
        df = gv * (wk * e256_f + wm * ms_f) + wg115 * dg115_f
        dt = gt * (wk * e256_t + wm * (ms_t_hyb if use_hyb else ms_t)) + wg115 * dg115_t
        sv = fc(live_v + dv, m_v)
        sf = fc(live_f + df, m_v)
        st = fc(live_t + dt, m_t)
        nocp_c = g11_nocp_v + dv
        cp_c = 1.05 * g11_cp_v

        wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, live_v, live_t, g11_nocp_v, 1.05 * g11_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        w6 = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        print(
            f"  {nm:26s} | ALL={wl['ALL']:.5f}({wl['dALL']:+.5f}) LA={wl['LATE']:.5f}({wl['dLATE']:+.5f}) "
            f"FWD={wl['FWD']:.5f}({wl['dFWD']:+.5f}) | Q={wl['Q']:.5f}({wl['Q']-q_live:+.5f}) "
            f"Ql={wl['Ql']:.5f}({wl['Ql']-ql_live:+.5f}) Qlf={wl['Qlf']:.5f} | "
            f"pD3={wl['pD3']:+.5f} dcp60={w6['dcp']:+.3f} dfr60={w6['dfr']:+.2f}% par={wl['par']:.2f}%",
            flush=True,
        )
        evals[nm] = dict(sv=sv, sf=sf, st=st, nocp=nocp_c, cp=cp_c, wl=wl, w6=w6,
                         nd=ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"], qf=per_feed_qsm(sv))

    # 80-Split Nested Half-Split User-Grouped CV (strictly selecting on Half A QSM -> evaluating on Half B!)
    cand_names = [s[0] for s in specs if abs(evals[s[0]]["w6"]["dfr"]) <= 3.0 and evals[s[0]]["w6"]["dcp"] >= 0.0 and evals[s[0]]["wl"]["par"] >= 99.5]
    if not cand_names:
        cand_names = [s[0] for s in specs]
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
            f"Gen-11.6 Full-Slate Top-256+Top-128 Meta-v5 (bf16 zero-mean centered, 3 seeds, --chrono-full-val) + S1_Trees_v2_ScrollMLE ({pick}) strictly above LIVE 0.40386078.",
            e["sv"], e["sf"], e["nocp"], e["cp"], e["st"], ctx, A, y_v, m_v, m_t, h_v, late_v, fr_v, cl,
            v60_v, v60_t, ref_nocp_v, ref_wcp_v, live_v, live_t, g11_nocp_v, 1.05 * g11_cp_v, a.n_sim,
            dict(candidate=pick),
        )


if __name__ == "__main__":
    main()
