#!/usr/bin/env python3
"""v090 FINAL STAGE-3 BLEND & BREAKTHROUGH SUBMISSION EXPORTER (`finalize_v090_omega_sub.py`).

Combines any new v090 Stage-2 Omega anchor with:
  1. New Full-Slate K=256 `Meta-v7` (strictly `(fresh, warm)` mean-aligned so |dfr| <= 2%!)
  2. New Full-Slate K=256 `TreeSniper v6` (5-family exact `1/IDCG * M^0.20`, `--fullval-test`!)
  3. Optional calibrated anchor stability blend with LIVE Gen-11 Stage-3 deltas (ONLY if strictly improving Qlf & FWD!)

Enforces EVERY hard competition gate before writing `runs/submissions/v090_*.parquet` + `configs/v090_*.json`:
  - Official `validate_submission` vs `data/competition/sample_submission.parquet` (2,904,806 rows, 0 ties)
  - Exact `+1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t` overrides (`197` hits, `108/108` rank-1, `58/58` pub, `neg<0.08`)
  - Locked `flat_v049` ItemEB (`pr=0.80, al=0.50`)
  - Full slice audit vs LIVE (`0.40386078` LB / `0.40819` val): `ALL, LATE, FWD, M<50, M>160, H==256, X-COLD, Q, Ql, Qlf, par, dfr, dcp`!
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
LIVE_PARQUET = ROOT / "runs/submissions/v080_gen11_gpu_fullval.parquet"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
from tools.v090.finalize_live_repro import load_meta4, load_sniper5, per_feed_spearman_and_top1, sha256_file


def fresh_warm_zero_mean(delta: np.ndarray, m: np.ndarray, is_fr: np.ndarray) -> np.ndarray:
    """Remove per-(feed, is_fresh) mean offset from any Stage-3 residual delta so it NEVER shifts dfr!"""
    out = np.empty_like(delta, dtype=np.float64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for i in range(len(m)):
        a, b = int(co[i]), int(co[i + 1])
        d = delta[a:b]
        f = is_fr[a:b]
        res = d.copy()
        if f.any():
            res[f] -= res[f].mean()
        if (~f).any():
            res[~f] -= res[~f].mean()
        out[a:b] = res
    return out


def compute_pdf_diagnostics(sc: np.ndarray, y: np.ndarray, m: np.ndarray, cat: np.ndarray, fr: np.ndarray, rare_f: np.ndarray, hi_cat_f: np.ndarray) -> dict:
    """Compute all 8 PDF diagnostic slices (>10cats, Top1Cat%, WCatTop1%, RareCat, Top3_L1/Warm, L1_Top3_share, M<50, M>160)."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    t1_cat_ok = t1_cat_n = 0
    wc_ok = wc_n = 0
    l1_top3 = l1_tot = wm_top3 = wm_tot = 0
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e]
        sf = sc[s:e]
        cf = cat[s:e]
        frf = fr[s:e]
        pos = np.flatnonzero(yf > 0)
        if len(pos) > 0:
            top1_idx = int(np.argmax(sf))
            t1_cat_n += 1
            if cf[top1_idx] in set(cf[pos].tolist()):
                t1_cat_ok += 1
            for c_u in np.unique(cf[pos]):
                cm = cf == c_u
                if cm.sum() >= 2:
                    wc_n += 1
                    idx_c = np.flatnonzero(cm)
                    best_c = idx_c[int(np.argmax(sf[cm]))]
                    if yf[best_c] > 0:
                        wc_ok += 1
        k3 = min(3, e - s)
        top3 = np.argpartition(-sf, k3 - 1)[:k3]
        t3_m = np.zeros(e - s, dtype=bool)
        t3_m[top3] = True
        l1_top3 += int((t3_m & frf).sum())
        l1_tot += int(frf.sum())
        wm_top3 += int((t3_m & (~frf)).sum())
        wm_tot += int((~frf).sum())
    r_l1 = l1_top3 / max(l1_tot, 1)
    r_wm = wm_top3 / max(wm_tot, 1)
    return dict(
        gt10cat=float(nd[hi_cat_f].mean()),
        Top1Cat_pct=100.0 * t1_cat_ok / max(t1_cat_n, 1),
        WCatTop1_pct=100.0 * wc_ok / max(wc_n, 1),
        RareCat=float(nd[rare_f].mean()) if rare_f.any() else 0.0,
        Top3_L1_Warm=float(r_l1 / max(r_wm, 1e-8)),
        L1_Top3_share_pct=100.0 * l1_top3 / max(l1_top3 + wm_top3, 1),
        M_lt50=float(nd[m < 50].mean()),
        M_gt160=float(nd[m > 160].mean()),
    )


def apply_head_scale_top10(sc_base: np.ndarray, sc_alt: np.ndarray, m: np.ndarray, gamma: float, m_min: int = 129, top_k: int = 10) -> np.ndarray:
    """Verified Wave-0 P0.1 Head-Scale Top-10: blend top-K anchor candidates on long slates (M >= m_min)."""
    if gamma <= 0.0:
        return sc_base
    out = sc_base.copy()
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        if int(m[f]) < m_min:
            continue
        s, e = int(co[f]), int(co[f + 1])
        sb = sc_base[s:e]
        sa = sc_alt[s:e]
        k = min(top_k, e - s)
        top = np.argpartition(-sb, k - 1)[:k]
        # Preserve top-K mean so we never leak non-top-K items into top-K!
        d = sa[top] - sb[top]
        d = d - d.mean()
        out[s:e][top] = sb[top] + gamma * d
    return out


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-dir", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--meta7-dir", type=Path, default=None, help="Directory with val_meta_v7_oof.npy, val_meta_v7_fwd.npy, test_meta_v7_5f.npy / test_meta_v7_fullval.npy (pure deltas!)")
    ap.add_argument("--meta8-dir", type=Path, default=None, help="Directory with val_meta_v8_oof.npy, val_meta_v8_fwd.npy, test_meta_v8_5f.npy / test_meta_v8_fullval.npy (HierCat + ColdShield!)")
    ap.add_argument("--sniper6-dir", type=Path, default=None, help="Directory with tree_v6_ens_val_oof.npy, _val_fwd_late.npy, _test_pred.npy (base + delta)")
    ap.add_argument("--sniper6-b-dir", type=Path, default=None, help="Optional second-scale TreeSniper v6 directory (e.g., K=32 short-slate!)")
    ap.add_argument("--anchor-b-dir", type=Path, default=None, help="Optional second Stage-2 anchor directory to blend into solo anchor")
    ap.add_argument("--anchor-b-tag", default=None)
    ap.add_argument("--w-anchor-b", type=float, default=0.0)
    ap.add_argument("--w-live-s2", type=float, default=0.0, help="Optional stabilizer weight on LIVE Gen-11 Stage-2 anchor")
    ap.add_argument("--w-meta7", type=float, default=0.75)
    ap.add_argument("--w-meta8", type=float, default=0.0)
    ap.add_argument("--w-sniper6", type=float, default=0.55)
    ap.add_argument("--w-sniper6-b", type=float, default=0.0)
    ap.add_argument("--w-legacy-s3", type=float, default=0.35, help="Weight on LIVE Gen-11 Stage-3 delta (0.0 for pure v090 Stage-3!)")
    ap.add_argument("--catprior-dir", type=Path, default=None, help="Optional Stage-2 CatPrior residual dir")
    ap.add_argument("--catprior-tag", default="catprior_v2_omega")
    ap.add_argument("--w-catprior", type=float, default=0.0)
    ap.add_argument("--head-scale-gamma", type=float, default=0.0, help="Verified Wave-0 P0.1 Head-Scale Top-10 sharpening on M>=129")
    ap.add_argument("--head-scale-m", type=int, default=129)
    ap.add_argument("--w-blg", type=float, default=0.08)
    ap.add_argument("--w-cp", type=float, default=0.05)
    ap.add_argument("--meta7-test-mode", choices=["blend50", "fullval", "5f"], default="blend50")
    ap.add_argument("--no-sniper6-fw-align", action="store_true", help="Disable per-(feed, fresh/warm) zero-mean alignment on TreeSniper v6 delta")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v090/final_omega")
    ap.add_argument("--export-name", default=None, help="If set (must start with v090_), writes validated submission parquet + config!")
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
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    short_v = m_v < 50
    long_v = m_v > 160
    h256_v = (h_v == 256)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    # New Stage-2 Omega anchor
    solo_a_v = fc(np.load(a.anchor_dir / f"val_{a.tag}_solo.npy").astype(np.float64), m_v)
    solo_a_f = fc(np.load(a.anchor_dir / f"val_{a.tag}_solo_fwd.npy").astype(np.float64), m_v)
    solo_a_t = fc(np.load(a.anchor_dir / f"test_{a.tag}_solo.npy").astype(np.float64), m_t)
    solo_nocp_v = np.load(a.anchor_dir / f"val_{a.tag}_solo_nocp.npy").astype(np.float64)
    cp_v = np.load(a.anchor_dir / f"val_{a.tag}_cp.npy").astype(np.float64)
    cp_t = np.load(a.anchor_dir / f"test_{a.tag}_cp.npy").astype(np.float64)

    solo_v, solo_f, solo_t = solo_a_v.copy(), solo_a_f.copy(), solo_a_t.copy()
    if a.anchor_b_dir is not None and a.anchor_b_tag and a.w_anchor_b > 0.0:
        wb = float(a.w_anchor_b)
        wa = 1.0 - wb
        sb_v = fc(np.load(a.anchor_b_dir / f"val_{a.anchor_b_tag}_solo.npy").astype(np.float64), m_v)
        sb_f = fc(np.load(a.anchor_b_dir / f"val_{a.anchor_b_tag}_solo_fwd.npy").astype(np.float64), m_v)
        sb_t = fc(np.load(a.anchor_b_dir / f"test_{a.anchor_b_tag}_solo.npy").astype(np.float64), m_t)
        sb_nocp = np.load(a.anchor_b_dir / f"val_{a.anchor_b_tag}_solo_nocp.npy").astype(np.float64)
        sb_cp_v = np.load(a.anchor_b_dir / f"val_{a.anchor_b_tag}_cp.npy").astype(np.float64)
        sb_cp_t = np.load(a.anchor_b_dir / f"test_{a.anchor_b_tag}_cp.npy").astype(np.float64)
        solo_v = fc(wa * solo_a_v + wb * sb_v, m_v)
        solo_f = fc(wa * solo_a_f + wb * sb_f, m_v)
        solo_t = fc(wa * solo_a_t + wb * sb_t, m_t)
        solo_nocp_v = wa * solo_nocp_v + wb * sb_nocp
        cp_v = wa * cp_v + wb * sb_cp_v
        cp_t = wa * cp_t + wb * sb_cp_t
        print(f"  [S2 ANCHOR BLEND] {wa:.2f}*{a.tag} + {wb:.2f}*{a.anchor_b_tag}", flush=True)

    if a.w_live_s2 > 0.0:
        wl2 = float(a.w_live_s2)
        wn = 1.0 - wl2
        s2l = OUT80 / "stage2_anchors"
        l2_v = fc(np.load(s2l / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
        l2_f = fc(np.load(s2l / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64), m_v)
        l2_t = fc(np.load(s2l / "test_v080_gen11_fullval_solo.npy").astype(np.float64), m_t)
        l2_nc = np.load(s2l / "val_v080_gen11_fullval_solo_nocp.npy").astype(np.float64)
        l2_cp_v = np.load(s2l / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
        l2_cp_t = np.load(s2l / "test_v080_gen11_fullval_cp.npy").astype(np.float64)
        solo_v = fc(wn * solo_v + wl2 * l2_v, m_v)
        solo_f = fc(wn * solo_f + wl2 * l2_f, m_v)
        solo_t = fc(wn * solo_t + wl2 * l2_t, m_t)
        solo_nocp_v = wn * solo_nocp_v + wl2 * l2_nc
        cp_v = wn * cp_v + wl2 * l2_cp_v
        cp_t = wn * cp_t + wl2 * l2_cp_t
        print(f"  [S2 +LIVE_S2] {wn:.2f}*v090 + {wl2:.2f}*LIVE_S2", flush=True)

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    s3_v = np.zeros_like(solo_v)
    s3_f = np.zeros_like(solo_f)
    s3_t = np.zeros_like(solo_t)

    # 1. Full-Slate K=256 Meta-v7 (PURE delta saved by train_meta_v7_k256_gpu.py! Fresh/warm zero-mean aligned!)
    if a.meta7_dir is not None and a.w_meta7 > 0.0:
        mv_p = a.meta7_dir / "val_meta_v7_oof.npy"
        if not mv_p.exists(): mv_p = a.meta7_dir / "val_oof.npy"
        mf_p = a.meta7_dir / "val_meta_v7_fwd.npy"
        if not mf_p.exists(): mf_p = a.meta7_dir / "val_fwd_late.npy"
        mt_5f = a.meta7_dir / "test_meta_v7_5f.npy"
        mt_fv = a.meta7_dir / "test_meta_v7_fullval.npy"
        mt_alt = a.meta7_dir / "test_pred.npy"
        if mv_p.exists() and (mt_5f.exists() or mt_fv.exists() or mt_alt.exists()):
            raw_mv = np.load(mv_p).astype(np.float64)
            raw_mf = np.load(mf_p).astype(np.float64) if mf_p.exists() else raw_mv
            if a.meta7_test_mode == "blend50" and mt_5f.exists() and mt_fv.exists():
                raw_mt = 0.50 * np.load(mt_5f).astype(np.float64) + 0.50 * np.load(mt_fv).astype(np.float64)
                mt_lbl = "50%5f+50%fv"
            elif a.meta7_test_mode == "fullval" and mt_fv.exists():
                raw_mt = np.load(mt_fv).astype(np.float64)
                mt_lbl = mt_fv.name
            elif mt_5f.exists():
                raw_mt = np.load(mt_5f).astype(np.float64)
                mt_lbl = mt_5f.name
            else:
                raw_mt = np.load(mt_alt if mt_alt.exists() else mt_fv).astype(np.float64)
                mt_lbl = (mt_alt if mt_alt.exists() else mt_fv).name
            m7_v = fresh_warm_zero_mean(fc(raw_mv, m_v), m_v, fr_v)
            m7_t = fresh_warm_zero_mean(fc(raw_mt, m_t), m_t, fr_t)
            m7_f = fresh_warm_zero_mean(fc(raw_mf, m_v), m_v, fr_v)
            s3_v += a.w_meta7 * m7_v
            s3_f += a.w_meta7 * m7_f
            s3_t += a.w_meta7 * m7_t
            print(f"  [S3 +Meta-v7 K256] w={a.w_meta7:.2f} ({mv_p.name}/{mt_lbl}, pure delta, fw-aligned) | std_v={m7_v.std():.4f} std_t={m7_t.std():.4f}", flush=True)

    # 1b. Full-Slate K=256 Meta-v8 (HierCat + ColdShield pure delta! Fresh/warm zero-mean aligned!)
    if a.meta8_dir is not None and a.w_meta8 > 0.0:
        m8v_p = a.meta8_dir / "val_meta_v8_oof.npy"
        m8f_p = a.meta8_dir / "val_meta_v8_fwd.npy"
        m8t_5f = a.meta8_dir / "test_meta_v8_5f.npy"
        m8t_fv = a.meta8_dir / "test_meta_v8_fullval.npy"
        if m8v_p.exists() and (m8t_5f.exists() or m8t_fv.exists()):
            raw_m8v = np.load(m8v_p).astype(np.float64)
            raw_m8f = np.load(m8f_p).astype(np.float64) if m8f_p.exists() else raw_m8v
            if a.meta7_test_mode == "blend50" and m8t_5f.exists() and m8t_fv.exists():
                raw_m8t = 0.50 * np.load(m8t_5f).astype(np.float64) + 0.50 * np.load(m8t_fv).astype(np.float64)
                m8_lbl = "50%5f+50%fv"
            elif a.meta7_test_mode == "fullval" and m8t_fv.exists():
                raw_m8t = np.load(m8t_fv).astype(np.float64); m8_lbl = m8t_fv.name
            else:
                raw_m8t = np.load(m8t_5f if m8t_5f.exists() else m8t_fv).astype(np.float64)
                m8_lbl = (m8t_5f if m8t_5f.exists() else m8t_fv).name
            m8_v = fresh_warm_zero_mean(fc(raw_m8v, m_v), m_v, fr_v)
            m8_t = fresh_warm_zero_mean(fc(raw_m8t, m_t), m_t, fr_t)
            m8_f = fresh_warm_zero_mean(fc(raw_m8f, m_v), m_v, fr_v)
            s3_v += a.w_meta8 * m8_v
            s3_f += a.w_meta8 * m8_f
            s3_t += a.w_meta8 * m8_t
            print(f"  [S3 +Meta-v8 K256] w={a.w_meta8:.2f} ({m8v_p.name}/{m8_lbl}, HierCat+ColdShield, fw-aligned) | std_v={m8_v.std():.4f} std_t={m8_t.std():.4f}", flush=True)

    # 2. Full-Slate K=256 TreeSniper v6 (saves anchor_a + delta -> subtract solo_a!)
    if a.sniper6_dir is not None and a.w_sniper6 > 0.0:
        sv_p = a.sniper6_dir / "tree_v6_ens_val_oof.npy"
        st_p = a.sniper6_dir / "tree_v6_ens_test_pred.npy"
        sf_p = a.sniper6_dir / "tree_v6_ens_val_fwd_late.npy"
        if not sv_p.exists():
            sv_p = a.sniper6_dir / "tree_qsm5_ens_val_oof.npy"
            st_p = a.sniper6_dir / "tree_qsm5_ens_test_pred.npy"
            sf_p = a.sniper6_dir / "tree_qsm5_ens_val_fwd_late.npy"
        if sv_p.exists() and st_p.exists():
            t6_v = fc(np.load(sv_p).astype(np.float64) - solo_a_v, m_v)
            t6_t = fc(np.load(st_p).astype(np.float64) - solo_a_t, m_t)
            t6_f = fc(np.load(sf_p).astype(np.float64) - solo_a_v, m_v) if sf_p.exists() else t6_v
            if not a.no_sniper6_fw_align:
                t6_v = fresh_warm_zero_mean(t6_v, m_v, fr_v)
                t6_t = fresh_warm_zero_mean(t6_t, m_t, fr_t)
                t6_f = fresh_warm_zero_mean(t6_f, m_v, fr_v)
            s3_v += a.w_sniper6 * t6_v
            s3_f += a.w_sniper6 * t6_f
            s3_t += a.w_sniper6 * t6_t
            print(f"  [S3 +Sniper6 K256] w={a.w_sniper6:.2f} ({sv_p.name}, fw_align={not a.no_sniper6_fw_align}) | std_v={t6_v.std():.4f} std_t={t6_t.std():.4f}", flush=True)

    # 2b. Second-scale TreeSniper v6 (e.g. K=32 m_pow=0.0 short-slate pyramid!)
    if a.sniper6_b_dir is not None and a.w_sniper6_b > 0.0:
        sv_pb = a.sniper6_b_dir / "tree_v6_ens_val_oof.npy"
        st_pb = a.sniper6_b_dir / "tree_v6_ens_test_pred.npy"
        sf_pb = a.sniper6_b_dir / "tree_v6_ens_val_fwd_late.npy"
        if sv_pb.exists() and st_pb.exists():
            t6b_v = fc(np.load(sv_pb).astype(np.float64) - solo_a_v, m_v)
            t6b_t = fc(np.load(st_pb).astype(np.float64) - solo_a_t, m_t)
            t6b_f = fc(np.load(sf_pb).astype(np.float64) - solo_a_v, m_v) if sf_pb.exists() else t6b_v
            if not a.no_sniper6_fw_align:
                t6b_v = fresh_warm_zero_mean(t6b_v, m_v, fr_v)
                t6b_t = fresh_warm_zero_mean(t6b_t, m_t, fr_t)
                t6b_f = fresh_warm_zero_mean(t6b_f, m_v, fr_v)
            s3_v += a.w_sniper6_b * t6b_v
            s3_f += a.w_sniper6_b * t6b_f
            s3_t += a.w_sniper6_b * t6b_t
            print(f"  [S3 +Sniper6-B  ] w={a.w_sniper6_b:.2f} ({a.sniper6_b_dir.name}, fw_align={not a.no_sniper6_fw_align}) | std_v={t6b_v.std():.4f} std_t={t6b_t.std():.4f}", flush=True)

    # 3. Optional Legacy Gen-11 Stage-3 stabilizer delta
    if a.w_legacy_s3 > 0.0:
        s2a_orig = OUT80 / "stage2_anchors"
        orig_solo_v = np.load(s2a_orig / "val_v080_gen11_final_solo.npy").astype(np.float64)
        orig_solo_t = np.load(s2a_orig / "test_v080_gen11_final_solo.npy").astype(np.float64)
        orig_priv_v = np.load(s2a_orig / "val_v080_gen11_final_priv.npy").astype(np.float64)
        orig_priv_t = np.load(s2a_orig / "test_v080_gen11_final_priv.npy").astype(np.float64)
        v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
        v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
        v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
        v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
        dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
        dS3_v60_t = fc(v60_t - v60_s2_t, m_t)
        meta_v, meta_t, meta_f = load_meta4(orig_solo_v, orig_solo_t, m_v, m_t)
        s64 = load_sniper5("gen11_final", 64, orig_solo_v, orig_solo_t, m_v, m_t)
        s24 = load_sniper5("gen11_final", 24, orig_solo_v, orig_solo_t, m_v, m_t)
        s128 = load_sniper5("gen11_final", 128, orig_solo_v, orig_solo_t, m_v, m_t)
        sp64 = load_sniper5("gen11_final_priv", 64, orig_priv_v, orig_priv_t, m_v, m_t)
        tv_use = 0.75 * (0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]) + 0.25 * (0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0])
        tt_use = 0.75 * (0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]) + 0.25 * (0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1])
        tf_use = 0.75 * (0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]) + 0.25 * (0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2])
        leg_v = fresh_warm_zero_mean(fc(0.80 * meta_v + 0.50 * tv_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
        leg_f = fresh_warm_zero_mean(fc(0.80 * meta_f + 0.50 * tf_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
        leg_t = fresh_warm_zero_mean(fc(0.80 * meta_t + 0.50 * tt_use + 0.50 * dS3_v60_t, m_t), m_t, fr_t)
        s3_v += a.w_legacy_s3 * leg_v
        s3_f += a.w_legacy_s3 * leg_f
        s3_t += a.w_legacy_s3 * leg_t
        print(f"  [S3 +LegacyG11 ] w={a.w_legacy_s3:.2f} (fw-aligned)", flush=True)

    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    sv = fc(solo_v + hg_v * s3_v + a.w_blg * blg_v + a.w_cp * cp_v, m_v)
    sf = fc(solo_f + hg_v * s3_f + a.w_blg * blg_v + a.w_cp * cp_v, m_v)
    st = fc(solo_t + hg_t * s3_t + a.w_blg * blg_t + a.w_cp * cp_t, m_t)
    if a.catprior_dir is not None and a.w_catprior > 0.0:
        cpv_p = a.catprior_dir / f"val_{a.catprior_tag}_oof.npy"
        cpf_p = a.catprior_dir / f"val_{a.catprior_tag}_fwd.npy"
        cpt_p = a.catprior_dir / f"test_{a.catprior_tag}_fullval.npy"
        if not cpt_p.exists(): cpt_p = a.catprior_dir / f"test_{a.catprior_tag}_5f.npy"
        if cpv_p.exists() and cpt_p.exists():
            dcp_v = fresh_warm_zero_mean(fc(np.load(cpv_p).astype(np.float64), m_v), m_v, fr_v)
            dcp_f = fresh_warm_zero_mean(fc(np.load(cpf_p).astype(np.float64), m_v), m_v, fr_v) if cpf_p.exists() else dcp_v
            dcp_t = fresh_warm_zero_mean(fc(np.load(cpt_p).astype(np.float64), m_t), m_t, fr_t)
            sv = fc(sv + a.w_catprior * dcp_v, m_v)
            sf = fc(sf + a.w_catprior * dcp_f, m_v)
            st = fc(st + a.w_catprior * dcp_t, m_t)
            print(f"  [S3 +CatPrior   ] w={a.w_catprior:.2f} ({cpv_p.name}/{cpt_p.name}, fw-aligned)", flush=True)
    if a.head_scale_gamma > 0.0 and a.sniper6_dir is not None:
        sv_p = a.sniper6_dir / "tree_v6_ens_val_oof.npy"
        st_p = a.sniper6_dir / "tree_v6_ens_test_pred.npy"
        sf_p = a.sniper6_dir / "tree_v6_ens_val_fwd_late.npy"
        if sv_p.exists() and st_p.exists():
            alt_v = fc(np.load(sv_p).astype(np.float64), m_v)
            alt_f = fc(np.load(sf_p).astype(np.float64), m_v) if sf_p.exists() else alt_v
            alt_t = fc(np.load(st_p).astype(np.float64), m_t)
            sv = fc(apply_head_scale_top10(sv, alt_v, m_v, a.head_scale_gamma, m_min=a.head_scale_m), m_v)
            sf = fc(apply_head_scale_top10(sf, alt_f, m_v, a.head_scale_gamma, m_min=a.head_scale_m), m_v)
            st = fc(apply_head_scale_top10(st, alt_t, m_t, a.head_scale_gamma, m_min=a.head_scale_m), m_t)
            print(f"  [S3 +HeadScale10] gamma={a.head_scale_gamma:.2f} M>={a.head_scale_m}", flush=True)
    nocp_c = solo_nocp_v + hg_v * s3_v + a.w_blg * blg_v
    cp_c = (1.0 + a.w_cp) * cp_v

    np.save(a.out_dir / f"val_{a.tag}_final.npy", sv.astype(np.float32))
    np.save(a.out_dir / f"val_{a.tag}_final_fwd.npy", sf.astype(np.float32))
    np.save(a.out_dir / f"test_{a.tag}_final.npy", st.astype(np.float32))

    # Full audit vs LIVE 0.40386078!
    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_cp_v = np.load(OUT80 / "stage2_anchors/val_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = live_v - 1.05 * live_cp_v

    nd_v = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
    nd_f = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
    nd_l = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q_all = float(qsm_loss_np(sv, y_v, m_v, all_v))
    q_late = float(qsm_loss_np(sv, y_v, m_v, late_v))
    q_lf = float(qsm_loss_np(sf, y_v, m_v, late_v))
    q_l0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_l0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))

    wl = compute_unbiased_witnesses(sv, sf, nocp_c, cp_c, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    sp_t, t1_t = per_feed_spearman_and_top1(st, live_t, m_t)

    vcat = np.load(NN / "val/category_id.npy").astype(np.int32)
    hi_cat_v = np.array([len(np.unique(vcat[co_v[i]:co_v[i + 1]])) > 10 for i in range(len(m_v))], dtype=bool)
    # RareCat (<5% history share on positive category)
    vhcat = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    vhlen = np.load(NN / "val/h.npy").astype(np.int32)
    hco_v = np.r_[0, np.cumsum(vhlen, dtype=np.int64)]
    rare_v = np.zeros(len(m_v), dtype=bool)
    for fi in range(len(m_v)):
        if vhlen[fi] <= 0: continue
        pos = np.flatnonzero(y_v[co_v[fi]:co_v[fi + 1]] > 0)
        if len(pos) == 0: continue
        hc = vhcat[hco_v[fi]:hco_v[fi + 1]]
        pc = vcat[co_v[fi] + pos[0]]
        if float((hc == pc).mean()) < 0.05:
            rare_v[fi] = True
    diag_c = compute_pdf_diagnostics(sv, y_v, m_v, vcat, fr_v, rare_v, hi_cat_v)
    diag_l = compute_pdf_diagnostics(live_v, y_v, m_v, vcat, fr_v, rare_v, hi_cat_v)

    print(f"\n=== v090 OMEGA FINAL EVALUATION [{a.tag}] vs LIVE (0.40386078 LB / {nd_l.mean():.5f} VAL) ===", flush=True)
    print(f"  ALL={nd_v.mean():.5f} ({nd_v.mean()-nd_l.mean():+.5f}±{wl['seALL']:.5f}) | LATE={nd_v[late_v].mean():.5f} ({nd_v[late_v].mean()-nd_l[late_v].mean():+.5f}) | FWD={nd_f[late_v].mean():.5f} ({nd_f[late_v].mean()-nd_l[late_v].mean():+.5f})", flush=True)
    print(f"  SLICES: M<50={nd_v[short_v].mean():.5f} ({nd_v[short_v].mean()-nd_l[short_v].mean():+.5f}) | M>160={nd_v[long_v].mean():.5f} ({nd_v[long_v].mean()-nd_l[long_v].mean():+.5f}) | H256={nd_v[h256_v].mean():.5f} ({nd_v[h256_v].mean()-nd_l[h256_v].mean():+.5f}) | XCOLD={nd_v[xcold_v].mean():.5f} ({nd_v[xcold_v].mean()-nd_l[xcold_v].mean():+.5f})", flush=True)
    print(f"  PDF-8 : >10c={diag_c['gt10cat']:.5f}({diag_c['gt10cat']-diag_l['gt10cat']:+.5f}) | Top1Cat={diag_c['Top1Cat_pct']:.2f}%({diag_c['Top1Cat_pct']-diag_l['Top1Cat_pct']:+.2f}pp) | WCat@1={diag_c['WCatTop1_pct']:.2f}%({diag_c['WCatTop1_pct']-diag_l['WCatTop1_pct']:+.2f}pp) | Rare={diag_c['RareCat']:.5f}({diag_c['RareCat']-diag_l['RareCat']:+.5f}) | Top3_L1/W={diag_c['Top3_L1_Warm']:.4f}({diag_c['Top3_L1_Warm']-diag_l['Top3_L1_Warm']:+.4f}) | L1_sh={diag_c['L1_Top3_share_pct']:.2f}%", flush=True)
    print(f"  QSM   : Q={q_all:.5f} ({q_all-q_l0:+.5f}) | Ql={q_late:.5f} ({q_late-ql_l0:+.5f}) | Qlf={q_lf:.5f} ({q_lf-ql_l0:+.5f})", flush=True)
    print(f"  GATES : par={wl['par']:.2f}% | dfr={wl['dfr']:+.2f}% | dcp={wl['dcp']:+.4f} | df5={wl['df5']:+.4f} | vs_LIVE spear={sp_t:.5f} top1={t1_t:.2f}%", flush=True)

    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    assert int((test_no_eb > 500.0).sum()) == 197, "Expected exact 197 hits > 500!"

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

        live_pq = key.join(pl.read_parquet(LIVE_PARQUET), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        sp_pq, t1_pq = per_feed_spearman_and_top1(chk, live_pq, m_t)
        se_info = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
        sha = sha256_file(out_p)
        cfg = dict(
            name=a.export_name, notes=a.notes, submission_path=str(out_p), sha256=sha,
            size_mb=round(out_p.stat().st_size / 1e6, 2), eb_mode="flat_v049",
            weights=dict(
                anchor_a=a.tag, anchor_b=a.anchor_b_tag, w_anchor_b=a.w_anchor_b, w_live_s2=a.w_live_s2,
                w_meta7=a.w_meta7, w_meta8=a.w_meta8, w_sniper6=a.w_sniper6, w_sniper6_b=a.w_sniper6_b,
                w_legacy_s3=a.w_legacy_s3, w_catprior=a.w_catprior, head_scale_gamma=a.head_scale_gamma,
                w_blg=a.w_blg, w_cp=a.w_cp,
            ),
            gates_vs_live_040386=wl,
            pdf_diagnostics_8=dict(cand=diag_c, live=diag_l),
            slices=dict(
                ALL=float(nd_v.mean()), LATE=float(nd_v[late_v].mean()), FWD=float(nd_f[late_v].mean()),
                M_lt50=float(nd_v[short_v].mean()), M_gt160=float(nd_v[long_v].mean()),
                H256=float(nd_v[h256_v].mean()), XCOLD=float(nd_v[xcold_v].mean()),
                Q=q_all, Ql=q_late, Qlf=q_lf,
            ),
            click_redraw_se=se_info,
            vs_LIVE_parquet=dict(mean_per_feed_spearman=round(sp_pq, 6), top1_agree_pct=round(t1_pq, 3)),
            override_audit=dict(hits_rank1=n_h1, hits_pub_rank1=n_h1_pub, mean_score_neg=round(neg_mu, 5)),
            sub_info=sub_info,
        )
        cfg_p = ROOT / "configs" / f"{a.export_name}.json"
        cfg_p.write_text(json.dumps(cfg, indent=2, default=float))
        print(f"[EXPORTED] {out_p} ({cfg['size_mb']} MB, sha={sha[:12]}...) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
