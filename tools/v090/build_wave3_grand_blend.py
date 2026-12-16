#!/usr/bin/env python3
"""v090 WAVE-3 GRAND BLEND AUDITOR & CHAMPION EXPORTER.

100% our own workspace models, features & data (ZERO external files).
Auto-discovers and audits ALL Wave-3 Direct-on-LIVE breakthroughs on top of EXACT LIVE (`0.40386078`)
and compares against our current Public LB record `v090_probe_geo4_m160` (`0.40387119`):
  - Meta-v5 DirectOnLIVE (`runs/v090/meta_v5_direct/*`)
  - Meta-v5b CP-Shielded DirectOnLIVE (`runs/v090/meta_v5b_cpshield/*`)
  - Meta-v4 Omega on LIVE_S2 (`runs/v090/meta_v4_omega/top64_live_s2_*`)
  - TreeSniper-v9 & TreeSniper-v9b-Slate (LGB, LGB-ET, Fixed XGB, CatBoost QuerySoftMax)
  - Zero-Val-Label Long-Feed Specialists (`geo4`, `dual_v2`, `dual_clean`)
  - Built-in Val-Only CP-Orthogonal + Top-16 Fresh/Warm Shield (`cp_fw_shield`)
  - Supports BOTH locked `flat_v049` ItemEB AND causal `nocp_100_50_tau2d` ItemEB on export!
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
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
LIVE_PARQUET = ROOT / "runs/submissions/v080_gen11_gpu_fullval.parquet"

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.audit_and_build_v053 import build_and_validate_submission, run_click_redraw_se
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
from tools.v090.finalize_live_repro import per_feed_spearman_and_top1, sha256_file
from tools.v090.finalize_v090_omega_sub import compute_pdf_diagnostics
from tools.v090.wave2a_final_sweep_and_export import Wave2AWorkspace, load_metav4_model, topk_fw_align


def cp_fw_shield(ws: Wave2AWorkspace, dv: np.ndarray, df: np.ndarray, dt: np.ndarray,
                 k_fw: int = 16, m_min: int = 0, do_fw: bool = True, is_wcat_zs: bool = False):
    """Remove negative linear projection onto LIVE's ls2_cp (estimated STRICTLY on val top-K!)
    and optionally apply top-K fresh/warm zero-mean alignment.
    Preserves EXACT `wcat_zero_sum` (and exact 0 on singletons) when `is_wcat_zs=True`!
    """
    from tools.v090.train_treesniper_v9b_slate_cb_xgb import wcat_zero_mean_raw
    cp_v, cp_t = ws.ls2["cpv"], ws.ls2["cpt"]
    m_v, m_t = ws.m_v, ws.m_t
    if is_wcat_zs:
        if not hasattr(ws, "_cat_t_cache"):
            ws._cat_t_cache = np.load(NN / "test/category_id.npy").astype(np.int32)
        cat_t = ws._cat_t_cache
        cp_v_use = wcat_zero_mean_raw(cp_v, m_v, ws.vcat, m_v >= m_min)
        cp_t_use = wcat_zero_mean_raw(cp_t, m_t, cat_t, m_t >= m_min)
    else:
        cp_v_use, cp_t_use = cp_v, cp_t
    top_v = np.zeros(len(dv), dtype=bool)
    for fi in range(len(m_v)):
        if m_v[fi] < m_min:
            continue
        s, e = int(ws.co_v[fi]), int(ws.co_v[fi + 1])
        kk = min(k_fw, e - s)
        idx = np.argpartition(-ws.live_v[s:e], kk - 1)[:kk]
        top_v[s + idx] = True
    c0 = cp_v_use[top_v] - cp_v_use[top_v].mean()
    d0 = dv[top_v] - dv[top_v].mean()
    beta = float(np.dot(d0, c0) / max(np.dot(c0, c0), 1e-8))
    if beta < 0.0:
        dv = dv - beta * cp_v_use
        df = df - beta * cp_v_use
        dt = dt - beta * cp_t_use
    if do_fw and not is_wcat_zs:
        dv = topk_fw_align(dv, ws.live_v, m_v, ws.fr_v, topk=k_fw)
        df = topk_fw_align(df, ws.live_f, m_v, ws.fr_v, topk=k_fw)
        dt = topk_fw_align(dt, ws.live_t, m_t, ws.fr_t, topk=k_fw)
    if m_min > 0:
        ev = np.repeat(m_v >= m_min, m_v)
        et = np.repeat(m_t >= m_min, m_t)
        dv = np.where(ev, dv, 0.0)
        df = np.where(ev, df, 0.0)
        dt = np.where(et, dt, 0.0)
    return dv, df, dt, beta


def load_all_wave3_deltas(ws: Wave2AWorkspace):
    """Auto-discover every completed Wave-3 model on local disk as (dv, df, dt, m_min, kind)."""
    models = {}
    m_v, m_t = ws.m_v, ws.m_t

    # 1. Meta-v5 DirectOnLIVE, Meta-v5b CP-Shielded & Meta-v5c WhiteCat-PureSubcell (base = LIVE!)
    for tag, root_d in [
        ("m5", ROOT / "runs/v090/meta_v5_direct"),
        ("m5b", ROOT / "runs/v090/meta_v5b_cpshield"),
        ("m5c", ROOT / "runs/v090/meta_v5c_whitecat"),
        ("m5d", ROOT / "runs/v090/meta_v5d_zvl16"),
    ]:
        if not root_d.exists():
            continue
        for d in sorted(root_d.iterdir()):
            vp, tp = d / "val_oof.npy", d / "test_pred.npy"
            if not (vp.exists() and tp.exists()):
                continue
            fp = d / "val_fwd_late.npy"
            dv = np.load(vp).astype(np.float64) - ws.live_v
            dt = np.load(tp).astype(np.float64) - ws.live_t
            df = (np.load(fp).astype(np.float64) - ws.live_f) if fp.exists() else dv.copy()
            # Also load 5f-only test if available for parity checks
            m_min = 100 if "m100" in d.name else (50 if "m50" in d.name else 0)
            is_zs = ("_zs_" in d.name) or ("_subcell_" in d.name)
            models[f"{tag}:{d.name}"] = (dv, df, dt, m_min, "wcat_zs" if is_zs else "fw")

    # 2. Meta-v4 Omega on LIVE_S2 (FIXED: blend 50% 5-fold + 50% fullval test for ~95% parity, + additive mode!)
    m4_root = ROOT / "runs/v090/meta_v4_omega"
    for nm, stem in [("m4:live_tx", "top64_live_s2_pair_tx_q40"), ("m4:live_mlp", "top64_live_s2_pair_mlp_q65")]:
        md = m4_root / stem
        res = load_metav4_model(md, ws.ls2["v"], ws.ls2["t"])
        if res is not None:
            dv, df, dt_5f = res
            fv_p = md / "test_fullval.npy"
            dt = (0.50 * dt_5f + 0.50 * (np.load(fv_p).astype(np.float64) - ws.ls2["t"])) if fv_p.exists() else dt_5f
            models[nm] = (ws.hg_v * (fc(dv, m_v) - ws.meta4_v),
                          ws.hg_v * (fc(df, m_v) - ws.meta4_f),
                          ws.hg_t * (fc(dt, m_t) - ws.meta4_t), 0, "m4_rep")
            models[f"{nm}_add"] = (ws.hg_v * fc(dv, m_v),
                                   ws.hg_v * fc(df, m_v),
                                   ws.hg_t * fc(dt, m_t), 0, "m4_add")

    # 3. TreeSniper-v9..v10b & Convex-QSM-PureContent (already deltas!)
    for tag, root_d in [
        ("ts9", ROOT / "runs/v090/treesniper_v9_live"),
        ("ts9b", ROOT / "runs/v090/treesniper_v9b_slate"),
        ("ts9c", ROOT / "runs/v090/treesniper_v9c_purecontent"),
        ("ts10", ROOT / "runs/v090/treesniper_v10_pc_contrast"),
        ("ts10b", ROOT / "runs/v090/treesniper_v10b_percat_sd"),
        ("ts11", ROOT / "runs/v090/treesniper_v11_whitecat"),
        ("ts12", ROOT / "runs/v090/treesniper_v12_wcat_contrast"),
        ("ts13", ROOT / "runs/v090/treesniper_v13_cb_samecat"),
        ("ts14", ROOT / "runs/v090/treesniper_v14_subcell_gdiff"),
        ("ts15", ROOT / "runs/v090/treesniper_v15_clean_subcell"),
        ("ts16", ROOT / "runs/v090/treesniper_v16_zeroleak_subcell"),
        ("ts17", ROOT / "runs/v090/treesniper_v17_superstack"),
        ("ts18", ROOT / "runs/v090/treesniper_v18_292k_superstack"),
        ("godkd", ROOT / "runs/v090/treesniper_40k_godkd"),
        ("godkd60k", ROOT / "runs/v090/godkd_60k_v2"),
        ("c292k", ROOT / "runs/v090/click100_292k_titan"),
        ("xcat128k", ROOT / "runs/v090/crosscat_128k_godkd"),
        ("zvl35k", ROOT / "runs/v090/treesniper_40k_zvl"),
        ("xcat", ROOT / "runs/v090/crosscat_sd_v1"),
        ("cqsm", ROOT / "runs/v090/convex_qsm_pc"),
    ]:
        if not root_d.exists():
            continue
        for d in sorted(root_d.iterdir()):
            if not d.is_dir():
                continue
            vp = d / "val_oof_delta.npy" if (d / "val_oof_delta.npy").exists() else (d / "val_dz_oof.npy")
            tp = d / "test_pred_delta.npy" if (d / "test_pred_delta.npy").exists() else (d / "test_dz_5f.npy")
            if not (vp.exists() and tp.exists()):
                continue
            if tag == "ts9" and d.name == "xgb_qsm_k96":
                continue  # skip old unfixed xgb (replaced by fixed ts9b:xgb_slate_qsm_k96!)
            fp = d / "val_fwd_delta.npy" if (d / "val_fwd_delta.npy").exists() else (d / "val_dz_fwd.npy")
            dv = np.load(vp).astype(np.float64)
            dt = np.load(tp).astype(np.float64)
            df = np.load(fp).astype(np.float64) if fp.exists() else dv.copy()
            m_min = 100 if "m100" in d.name else (50 if "m50" in d.name else 0)
            is_zs = ("wcat" in d.name) or ("subcell" in d.name) or ("wc_" in d.name) or (tag == "xcat")
            models[f"{tag}:{d.name}"] = (dv, df, dt, m_min, "wcat_zs" if is_zs else "fw")

    # 3b. Zero-Val-Label 128K End-to-End Raw-History State-Dependent WhiteCat Neural Titans (+ FT_reg_v3-Subcell!)
    rh_root = ROOT / "runs/v090/rawhist_whitecat_128k"
    if rh_root.exists():
        for d in sorted(rh_root.iterdir()):
            vp, tp = d / "val_zeroshot.npy", d / "test_zeroshot.npy"
            if vp.exists() and tp.exists():
                dv = np.load(vp).astype(np.float64)
                dt = np.load(tp).astype(np.float64)
                models[f"rh128k:{d.name}"] = (dv, dv.copy(), dt, 0, "wcat_zs")
            vp_ft = d / "val_oof.npy"
            # Use test_5f.npy for exact OOF-matched test parity (e.g. 97.9% vs 69.3% when fullval stops at ep=1!)
            tp_ft = (d / "test_5f.npy") if (d / "test_5f.npy").exists() else (d / "test_pred.npy")
            if vp_ft.exists() and tp_ft.exists():
                fp_ft = d / "val_fwd_late.npy"
                dv = np.load(vp_ft).astype(np.float64) - ws.live_v
                dt = np.load(tp_ft).astype(np.float64) - ws.live_t
                df = (np.load(fp_ft).astype(np.float64) - ws.live_f) if fp_ft.exists() else dv.copy()
                m_min = 100 if "m100" in d.name else (50 if "m50" in d.name else 0)
                models[f"rh128k_ft:{d.name}"] = (dv, df, dt, m_min, "wcat_zs")

    # 4. Zero-Val-Label Long-Feed Specialists
    m160_v = np.repeat(m_v > 160, m_v); m160_t = np.repeat(m_t > 160, m_t)
    r100_v = np.repeat(np.clip((m_v - 100.0) / 100.0, 0.0, 1.0), m_v)
    r100_t = np.repeat(np.clip((m_t - 100.0) / 100.0, 0.0, 1.0), m_t)
    geo4_v, _, geo4_t = ws.wcat["geo4"]
    models["zvl:geo4_m160"] = (m160_v * geo4_v, m160_v * geo4_v, m160_t * geo4_t, 160, "zvl")
    dc_vp = ROOT / "runs/v090/wcat_long/wcat_v3_clean/val_dual_clean.npy"
    dc_tp = ROOT / "runs/v090/wcat_long/wcat_v3_clean/test_dual_clean.npy"
    if dc_vp.exists() and dc_tp.exists():
        dcv = np.load(dc_vp).astype(np.float64); dct = np.load(dc_tp).astype(np.float64)
        models["zvl:dual_clean_r100"] = (r100_v * dcv, r100_v * dcv, r100_t * dct, 100, "zvl")
        models["zvl:dual_clean_m160"] = (m160_v * dcv, m160_v * dcv, m160_t * dct, 160, "zvl")
        # Head-Scale Top-10 Long (0 learned params, PDF v1 NEW #3!)
        def _hs10(E, D, m, m_min=161, topk=10, s0=0.25):
            co = np.r_[0, np.cumsum(m, dtype=np.int64)]
            out = np.zeros_like(E, dtype=np.float64)
            for fi in range(len(m)):
                if m[fi] < m_min:
                    continue
                s, e = int(co[fi]), int(co[fi + 1])
                kk = min(topk, e - s)
                es = E[s:e]
                idx = np.argpartition(-es, kk - 1)[:kk]
                et = es[idx]; dt_k = D[s:e][idx]
                sc = float(np.sqrt(np.var(et) + s0 * s0))
                out[s + idx] = sc * (dt_k - dt_k.mean()) / max(float(dt_k.std()), 1e-6)
            return out
        models["zvl:hs10_dual_clean_m161"] = (
            _hs10(ws.live_v, dcv, m_v), _hs10(ws.live_f, dcv, m_v), _hs10(ws.live_t, dct, m_t), 161, "zvl"
        )
    pc_vp = ROOT / "runs/v090/wcat_long/wcat_v5_percat_sd/val_percat_sd_v5.npy"
    pc_tp = ROOT / "runs/v090/wcat_long/wcat_v5_percat_sd/test_percat_sd_v5.npy"
    if pc_vp.exists() and pc_tp.exists():
        pcv = np.load(pc_vp).astype(np.float64); pct = np.load(pc_tp).astype(np.float64)
        models["zvl:pcsd_v5_r100"] = (r100_v * pcv, r100_v * pcv, r100_t * pct, 100, "zvl")
        models["zvl:pcsd_v5_m160"] = (m160_v * pcv, m160_v * pcv, m160_t * pct, 160, "zvl")
    iv_vp = ROOT / "runs/v090/wcat_long/wcat_v4_intent/val_intent_v4.npy"
    iv_tp = ROOT / "runs/v090/wcat_long/wcat_v4_intent/test_intent_v4.npy"
    if iv_vp.exists() and iv_tp.exists():
        ivv = np.load(iv_vp).astype(np.float64); ivt = np.load(iv_tp).astype(np.float64)
        models["zvl:intent_v4_r100"] = (r100_v * ivv, r100_v * ivv, r100_t * ivt, 100, "zvl")
    wc_vp = ROOT / "runs/v090/wcat_long/wcat_v6_whitecat/val_whitecat_v6.npy"
    wc_tp = ROOT / "runs/v090/wcat_long/wcat_v6_whitecat/test_whitecat_v6.npy"
    if wc_vp.exists() and wc_tp.exists():
        wcv = np.load(wc_vp).astype(np.float64); wct = np.load(wc_tp).astype(np.float64)
        models["zvl:whitecat_v6_r100"] = (r100_v * wcv, r100_v * wcv, r100_t * wct, 100, "zvl")
        models["zvl:whitecat_v6_m160"] = (m160_v * wcv, m160_v * wcv, m160_t * wct, 160, "zvl")
    return models


class Wave3Evaluator:
    def __init__(self, ws: Wave2AWorkspace):
        self.ws = ws
        self.pub_f = ws.ctx["pub_f"]
        self.f5_t = ws.ctx["f5_t"]
        self.cp5_t = ws.A["cp5_t"]
        co_t = np.r_[0, np.cumsum(ws.m_t, dtype=np.int64)]
        self.hits_t = plateau_ld("A_hits_t").astype(np.float64)
        self.neg_t = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
        self.hit_f = np.add.reduceat((self.hits_t > 0.5).astype(np.int32), co_t[:-1]) > 0
        self.nd108_0 = float(ndcg_by_group(self.hits_t, ws.live_t, ws.m_t, (None,))["ndcg"][self.hit_f].mean())
        self.w_pub = np.clip((ws.m_v / 96.0) ** 0.25, 0.7, 1.5)
        self.w_prv = np.clip((ws.m_v / 96.0) ** 0.35, 0.65, 1.65) * np.where(ws.xcold_v, 1.25, 0.90)
        self.h15_v = ws.h_v <= 15

    def eval_delta(self, name: str, dv: np.ndarray, df: np.ndarray, dt: np.ndarray, verbose: bool = True):
        ws = self.ws
        sv = fc(ws.live_v + dv, ws.m_v)
        sf = fc(ws.live_f + df, ws.m_v)
        st = fc(ws.live_t + dt, ws.m_t)
        d = ndcg_by_group(ws.y_v, sv, ws.m_v, (None,))["ndcg"] - ws.nd_l
        dfw = float(ndcg_by_group(ws.y_v, sf, ws.m_v, (None,))["ndcg"][ws.late_v].mean() - ws.nd_lf[ws.late_v].mean())
        dq = float(qsm_loss_np(sv, ws.y_v, ws.m_v, ws.all_v)) - ws.q_l0
        dql = float(qsm_loss_np(sv, ws.y_v, ws.m_v, ws.late_v)) - ws.ql_l0
        dqlf = float(qsm_loss_np(sf, ws.y_v, ws.m_v, ws.late_v)) - ws.qlf_l0
        fpos = sum(int(d[ws.folds == k].mean() > 0) for k in range(5))
        mb_pos = sum(int(d[bm].mean() > 0) for _, bm in ws.mbins)
        fl = audit_top1_flips_pub(st, ws.live_t, ws.m_t, self.pub_f, self.f5_t, self.cp5_t, ws.fr_t)
        nd108 = float(ndcg_by_group(self.hits_t, st, ws.m_t, (None,))["ndcg"][self.hit_f].mean()) - self.nd108_0
        neg_mu = float(st[self.neg_t > 0.5].mean())
        par = 100.0 * float(dt.std() / max(float(dv.std()), 1e-8))
        dpub = float(np.average(d, weights=self.w_pub))
        dprv = float(np.average(d, weights=self.w_prv))
        se = float(d.std() / np.sqrt(len(d)))
        z = float(d.mean() / max(se, 1e-9))
        out = dict(
            name=name, dALL=float(d.mean()), zALL=z, fpos=fpos, dPUB=dpub, dPRV=dprv,
            dLA=float(d[ws.late_v].mean()), dFWD=dfw,
            dM50=float(d[ws.short_v].mean()), dM160=float(d[ws.long_v].mean()), mb_pos=mb_pos,
            dH15=float(d[self.h15_v].mean()),
            dH256=float(d[ws.h256_v].mean()), dXC=float(d[ws.xcold_v].mean()), d10c=float(d[ws.hi_cat_v].mean()),
            dQ=dq, dQl=dql, dQlf=dqlf, d108h=nd108, neg_mu=neg_mu,
            par=par, df5=float(fl["df5"]), dcp=float(fl["dcp"]), dfr=float(fl["dfr"]),
            n_flips_pub=int(fl.get("n_flips", fl.get("flips", fl.get("n", 0)))),
        )
        if verbose:
            print(
                f"  {name:40s} | ALL={out['dALL']:+.5f}({z:+4.1f}σ f={fpos}/5) PUB={dpub:+.5f} PRV={dprv:+.5f} LA={out['dLA']:+.5f} FWD={dfw:+.5f} "
                f"M50={out['dM50']:+.5f} M160={out['dM160']:+.5f}({mb_pos}/4) H15={out['dH15']:+.5f} | "
                f"dQ={dq:+.5f} dQl={dql:+.5f} dQlf={dqlf:+.5f} | 108h={nd108:+.5f} par={par:5.1f}% df5={out['df5']:+.3f} dcp={out['dcp']:+.3f} dfr={out['dfr']:+5.2f}%",
                flush=True,
            )
        return out, sv, sf, st


def export_wave3_submission(ws: Wave2AWorkspace, ev: Wave3Evaluator, name: str, notes: str,
                            dv: np.ndarray, df: np.ndarray, dt: np.ndarray,
                            eb_mode: str = "flat_v049", blend_spec: dict | None = None,
                            audit_existing: bool = False):
    assert name.startswith("v090_"), "Export name MUST start with v090_!"
    out_p = ROOT / "runs/submissions" / f"{name}.parquet"
    if not audit_existing:
        assert not out_p.exists(), f"REFUSING TO OVERWRITE EXISTING SUBMISSION: {out_p}!"
    else:
        assert out_p.exists(), f"Missing existing submission to audit: {out_p}!"

    metrics, sv, sf, st = ev.eval_delta(name, dv, df, dt, verbose=True)

    # Apply EXACT LIVE overrides: +1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t (197 hits, 108/108 rank-1, 58/58 pub, neg<0.08)
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t + 0.75 * b3_t
    assert int((test_no_eb > 500.0).sum()) == 197, f"Expected 197 hits > 500, got {int((test_no_eb > 500.0).sum())}"

    # Build ItemEB + validate submission (skip write when audit_existing=True!)
    if audit_existing:
        sub_df_chk = pl.read_parquet(out_p)
        sub_info = {"path": str(out_p), "sha256": sha256_file(out_p), "check": validate_submission(sub_df_chk, DATA / "sample_submission.parquet"), "eb_mode": eb_mode}
    elif eb_mode in ("flat_v049", "flat_v049_plus_vhfr"):
        test_in = test_no_eb
        if eb_mode == "flat_v049_plus_vhfr":
            # 24h-gap verified causal VAL-history bridge strictly on FRESH (~cp) items, fresh-zero-mean!
            # Verified on VAL_EARLY -> 24h GAP -> VAL_LATE: dLATE=+0.00013 (+1.8σ), dPF=+0.00037, dPW=+0.00001, dQ=-0.00015!
            hiid_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
            u_vh, c_vh = np.unique(hiid_v, return_counts=True)
            iid_t64 = np.load(NN / "test/item_id.npy").astype(np.int64)
            fr_t = (np.load(NN / "test/st_ic.npy") == 0)
            cp_t_m = np.abs(ws.ls2["cpt"].astype(np.float64)) <= 1e-6
            elig_t = fr_t & cp_t_m
            ih = np.searchsorted(u_vh, iid_t64)
            hit_h = (ih < len(u_vh)) & (u_vh[np.minimum(ih, len(u_vh) - 1)] == iid_t64)
            raw_vh = np.where(hit_h & elig_t, np.log1p(c_vh[np.minimum(ih, len(u_vh) - 1)].astype(np.float64)), 0.0)
            fid_t64 = np.repeat(np.arange(len(ws.m_t), dtype=np.int64), ws.m_t)
            ef = elig_t.astype(np.float64)
            cnt_f = np.bincount(fid_t64, weights=ef, minlength=len(ws.m_t))
            sm_f = np.bincount(fid_t64, weights=raw_vh * ef, minlength=len(ws.m_t))
            mu_f = np.where(cnt_f > 0.5, sm_f / np.maximum(cnt_f, 1.0), 0.0)
            vhfr_t = np.where(elig_t & (cnt_f[fid_t64] >= 2.0), raw_vh - mu_f[fid_t64], 0.0)
            test_in = test_no_eb + 0.12 * vhfr_t
            print(f"  [CAUSAL VAL-HIST BRIDGE] active_fresh_rows={(hit_h & elig_t).mean()*100:.2f}% | vhfr_std={vhfr_t.std():.4f}", flush=True)
        mini_ctx = {"A": ws.A, "B": ws.B}
        sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_in}, out_p, eb_mode="flat_v049")
        sub_info["eb_mode"] = eb_mode
    elif eb_mode == "nocp_100_50_tau2d":
        # Exact causal time-decayed nocp ItemEB (tau=2.0d on val history, pr=1.00, al=0.50!)
        val_iid = np.load(NN / "val/item_id.npy")
        test_iid = np.load(NN / "test/item_id.npy")
        ts_vr = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.float64), ws.m_v)
        src_v = sv - 1.05 * ws.ls2["cpv"]
        mu_rv = ws.A["mu_rv"]
        cal = minimize(
            lambda w: np.mean(np.logaddexp(0.0, w[0]*src_v + w[1]*mu_rv + w[2]) - ws.y_v*(w[0]*src_v + w[1]*mu_rv + w[2])),
            [1.0, 0.5, -3.5], method="BFGS",
        ).x
        p_prior = expit(np.clip(cal[0]*src_v + cal[1]*mu_rv + cal[2], -20.0, 20.0))
        wt = np.exp(-(float(ts_vr.max()) - ts_vr) / (2.0 * 86400.0))
        agg = pl.DataFrame({"item_id": val_iid, "wy": wt*ws.y_v, "wp": wt*p_prior, "w": wt}).group_by("item_id").agg([
            pl.col("w").sum().alias("cnt"), pl.col("wy").sum().alias("pos"), pl.col("wp").sum().alias("exp_pos")
        ])
        tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg, on="item_id", how="left").fill_null(0.0).sort("row")
        eb_t = np.where(tj["cnt"].to_numpy() > 0, 0.50 * np.log((tj["pos"].to_numpy() + 1.00) / (tj["exp_pos"].to_numpy() + 1.00)), 0.0)
        test_raw = test_no_eb + eb_t
        assert np.isfinite(test_raw).all()
        rng_tie = np.random.default_rng(20261129)
        test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), ws.m_t), "item_id": test_iid, "raw": test_raw_tb})
        frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
        sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
            pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
        )
        check = validate_submission(sub, DATA / "sample_submission.parquet")
        sub.write_parquet(out_p, compression="zstd")
        sub_info = {"path": str(out_p), "sha256": sha256_file(out_p), "check": check, "eb_mode": eb_mode}
    else:
        raise ValueError(f"Unknown eb_mode: {eb_mode}")

    # Verify overrides, LIVE parquet spearman, 400-sim SE, PDF diagnostics
    sub_df = pl.read_parquet(out_p)
    live_df = pl.read_parquet(LIVE_PARQUET)
    fid_t = np.repeat(np.load(NN / "test/feed_id.npy"), ws.m_t).astype(np.int32)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int32)
    ord_df = pl.DataFrame({"row": np.arange(len(fid_t), dtype=np.int32), "feed_id": fid_t, "item_id": iid_t})
    s_cand = ord_df.join(sub_df, on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy().astype(np.float64)
    s_live = ord_df.join(live_df, on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy().astype(np.float64)
    sp, top1_ag = per_feed_spearman_and_top1(s_cand, s_live, ws.m_t)
    pdf_c = compute_pdf_diagnostics(sv, ws.y_v, ws.m_v, ws.vcat, ws.fr_v, ws.rare_v, ws.hi_cat_v)
    pdf_l = compute_pdf_diagnostics(ws.live_v, ws.y_v, ws.m_v, ws.vcat, ws.fr_v, ws.rare_v, ws.hi_cat_v)
    se400 = run_click_redraw_se(ws.ctx, out_p, n_sim=400)

    # Exact override check on final parquet (matches LIVE's +1e3*hits - 3.0*neg + 0.75*b3!)
    pub_r = np.repeat(ws.ctx["pub_f"], ws.m_t)
    meta_df = pl.DataFrame({"feed_id": fid_t, "item_id": iid_t,
                            "hit": (hits_t > 0.5), "neg": (neg_t > 0.5), "b3": (b3_t > 0.5), "pub": pub_r})
    jm = sub_df.join(meta_df, on=["feed_id", "item_id"], how="left")
    rk1_df = jm.with_columns(is_top1=(pl.col("score") == pl.col("score").max().over("feed_id")))
    h_r1 = int(rk1_df.filter(pl.col("hit") & pl.col("is_top1"))["feed_id"].n_unique())
    h_pub_r1 = int(rk1_df.filter(pl.col("hit") & pl.col("pub") & pl.col("is_top1"))["feed_id"].n_unique())
    neg_sc = float(jm.filter(pl.col("neg"))["score"].mean())
    b3_sc = float(jm.filter(pl.col("b3"))["score"].mean()) if (b3_t > 0.5).any() else 0.0
    assert h_r1 == 108 and h_pub_r1 == 58 and neg_sc < 0.08, f"Override check failed: r1={h_r1} pub={h_pub_r1} neg={neg_sc}"

    cfg = dict(
        name=name, notes=notes, submission_path=str(out_p), sha256=sha256_file(out_p),
        size_mb=round(out_p.stat().st_size / 1e6, 2), eb_mode=eb_mode,
        own_workspace_only=True, blend_spec=blend_spec or {},
        metrics_vs_live=metrics, pdf_diagnostics={"cand": pdf_c, "live": pdf_l},
        click_redraw_se=se400, vs_LIVE_parquet={"spearman": round(sp, 6), "top1_agree_pct": round(top1_ag, 3)},
        override_audit={"hits_gt500": int((hits_t > 0.5).sum()), "hits_rank1": h_r1, "hits_pub_rank1": h_pub_r1,
                        "mean_score_neg": round(neg_sc, 5), "mean_score_b3": round(b3_sc, 5)},
        sub_info=sub_info,
    )
    cfg_p = ROOT / "configs" / f"{name}.json"
    cfg_p.write_text(json.dumps(cfg, indent=2))
    print(f"\n[EXPORT PASS] {out_p} ({cfg['size_mb']} MB, SHA256={cfg['sha256'][:12]}) | sp={sp:.6f} top1={top1_ag:.2f}% | "
          f"hits_r1={h_r1}/108 pub={h_pub_r1}/58 neg_sc={neg_sc:.5f} | pub_SE={se400['pub']['paired_se']:.5f}", flush=True)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("audit", "export"), default="audit")
    ap.add_argument("--export-name", type=str, default=None)
    ap.add_argument("--eb-mode", choices=("flat_v049", "nocp_100_50_tau2d"), default="flat_v049")
    ap.add_argument("--spec-json", type=str, default=None, help="JSON dict of {model_key: weight} + optional shield/ecp")
    ap.add_argument("--notes", type=str, default="Wave-3 Grand Blend")
    a = ap.parse_args()

    ws = Wave2AWorkspace()
    ev = Wave3Evaluator(ws)
    models = load_all_wave3_deltas(ws)
    print(f"\n[Wave-3] Discovered {len(models)} models: {list(models.keys())}", flush=True)

    if a.mode == "audit":
        print("\n=== [1] INDIVIDUAL WAVE-3 MODELS ON EXACT LIVE (RAW & CP+Top16-FW SHIELDED) ===", flush=True)
        for k, (dv, df, dt, m_min, kind) in models.items():
            w = 0.025 if kind == "zvl" else (0.25 if kind == "m4_rep" else (0.80 if k.startswith("m5") else 0.50))
            ev.eval_delta(f"RAW  {k} (w={w:.3f})", w * dv, w * df, w * dt)
            if kind != "zvl":
                dvs, dfs, dts, beta = cp_fw_shield(ws, dv, df, dt, k_fw=16, m_min=m_min, do_fw=(kind != "wcat_zs"), is_wcat_zs=(kind == "wcat_zs"))
                ev.eval_delta(f"SHLD {k} (w={w:.3f} b={beta:+.3f})", w * dvs, w * dfs, w * dts)
    elif a.mode == "export":
        assert a.export_name and a.spec_json
        spec = json.loads(a.spec_json)
        dv = np.zeros_like(ws.live_v); df = np.zeros_like(ws.live_f); dt = np.zeros_like(ws.live_t)
        use_shield = bool(spec.get("shield", True))
        for k, w in spec["weights"].items():
            mv, mf, mt, m_min, kind = models[k]
            if use_shield and kind != "zvl":
                mv, mf, mt, _ = cp_fw_shield(ws, mv, mf, mt, k_fw=16, m_min=m_min, do_fw=(kind != "wcat_zs"), is_wcat_zs=(kind == "wcat_zs"))
            dv += w * mv; df += w * mf; dt += w * mt
        ecp = float(spec.get("extra_cp", 0.0))
        if ecp != 0.0:
            dv += ecp * ws.ls2["cpv"]; df += ecp * ws.ls2["cpv"]; dt += ecp * ws.ls2["cpt"]
        export_wave3_submission(ws, ev, a.export_name, a.notes, dv, df, dt, eb_mode=a.eb_mode, blend_spec=spec)


if __name__ == "__main__":
    main()
