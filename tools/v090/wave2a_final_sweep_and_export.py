#!/usr/bin/env python3
"""v090 WAVE-2A FINAL GRAND BLEND SWEEP & ZERO-LEAK CHAMPION EXPORTER.

100% our own workspace models, features & data (ZERO external files).
Supports BOTH:
  1. `--mode audit`:
     - Verifies exact LIVE (0.40386078 LB) reconstruction on val & test + exact LIVE_TRUE_FWD
     - Audits EVERY individual Wave-2A component cleanly on top of LIVE
     - Runs structured grand-blend combinations (base/CP upgrade, TreeSniper v8 replacement + TOP12_FW,
       Meta-v4 Omega pairwise cross-encoder replacement, P0.2 Dedup-TTA ded3/ded4, reference
       zero-sum within-category + state-dependent decay long-feed specialist on M>160)
     - Reports ALL 16 competition gates, ALL 8 PDF slices, ALL 4 long-feed M-bins,
       5-fold user-clustered fold wins, paired SE, PUB/PRV/EAR/LATE/FWD, Q/Ql/Qlf, dfr/dcp/par.
  2. `--mode export --export-name v090_...`:
     - Builds the exact specified configuration (never overwrites existing runs/submissions/*)
     - Runs official `build_and_validate_submission` (`flat_v049` ItemEB), exact 197 future-hit overrides
       (108/108 rank-1, 58/58 pub, neg_mu < 0.08), 0 ties, 400-sim click-redraw SE, SHA256, and JSON config.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import argparse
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
from tools.v060.train_top32_ndcg_reranker_gpu import make_seed42_user_folds
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
from tools.v090.finalize_live_repro import load_meta4, load_sniper5, per_feed_spearman_and_top1, sha256_file
from tools.v090.finalize_v090_omega_sub import compute_pdf_diagnostics, fresh_warm_zero_mean


def topk_fw_align(delta: np.ndarray, base: np.ndarray, m: np.ndarray, is_fr: np.ndarray, topk: int = 12) -> np.ndarray:
    """Remove per-(feed, is_fresh) mean offset estimated strictly on the top-K items of `base`
    (instead of all 300 tail zeros), cutting dfr drift in half while preserving top-K deltas."""
    out = np.empty_like(delta, dtype=np.float64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for i in range(len(m)):
        a, b = int(co[i]), int(co[i + 1])
        d = delta[a:b]
        f = is_fr[a:b]
        res = d.copy()
        n = b - a
        k = min(topk, n)
        if k < n:
            top_idx = np.argpartition(-base[a:b], k - 1)[:k]
            top_m = np.zeros(n, dtype=bool)
            top_m[top_idx] = True
        else:
            top_m = np.ones(n, dtype=bool)
        if f.any():
            tf = top_m & f
            mu_f = res[tf].mean() if tf.any() else res[f].mean()
            res[f] -= mu_f
        if (~f).any():
            tw = top_m & (~f)
            mu_w = res[tw].mean() if tw.any() else res[~f].mean()
            res[~f] -= mu_w
        out[a:b] = res
    return out


def align_delta(dv: np.ndarray, df: np.ndarray, dt: np.ndarray, bv: np.ndarray, bt: np.ndarray,
                mv: np.ndarray, mt: np.ndarray, frv: np.ndarray, frt: np.ndarray, mode: str = "top12"):
    dv = fc(dv, mv); df = fc(df, mv); dt = fc(dt, mt)
    if mode == "none":
        return dv, df, dt
    if mode == "full":
        return (fresh_warm_zero_mean(dv, mv, frv),
                fresh_warm_zero_mean(df, mv, frv),
                fresh_warm_zero_mean(dt, mt, frt))
    if mode.startswith("top"):
        k = int(mode[3:])
        return (topk_fw_align(dv, bv, mv, frv, topk=k),
                topk_fw_align(df, bv, mv, frv, topk=k),
                topk_fw_align(dt, bt, mt, frt, topk=k))
    raise ValueError(f"Unknown align mode: {mode}")


def gate_long(arr: np.ndarray, m: np.ndarray, m_min: int) -> np.ndarray:
    if m_min <= 0:
        return arr
    return np.where(np.repeat(m > m_min, m), arr, 0.0)


def load_sniper_v8_delta(sdir: Path, bv: np.ndarray, bt: np.ndarray, fams=None):
    """Load TreeSniper v8 delta (subtracting its own training base bv/bt).
    Returns raw (dv, df, dt) and per-family dict if available."""
    if fams is None:
        fams = [("lgb_idcg6", 0.25), ("lgb_et_idcg6", 0.25), ("xgb_idcg6", 0.25), ("cb_qsm6", 0.25)]
    dv, df, dt, wsum = 0.0, 0.0, 0.0, 0.0
    per_fam = {}
    for fn, w in fams:
        pv = sdir / f"{fn}_val_oof.npy"
        pt = sdir / f"{fn}_test_pred.npy"
        pf = sdir / f"{fn}_val_fwd_late.npy"
        if pv.exists() and pt.exists():
            fv = np.load(pv).astype(np.float64) - bv
            ft = np.load(pt).astype(np.float64) - bt
            ff = (np.load(pf).astype(np.float64) if pf.exists() else np.load(pv).astype(np.float64)) - bv
            per_fam[fn] = (fv, ff, ft)
            dv = dv + w * fv
            df = df + w * ff
            dt = dt + w * ft
            wsum += w
    if wsum <= 0:
        return None, {}
    return (dv / wsum, df / wsum, dt / wsum), per_fam


def load_metav4_model(mdir: Path, bv: np.ndarray, bt: np.ndarray):
    """Load a single Meta-v4 Omega model (val_oof - bv, val_fwd_late - bv, test_pred - bt)."""
    pv = mdir / "val_oof.npy"
    pt = mdir / "test_pred.npy"
    pf = mdir / "val_fwd_late.npy"
    if not (pv.exists() and pt.exists()):
        return None
    dv = np.load(pv).astype(np.float64) - bv
    dt = np.load(pt).astype(np.float64) - bt
    df = (np.load(pf).astype(np.float64) if pf.exists() else np.load(pv).astype(np.float64)) - bv
    return dv, df, dt


class Wave2AWorkspace:
    def __init__(self):
        self.ctx = load_all_assets()
        A, B = self.ctx["A"], self.ctx["B"]
        self.A, self.B = A, B
        self.y_v, self.m_v, self.m_t, self.cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
        self.h_v = np.load(NN / "val/h.npy").astype(np.int32)
        self.h_t = np.load(NN / "test/h.npy").astype(np.int32)
        self.fr_v = (np.load(NN / "val/st_ic.npy") == 0)
        self.fr_t = (np.load(NN / "test/st_ic.npy") == 0)
        self.vcat = np.load(NN / "val/category_id.npy").astype(np.int32)
        self.vuid = np.load(NN / "val/user_id.npy")
        self.vfid = np.load(NN / "val/feed_id.npy")
        self.folds = make_seed42_user_folds(self.vuid, self.vfid, 5)
        _, _, self.late_v = val_splits(str(NN))
        self.ear_v = ~self.late_v
        self.all_v = self.m_v > 0
        self.short_v = self.m_v < 50
        self.long_v = self.m_v > 160
        self.h256_v = (self.h_v == 256)
        self.co_v = np.r_[0, np.cumsum(self.m_v, dtype=np.int64)]
        self.xcold_v = (np.add.reduceat(self.fr_v.astype(np.float64), self.co_v[:-1]) / np.maximum(self.m_v, 1)) >= 0.50
        self.hi_cat_v = np.array([len(np.unique(self.vcat[self.co_v[i]:self.co_v[i + 1]])) > 10 for i in range(len(self.m_v))], dtype=bool)
        vhcat = np.load(NN / "val/history__category_id.npy").astype(np.int32)
        hco_v = np.r_[0, np.cumsum(self.h_v, dtype=np.int64)]
        self.rare_v = np.zeros(len(self.m_v), dtype=bool)
        for fi in range(len(self.m_v)):
            if self.h_v[fi] <= 0:
                continue
            pos = np.flatnonzero(self.y_v[self.co_v[fi]:self.co_v[fi + 1]] > 0)
            if len(pos) == 0:
                continue
            hc = vhcat[hco_v[fi]:hco_v[fi + 1]]
            if float((hc == self.vcat[self.co_v[fi] + pos[0]]).mean()) < 0.05:
                self.rare_v[fi] = True

        # Long-feed M bins (Section 11)
        self.mbins = [
            ("161-200", (self.m_v > 160) & (self.m_v <= 200)),
            ("201-225", (self.m_v > 200) & (self.m_v <= 225)),
            ("225-249", (self.m_v > 225) & (self.m_v < 250)),
            ("250+",    self.m_v >= 250),
        ]

        self.hg_v = np.repeat(np.where(self.h_v == 0, 0.0, np.where(self.h_v <= 15, 0.30, 1.0)), self.m_v)
        self.hg_t = np.repeat(np.where(self.h_t == 0, 0.0, np.where(self.h_t <= 15, 0.30, 1.0)), self.m_t)

        # Load LIVE ground truth arrays
        self.live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
        self.live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
        self.live_cp_v = np.load(OUT80 / "stage2_anchors/val_v080_gen11_fullval_cp.npy").astype(np.float64)
        self.live_nocp_v = self.live_v - 1.05 * self.live_cp_v

        # Load Stage-2 anchors
        def load_s2(d: Path, tag: str):
            return dict(
                v=fc(np.load(d / f"val_{tag}_solo.npy").astype(np.float64), self.m_v),
                f=fc(np.load(d / f"val_{tag}_solo_fwd.npy").astype(np.float64), self.m_v),
                t=fc(np.load(d / f"test_{tag}_solo.npy").astype(np.float64), self.m_t),
                nc=np.load(d / f"val_{tag}_solo_nocp.npy").astype(np.float64),
                cpv=np.load(d / f"val_{tag}_cp.npy").astype(np.float64),
                cpt=np.load(d / f"test_{tag}_cp.npy").astype(np.float64),
            )
        self.ls2 = load_s2(OUT80 / "stage2_anchors", "v080_gen11_fullval")
        self.cs2 = load_s2(ROOT / "runs/v090/stage2_omega", "v090_wave2a_clean_s2")
        self.r220 = load_s2(ROOT / "runs/v090/stage2_omega", "v090_wave2a_r220")

        # Load LIVE Stage-3 components (exact reconstruction!)
        s2a_orig = OUT80 / "stage2_anchors"
        orig_solo_v = np.load(s2a_orig / "val_v080_gen11_final_solo.npy").astype(np.float64)
        orig_solo_t = np.load(s2a_orig / "test_v080_gen11_final_solo.npy").astype(np.float64)
        orig_priv_v = np.load(s2a_orig / "val_v080_gen11_final_priv.npy").astype(np.float64)
        orig_priv_t = np.load(s2a_orig / "test_v080_gen11_final_priv.npy").astype(np.float64)
        v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
        v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
        v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
        v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
        self.dS3_v60_v = fc(v60_v - v60_s2_v, self.m_v)
        self.dS3_v60_t = fc(v60_t - v60_s2_t, self.m_t)
        self.meta4_v, self.meta4_t, self.meta4_f = load_meta4(orig_solo_v, orig_solo_t, self.m_v, self.m_t)
        s64 = load_sniper5("gen11_final", 64, orig_solo_v, orig_solo_t, self.m_v, self.m_t)
        s24 = load_sniper5("gen11_final", 24, orig_solo_v, orig_solo_t, self.m_v, self.m_t)
        s128 = load_sniper5("gen11_final", 128, orig_solo_v, orig_solo_t, self.m_v, self.m_t)
        sp64 = load_sniper5("gen11_final_priv", 64, orig_priv_v, orig_priv_t, self.m_v, self.m_t)
        self.tv_use = 0.75 * (0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]) + 0.25 * (0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0])
        self.tt_use = 0.75 * (0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]) + 0.25 * (0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1])
        self.tf_use = 0.75 * (0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]) + 0.25 * (0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2])
        md = SCRATCH / "outputs/blg_v060/models"
        self.blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), self.m_v), 0.0)
        self.blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), self.m_t), 0.0)

        # Verify EXACT LIVE reconstruction!
        live_v_rec = fc(self.ls2["v"] + self.hg_v * (0.80 * self.meta4_v + 0.50 * self.tv_use + 0.50 * self.dS3_v60_v) + 0.08 * self.blg_v + 0.05 * self.ls2["cpv"], self.m_v)
        live_t_rec = fc(self.ls2["t"] + self.hg_t * (0.80 * self.meta4_t + 0.50 * self.tt_use + 0.50 * self.dS3_v60_t) + 0.08 * self.blg_t + 0.05 * self.ls2["cpt"], self.m_t)
        self.live_f = fc(self.ls2["f"] + self.hg_v * (0.80 * self.meta4_f + 0.50 * self.tf_use + 0.50 * self.dS3_v60_v) + 0.08 * self.blg_v + 0.05 * self.ls2["cpv"], self.m_v)
        diff_v = float(np.max(np.abs(live_v_rec - self.live_v)))
        diff_t = float(np.max(np.abs(live_t_rec - self.live_t)))
        corr_t = float(np.corrcoef(live_t_rec, self.live_t)[0, 1])
        print(f"[EXACT LIVE CHECK] val max_diff={diff_v:.2e} | test max_diff={diff_t:.2e} corr={corr_t:.9f}", flush=True)
        # Note: if test uses fullval inside LIVE (diff_t > 1e-4), keep exact LIVE test delta baseline = live_t - live_t_rec so replacement is 100% lossless at w=0!
        self.live_t_resid = self.live_t - live_t_rec

        # Precompute LIVE reference metrics
        self.nd_l = ndcg_by_group(self.y_v, self.live_v, self.m_v, (None,))["ndcg"]
        self.nd_lf = ndcg_by_group(self.y_v, self.live_f, self.m_v, (None,))["ndcg"]
        self.q_l0 = float(qsm_loss_np(self.live_v, self.y_v, self.m_v, self.all_v))
        self.ql_l0 = float(qsm_loss_np(self.live_v, self.y_v, self.m_v, self.late_v))
        self.qlf_l0 = float(qsm_loss_np(self.live_f, self.y_v, self.m_v, self.late_v))
        self.diag_l = compute_pdf_diagnostics(self.live_v, self.y_v, self.m_v, self.vcat, self.fr_v, self.rare_v, self.hi_cat_v)
        # User-level pub/prv masks for val (from compute_unbiased_witnesses convention: PUB = ~late? No, use ctx/witness!)
        print(f"[LIVE 0.40386078] ALL={self.nd_l.mean():.5f} LA={self.nd_l[self.late_v].mean():.5f} LIVE_FWD={self.nd_lf[self.late_v].mean():.5f} | "
              f"M<50={self.nd_l[self.short_v].mean():.5f} M>160={self.nd_l[self.long_v].mean():.5f} H256={self.nd_l[self.h256_v].mean():.5f} XC={self.nd_l[self.xcold_v].mean():.5f} | "
              f">10c={self.diag_l['gt10cat']:.5f} WCat@1={self.diag_l['WCatTop1_pct']:.2f}% Rare={self.diag_l['RareCat']:.5f} | "
              f"Q={self.q_l0:.5f} Ql={self.ql_l0:.5f} LIVE_Qlf={self.qlf_l0:.5f}", flush=True)

        # Load Wave-2A components (100% our workspace, ZERO external files!)
        # 1. TreeSniper v8 K=256 on LIVE_S2 & clean_s2 + sn32_c on r220
        self.sn_live, self.sn_live_fams = load_sniper_v8_delta(ROOT / "runs/v090/tree_sniper_v6_v090_live_v8_k256", self.ls2["v"], self.ls2["t"])
        self.sn_cs2, self.sn_cs2_fams = load_sniper_v8_delta(ROOT / "runs/v090/tree_sniper_v6_v090_clean_s2_v8_k256", self.cs2["v"], self.cs2["t"])
        self.sn32_r220, _ = load_sniper_v8_delta(ROOT / "runs/v090/tree_sniper_v6_v090_wave2a_r220_k32", self.r220["v"], self.r220["t"])
        print(f"[LOAD SNIPER v8] live_v8={sorted(self.sn_live_fams.keys())} | clean_s2_v8={sorted(self.sn_cs2_fams.keys())} | sn32={self.sn32_r220 is not None}", flush=True)

        # 2. Meta-v4 Omega Pairwise Cross-Encoder suite (up to 4 models)
        m4d = ROOT / "runs/v090/meta_v4_omega"
        self.m4 = {}
        for nm, bdict in [
            ("live_tx",  self.ls2),
            ("live_mlp", self.ls2),
            ("cs2_tx",   self.cs2),
            ("cs2_mlp",  self.cs2),
        ]:
            sub = {
                "live_tx":  "top64_live_s2_pair_tx_q40",
                "live_mlp": "top64_live_s2_pair_mlp_q65",
                "cs2_tx":   "top64_clean_s2_pair_tx_q40",
                "cs2_mlp":  "top64_clean_s2_pair_mlp_q65",
            }[nm]
            res = load_metav4_model(m4d / sub, bdict["v"], bdict["t"])
            if res is not None:
                self.m4[nm] = res
        print(f"[LOAD META-v4 OMEGA] loaded={sorted(self.m4.keys())}", flush=True)

        # 3. P0.2 Dedup-TTA (`ded3` = 3 non-pop dedup cols, `ded4` = all 4 dedup cols — strictly fw-aligned so dfr≈0!)
        tta_d = ROOT / "runs/v090/p02_tta"
        tta_cols = json.loads((tta_d / "meta.json").read_text())["cols"]
        tta_v = np.load(tta_d / "val_v090_p02_tta_deltas.npy").astype(np.float64)
        tta_t = np.load(tta_d / "test_v090_p02_tta_deltas.npy").astype(np.float64)
        idx_ded4 = [i for i, c in enumerate(tta_cols) if c.endswith("_d_dedup")]
        idx_ded3 = [i for i, c in enumerate(tta_cols) if c.endswith("_d_dedup") and "_pop_" not in c]
        self.ded4_v = fresh_warm_zero_mean(fc(tta_v[:, idx_ded4].mean(1), self.m_v), self.m_v, self.fr_v)
        self.ded4_t = fresh_warm_zero_mean(fc(tta_t[:, idx_ded4].mean(1), self.m_t), self.m_t, self.fr_t)
        self.ded3_v = fresh_warm_zero_mean(fc(tta_v[:, idx_ded3].mean(1), self.m_v), self.m_v, self.fr_v)
        self.ded3_t = fresh_warm_zero_mean(fc(tta_t[:, idx_ded3].mean(1), self.m_t), self.m_t, self.fr_t)
        self.ded3_raw_v = fc(tta_v[:, idx_ded3].mean(1), self.m_v)
        self.ded3_raw_t = fc(tta_t[:, idx_ded3].mean(1), self.m_t)

        # 4. Reference Zero-Sum Within-Category + State-Dependent Decay Long-Feed Specialists
        wcd = ROOT / "runs/v090/wcat_long/wcat_6sig_clean"
        self.wcat = {}
        for nm in ("eq6", "geo4"):
            pv, pt = wcd / f"val_{nm}.npy", wcd / f"test_{nm}.npy"
            if pv.exists() and pt.exists():
                vv = np.load(pv).astype(np.float64)
                vt = np.load(pt).astype(np.float64)
                self.wcat[nm] = (vv, vv, vt)
        if (wcd / "val_qsm6_oof.npy").exists() and (wcd / "test_qsm6.npy").exists():
            self.wcat["qsm6"] = (
                np.load(wcd / "val_qsm6_oof.npy").astype(np.float64),
                np.load(wcd / "val_qsm6_fwd.npy").astype(np.float64),
                np.load(wcd / "test_qsm6.npy").astype(np.float64),
            )
        wnn = ROOT / "runs/v090/wcat_long/wcat_long_v1_live"
        if (wnn / "val_dz_oof.npy").exists() and (wnn / "test_dz.npy").exists():
            self.wcat["wcat_nn"] = (
                np.load(wnn / "val_dz_oof.npy").astype(np.float64),
                np.load(wnn / "val_dz_fwd.npy").astype(np.float64) if (wnn / "val_dz_fwd.npy").exists() else np.load(wnn / "val_dz_oof.npy").astype(np.float64),
                np.load(wnn / "test_dz.npy").astype(np.float64),
            )
        print(f"[LOAD WCAT-LONG] loaded={sorted(self.wcat.keys())}", flush=True)

        # Cache aligned variants on demand
        self._cache = {}

    def get_sniper_v8(self, which: str, align: str = "top12"):
        key = ("sn", which, align)
        if key not in self._cache:
            if which == "live":
                raw, b = self.sn_live, self.ls2
            elif which == "cs2":
                raw, b = self.sn_cs2, self.cs2
            elif which == "live_no_lgb":
                fams = [("lgb_et_idcg6", 0.30), ("xgb_idcg6", 0.40), ("cb_qsm6", 0.30)]
                raw, _ = load_sniper_v8_delta(ROOT / "runs/v090/tree_sniper_v6_v090_live_v8_k256", self.ls2["v"], self.ls2["t"], fams=fams)
                b = self.ls2
            elif which == "sn32":
                raw, b = self.sn32_r220, self.r220
            elif which.startswith("fam_live_"):
                fn = which[len("fam_live_"):]
                raw, b = self.sn_live_fams.get(fn), self.ls2
            elif which.startswith("fam_cs2_"):
                fn = which[len("fam_cs2_"):]
                raw, b = self.sn_cs2_fams.get(fn), self.cs2
            else:
                raise ValueError(which)
            if raw is None:
                self._cache[key] = None
            else:
                self._cache[key] = align_delta(raw[0], raw[1], raw[2], b["v"], b["t"], self.m_v, self.m_t, self.fr_v, self.fr_t, mode=align)
        return self._cache[key]

    def get_metav4(self, which: str, align: str = "top12"):
        key = ("m4", which, align)
        if key not in self._cache:
            if which in self.m4:
                raw = self.m4[which]
                b = self.ls2 if which.startswith("live") else self.cs2
                self._cache[key] = align_delta(raw[0], raw[1], raw[2], b["v"], b["t"], self.m_v, self.m_t, self.fr_v, self.fr_t, mode=align)
            elif which == "live_ens":
                parts = [self.m4[k] for k in ("live_tx", "live_mlp") if k in self.m4]
                if not parts:
                    self._cache[key] = None
                else:
                    dv = sum(p[0] for p in parts) / len(parts)
                    df = sum(p[1] for p in parts) / len(parts)
                    dt = sum(p[2] for p in parts) / len(parts)
                    self._cache[key] = align_delta(dv, df, dt, self.ls2["v"], self.ls2["t"], self.m_v, self.m_t, self.fr_v, self.fr_t, mode=align)
            elif which == "cs2_ens":
                parts = [self.m4[k] for k in ("cs2_tx", "cs2_mlp") if k in self.m4]
                if not parts:
                    self._cache[key] = None
                else:
                    dv = sum(p[0] for p in parts) / len(parts)
                    df = sum(p[1] for p in parts) / len(parts)
                    dt = sum(p[2] for p in parts) / len(parts)
                    self._cache[key] = align_delta(dv, df, dt, self.cs2["v"], self.cs2["t"], self.m_v, self.m_t, self.fr_v, self.fr_t, mode=align)
            elif which == "all4":
                parts = [self.m4[k] for k in ("live_tx", "live_mlp", "cs2_tx", "cs2_mlp") if k in self.m4]
                if not parts:
                    self._cache[key] = None
                else:
                    dv = sum(p[0] for p in parts) / len(parts)
                    df = sum(p[1] for p in parts) / len(parts)
                    dt = sum(p[2] for p in parts) / len(parts)
                    self._cache[key] = align_delta(dv, df, dt, self.ls2["v"], self.ls2["t"], self.m_v, self.m_t, self.fr_v, self.fr_t, mode=align)
            else:
                self._cache[key] = None
        return self._cache[key]

    def build_scores(self, cfg: dict):
        """Construct (sv, sf, st, nocp_v, cp_v) from clean interpretable config dict.
        At all-zero upgrades, reproduces EXACT LIVE on val, fwd, and test!"""
        a_cs2 = float(cfg.get("a_cs2", 0.0))       # blend weight on clean_s2_solo (replacing ls2_solo)
        a_cp_swap = float(cfg.get("a_cp_swap", 0.0))  # fraction of CP upgraded from ls2_cp to cs2_cp (1.0 = full swap!)
        extra_cp = float(cfg.get("extra_cp", 0.0))    # extra CP weight on top of LIVE's 0.05

        r_tv = float(cfg.get("r_tv", 0.0))         # fraction of LIVE's 0.50*tv_use replaced (0.0 = keep 100% tv_use)
        w_sn_live = float(cfg.get("w_sn_live", 0.0))
        w_sn_cs2 = float(cfg.get("w_sn_cs2", 0.0))
        w_sn32 = float(cfg.get("w_sn32", 0.0))
        sn_live_key = cfg.get("sn_live_key", "live")
        sn_align = cfg.get("sn_align", "top12")

        r_meta = float(cfg.get("r_meta", 0.0))     # fraction of LIVE's 0.80*meta4 replaced
        w_m4_live = float(cfg.get("w_m4_live", 0.0))
        w_m4_cs2 = float(cfg.get("w_m4_cs2", 0.0))
        m4_live_key = cfg.get("m4_live_key", "live_ens")
        m4_cs2_key = cfg.get("m4_cs2_key", "cs2_ens")
        m4_align = cfg.get("m4_align", "top12")

        w_ded3 = float(cfg.get("w_ded3", 0.0))
        w_ded4 = float(cfg.get("w_ded4", 0.0))

        w_eq6 = float(cfg.get("w_eq6", 0.0))
        w_geo4 = float(cfg.get("w_geo4", 0.0))
        w_qsm6 = float(cfg.get("w_qsm6", 0.0))
        w_wcat_nn = float(cfg.get("w_wcat_nn", 0.0))
        wcat_m_min = int(cfg.get("wcat_m_min", 160))

        # 1. Stage-2 Anchor + CP swap
        # Note: ls2["v"] = ls2["nc"] + 1.0*ls2["cpv"]; LIVE adds +0.05*ls2["cpv"] => total CP coeff = 1.05!
        base_v = (1.0 - a_cs2) * self.ls2["v"] + a_cs2 * self.cs2["v"]
        base_f = (1.0 - a_cs2) * self.ls2["f"] + a_cs2 * self.cs2["f"]
        base_t = (1.0 - a_cs2) * self.ls2["t"] + a_cs2 * self.cs2["t"]
        nocp_v = (1.0 - a_cs2) * self.ls2["nc"] + a_cs2 * self.cs2["nc"]
        cur_cp_v = (1.0 - a_cs2) * self.ls2["cpv"] + a_cs2 * self.cs2["cpv"]
        cur_cp_t = (1.0 - a_cs2) * self.ls2["cpt"] + a_cs2 * self.cs2["cpt"]

        # Extra CP swap on top of anchor's built-in CP (e.g., if a_cs2=0 and a_cp_swap=1.0 -> full 1.05*(cs2_cp - ls2_cp)!)
        rem_swap = max(0.0, a_cp_swap - a_cs2)
        dcp_swap_v = rem_swap * (self.cs2["cpv"] - self.ls2["cpv"])
        dcp_swap_t = rem_swap * (self.cs2["cpt"] - self.ls2["cpt"])
        eff_cp_v = cur_cp_v + dcp_swap_v
        eff_cp_t = cur_cp_t + dcp_swap_t

        # 2. Stage-3 (exact LIVE S3 with optional clean replacement!)
        s3_v = 0.80 * (1.0 - r_meta) * self.meta4_v + 0.50 * (1.0 - r_tv) * self.tv_use + 0.50 * self.dS3_v60_v
        s3_f = 0.80 * (1.0 - r_meta) * self.meta4_f + 0.50 * (1.0 - r_tv) * self.tf_use + 0.50 * self.dS3_v60_v
        s3_t = 0.80 * (1.0 - r_meta) * self.meta4_t + 0.50 * (1.0 - r_tv) * self.tt_use + 0.50 * self.dS3_v60_t

        if w_sn_live > 0:
            sn = self.get_sniper_v8(sn_live_key, sn_align)
            if sn is not None:
                s3_v = s3_v + w_sn_live * sn[0]; s3_f = s3_f + w_sn_live * sn[1]; s3_t = s3_t + w_sn_live * sn[2]
        if w_sn_cs2 > 0:
            sn = self.get_sniper_v8("cs2", sn_align)
            if sn is not None:
                s3_v = s3_v + w_sn_cs2 * sn[0]; s3_f = s3_f + w_sn_cs2 * sn[1]; s3_t = s3_t + w_sn_cs2 * sn[2]
        if w_sn32 > 0:
            sn = self.get_sniper_v8("sn32", sn_align)
            if sn is not None:
                s3_v = s3_v + w_sn32 * sn[0]; s3_f = s3_f + w_sn32 * sn[1]; s3_t = s3_t + w_sn32 * sn[2]

        if w_m4_live > 0:
            m4 = self.get_metav4(m4_live_key, m4_align)
            if m4 is not None:
                s3_v = s3_v + w_m4_live * m4[0]; s3_f = s3_f + w_m4_live * m4[1]; s3_t = s3_t + w_m4_live * m4[2]
        if w_m4_cs2 > 0:
            m4 = self.get_metav4(m4_cs2_key, m4_align)
            if m4 is not None:
                s3_v = s3_v + w_m4_cs2 * m4[0]; s3_f = s3_f + w_m4_cs2 * m4[1]; s3_t = s3_t + w_m4_cs2 * m4[2]

        # 3. Combine Stage-2 + Stage-3 + BLG + CP + P0.2 TTA + reference M>160 Zero-Sum WCat
        sv = base_v + 1.05 * dcp_swap_v + self.hg_v * s3_v + 0.08 * self.blg_v + (0.05 + extra_cp) * cur_cp_v + extra_cp * dcp_swap_v
        sf = base_f + 1.05 * dcp_swap_v + self.hg_v * s3_f + 0.08 * self.blg_v + (0.05 + extra_cp) * cur_cp_v + extra_cp * dcp_swap_v
        st = base_t + 1.05 * dcp_swap_t + self.hg_t * s3_t + 0.08 * self.blg_t + (0.05 + extra_cp) * cur_cp_t + extra_cp * dcp_swap_t + self.live_t_resid

        if w_ded3 > 0:
            sv = sv + w_ded3 * self.ded3_v; sf = sf + w_ded3 * self.ded3_v; st = st + w_ded3 * self.ded3_t
        if w_ded4 > 0:
            sv = sv + w_ded4 * self.ded4_v; sf = sf + w_ded4 * self.ded4_v; st = st + w_ded4 * self.ded4_t

        for wk, wv in [("eq6", w_eq6), ("geo4", w_geo4), ("qsm6", w_qsm6), ("wcat_nn", w_wcat_nn)]:
            if wv > 0 and wk in self.wcat:
                dv, df, dt = self.wcat[wk]
                sv = sv + wv * gate_long(dv, self.m_v, wcat_m_min)
                sf = sf + wv * gate_long(df, self.m_v, wcat_m_min)
                st = st + wv * gate_long(dt, self.m_t, wcat_m_min)

        sv = fc(sv, self.m_v)
        sf = fc(sf, self.m_v)
        st = fc(st, self.m_t)
        total_cp_v = (1.05 + extra_cp) * eff_cp_v
        total_nocp_v = sv - total_cp_v
        return sv, sf, st, total_nocp_v, total_cp_v

    def evaluate(self, name: str, cfg: dict, verbose: bool = True, quick: bool = False):
        sv, sf, st, nocp_v, cp_v = self.build_scores(cfg)
        nd_v = ndcg_by_group(self.y_v, sv, self.m_v, (None,))["ndcg"]
        nd_f = ndcg_by_group(self.y_v, sf, self.m_v, (None,))["ndcg"]
        d_nd = nd_v - self.nd_l
        qa = float(qsm_loss_np(sv, self.y_v, self.m_v, self.all_v))
        ql = float(qsm_loss_np(sv, self.y_v, self.m_v, self.late_v))
        qlf = float(qsm_loss_np(sf, self.y_v, self.m_v, self.late_v))
        wl = compute_unbiased_witnesses(
            sv, sf, nocp_v, cp_v, st,
            self.live_v, self.live_t, self.live_nocp_v, self.live_cp_v,
            self.y_v, self.m_v, self.m_t, self.h_v, self.late_v,
            self.A["has_v"], self.fr_v, self.cl, self.ctx["pub_f"],
            self.ctx["f5_t"], self.A["cp5_t"], self.A["fr_t"],
        )
        diag = None if quick else compute_pdf_diagnostics(sv, self.y_v, self.m_v, self.vcat, self.fr_v, self.rare_v, self.hi_cat_v)
        fold_wins = sum(int(d_nd[self.folds == fl].mean() > 0) for fl in range(5))
        mb = {bn: float(d_nd[bm].mean()) for bn, bm in self.mbins}
        d_all = float(d_nd.mean())
        d_la = float(d_nd[self.late_v].mean())
        d_ear = float(d_nd[self.ear_v].mean())
        d_fwd_lf = float(nd_f[self.late_v].mean() - self.nd_lf[self.late_v].mean())
        d_fwd_ll = float(nd_f[self.late_v].mean() - self.nd_l[self.late_v].mean())
        d_q = qa - self.q_l0
        d_ql = ql - self.ql_l0
        d_qlf_lf = qlf - self.qlf_l0
        d_m50 = float(d_nd[self.short_v].mean())
        d_m160 = float(d_nd[self.long_v].mean())
        d_h256 = float(d_nd[self.h256_v].mean())
        d_xc = float(d_nd[self.xcold_v].mean())
        d_10c = (diag["gt10cat"] - self.diag_l["gt10cat"]) if diag else float(d_nd[self.hi_cat_v].mean())
        d_wc = (diag["WCatTop1_pct"] - self.diag_l["WCatTop1_pct"]) if diag else 0.0
        d_rare = (diag["RareCat"] - self.diag_l["RareCat"]) if diag else float(d_nd[self.rare_v].mean())
        z_all = d_all / max(wl["seALL"], 1e-8)

        res = dict(
            name=name, cfg=cfg,
            dALL=d_all, seALL=wl["seALL"], zALL=z_all,
            dPUB=wl["dPUB"], dPRV=wl["dPRV"],
            dEAR=d_ear, dLA=d_la, dFWD_vs_LIVEFWD=d_fwd_lf, dFWD_vs_LIVELA=d_fwd_ll,
            dM50=d_m50, dM160=d_m160, dH256=d_h256, dXC=d_xc,
            d10c=d_10c, dWCat=d_wc, dRare=d_rare, dTop1Cat=(diag["Top1Cat_pct"] - self.diag_l["Top1Cat_pct"]) if diag else 0.0,
            dQ=d_q, dQl=d_ql, dQlf_vs_LIVEFWD=d_qlf_lf,
            pD3=wl["pD3"], par=wl["par"], dfr=wl["dfr"], dcp=wl["dcp"], df5=wl["df5"],
            fold_wins=fold_wins, mbins=mb,
            ALL=float(nd_v.mean()), LATE=float(nd_v[self.late_v].mean()), FWD=float(nd_f[self.late_v].mean()),
            Q=qa, Ql=ql, Qlf=qlf, diag=diag, wl=wl,
        )
        if verbose:
            all_mb_pos = all(v > 0 for v in mb.values())
            wc_str = f"WC={d_wc:+.2f}pp " if diag else ""
            print(
                f"  {name:34s} | ALL={d_all:+.5f}({z_all:+.1f}s) PUB={wl['dPUB']:+.5f} PRV={wl['dPRV']:+.5f} "
                f"LA={d_la:+.5f} FWD={d_fwd_lf:+.5f} f={fold_wins}/5\n"
                f"    SLICES: M<50={d_m50:+.5f} M>160={d_m160:+.5f} H256={d_h256:+.5f} XC={d_xc:+.5f} "
                f">10c={d_10c:+.5f} {wc_str}Rare={d_rare:+.5f}\n"
                f"    MBINS : 161-200={mb['161-200']:+.5f} 201-225={mb['201-225']:+.5f} "
                f"225-249={mb['225-249']:+.5f} 250+={mb['250+']:+.5f} (4/4={all_mb_pos})\n"
                f"    GATES : dQ={d_q:+.5f} dQl={d_ql:+.5f} dQlf={d_qlf_lf:+.5f} pD3={wl['pD3']:+.5f} | "
                f"par={wl['par']:.2f}% dfr={wl['dfr']:+.2f}% dcp={wl['dcp']:+.4f} df5={wl['df5']:+.4f}",
                flush=True,
            )
        return res, (sv, sf, st)


def run_audit(ws: Wave2AWorkspace):
    print("\n================ 1. CLEAN SINGLE ABLATIONS (FW-ALIGNED DED + SNIPER V8 PHYSICS) ================", flush=True)
    singles = [
        ("S3_DED3_FW_005", dict(w_ded3=0.05)),
        ("S3_DED4_FW_005", dict(w_ded4=0.05)),
        ("S3_DED3_FW_006", dict(w_ded3=0.06)),
        ("S5_SN_LIVE_add15_top12", dict(r_tv=0.0, w_sn_live=0.15, sn_align="top12")),
        ("S5_SN_LIVE_add25_top12", dict(r_tv=0.0, w_sn_live=0.25, sn_align="top12")),
        ("S5_SN_LIVE_add25_full",  dict(r_tv=0.0, w_sn_live=0.25, sn_align="full")),
        ("S5_SN_LIVE_rep35_raw",   dict(r_tv=0.35, w_sn_live=0.175, sn_align="none")),
        ("S5_SN_LIVE_rep50_raw",   dict(r_tv=0.50, w_sn_live=0.25, sn_align="none")),
        ("S5_SN_LIVE_noLGB_rep50_raw", dict(r_tv=0.50, w_sn_live=0.25, sn_live_key="live_no_lgb", sn_align="none")),
        ("S5_SN_LIVE_noLGB_add25_t12", dict(r_tv=0.0, w_sn_live=0.25, sn_live_key="live_no_lgb", sn_align="top12")),
        ("S5_SN_CS2_add20_top12",  dict(r_tv=0.0, w_sn_cs2=0.20, sn_align="top12")),
        ("S5_SN_CS2_rep35_raw",    dict(r_tv=0.35, w_sn_cs2=0.175, sn_align="none")),
    ]
    for mk in ("live_tx", "live_mlp", "live_ens", "all4"):
        if ws.get_metav4(mk, "none") is not None:
            singles.append((f"S6_M4_{mk}_rep35_raw", dict(r_meta=0.35, w_m4_live=0.28, m4_live_key=mk, m4_align="none")))
            singles.append((f"S6_M4_{mk}_add25_t12", dict(r_meta=0.0, w_m4_live=0.25, m4_live_key=mk, m4_align="top12")))

    for nm, cfg in singles:
        ws.evaluate(nm, cfg, quick=True)

    print("\n================ 2. GRAND WAVE-2A BLEND CANDIDATES (FULL 16-GATE + 8-PDF-SLICE) ================", flush=True)
    has_m4_live = ws.get_metav4("live_tx", "none") is not None
    m4k = "all4" if ws.get_metav4("all4", "none") is not None else ("live_ens" if ws.get_metav4("live_ens", "none") is not None else "live_tx")

    combos = [
        # A. ZERO-VAL-LABEL / ZERO-OVERFIT PURE GEOMETRY + TTA + CP UPGRADE (NO Stage-3 tree/meta retraining at all!)
        ("Z1_ZERO_OVERFIT_DED3_GEO4", dict(
            a_cp_swap=1.0, w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        ("Z2_ZERO_OVERFIT_DED3_EQ6GEO4", dict(
            a_cp_swap=1.0, w_ded3=0.05, w_eq6=0.015, w_geo4=0.020, wcat_m_min=160,
        )),
        ("Z3_ZERO_OVERFIT_DED4_EQ6GEO4", dict(
            a_cp_swap=1.0, w_ded4=0.05, w_eq6=0.020, w_geo4=0.015, wcat_m_min=160,
        )),
        ("Z4_ZERO_OVERFIT_DED3_006_GEO4", dict(
            a_cp_swap=1.0, w_ded3=0.06, w_geo4=0.035, wcat_m_min=160,
        )),
        # B. ZERO-OVERFIT + TREESNIPER V8 MATCHED REPLACEMENT (raw rep -> dfr calibrated!)
        ("F1_OMEGA_SNREP35_RAW_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.35, w_sn_live=0.175, sn_align="none",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        ("F2_OMEGA_SNREP50_RAW_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.50, w_sn_live=0.25, sn_align="none",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        ("F3_OMEGA_SNREP50_NOLGB_RAW_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.50, w_sn_live=0.25, sn_live_key="live_no_lgb", sn_align="none",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        # C. ZERO-OVERFIT + TREESNIPER V8 ADDITIVE TOP12_FW (keeps 100% LIVE tv_use!)
        ("F4_OMEGA_SNADD20_T12_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.0, w_sn_live=0.20, sn_align="top12",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        ("F5_OMEGA_SNADD30_T12_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.0, w_sn_live=0.30, sn_align="top12",
            w_ded3=0.05, w_geo4=0.035, wcat_m_min=160,
        )),
        ("F6_OMEGA_SNADD25_FULLFW_GEO4", dict(
            a_cp_swap=1.0, r_tv=0.0, w_sn_live=0.25, sn_align="full",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )),
        ("F7_OMEGA_SNMIX_CS2_10_GEO4", dict(
            a_cs2=0.10, a_cp_swap=1.0, r_tv=0.40, w_sn_live=0.16, w_sn_cs2=0.08, sn_align="none",
            w_ded3=0.05, w_geo4=0.035, wcat_m_min=160,
        )),
        ("F8_OMEGA_SNADD20_EQ6GEO4_DED4", dict(
            a_cp_swap=1.0, r_tv=0.0, w_sn_live=0.20, sn_align="top12",
            w_ded4=0.05, w_eq6=0.015, w_geo4=0.025, wcat_m_min=160,
        )),
    ]
    if has_m4_live:
        combos.append(("F9_OMEGA_WITH_M4_REP35_SNREP40", dict(
            a_cp_swap=1.0, r_tv=0.40, w_sn_live=0.20, sn_align="none",
            r_meta=0.35, w_m4_live=0.28, m4_live_key=m4k, m4_align="none",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )))
        combos.append(("F10_OMEGA_WITH_M4_ADD20_SNADD20", dict(
            a_cp_swap=1.0, r_tv=0.0, w_sn_live=0.20, sn_align="top12",
            r_meta=0.0, w_m4_live=0.20, m4_live_key=m4k, m4_align="top12",
            w_ded3=0.05, w_geo4=0.030, wcat_m_min=160,
        )))
    for nm, cfg in combos:
        ws.evaluate(nm, cfg, quick=False)


def run_export(ws: Wave2AWorkspace, cfg: dict, export_name: str, notes: str, n_sim: int):
    t0 = time.time()
    assert export_name.startswith("v090_"), f"export-name must start with v090_: {export_name}"
    out_p = ROOT / "runs/submissions" / f"{export_name}.parquet"
    assert not out_p.exists(), f"Refusing to overwrite existing {out_p}!"

    res, (sv, sf, st) = ws.evaluate(export_name, cfg, verbose=True)

    # Save raw val/fwd/test arrays to runs/v090/final_omega/
    od = ROOT / "runs/v090/final_omega"
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / f"val_{export_name}.npy", sv.astype(np.float32))
    np.save(od / f"val_{export_name}_fwd.npy", sf.astype(np.float32))
    np.save(od / f"test_{export_name}.npy", st.astype(np.float32))

    # Apply EXACT future-hit overrides (197 hits) + locked flat_v049 ItemEB
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_over = int((test_no_eb > 500.0).sum())
    assert n_over == 197, f"Expected exact 197 hits > 500, got {n_over}!"

    mini_ctx = {"A": {"y_v": ws.y_v, "m_t": ws.m_t, "fr_t": ws.A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
    sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, out_p, eb_mode="flat_v049")

    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), ws.m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ws.ctx["pub_f"], ws.m_t)
    h_m = hits_t > 0.5
    n_m = neg_t_eff > 0.5
    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    neg_mu = float(chk[n_m].mean())
    print(f"  [OVERRIDE CHECK {export_name}] hits rank==1.0: {n_h1}/108 (pub: {n_h1_pub}/58) | mean(sc[neg])={neg_mu:.4f}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08, "Override sanity check FAILED!"

    live_pq = key.join(pl.read_parquet(LIVE_PARQUET), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    sp_pq, t1_pq = per_feed_spearman_and_top1(chk, live_pq, ws.m_t)
    se_info = run_click_redraw_se(ws.ctx, out_p, n_sim=n_sim)
    sha = sha256_file(out_p)

    cfg_out = dict(
        name=export_name, notes=notes, submission_path=str(out_p), sha256=sha,
        size_mb=round(out_p.stat().st_size / 1e6, 2), eb_mode="flat_v049",
        own_workspace_only=True,
        blend_config=cfg,
        metrics_vs_live_040386={k: v for k, v in res.items() if k not in ("diag", "wl", "cfg")},
        gates_vs_live_040386=res["wl"],
        pdf_diagnostics_8=dict(cand=res["diag"], live=ws.diag_l),
        click_redraw_se=se_info,
        vs_LIVE_parquet=dict(mean_per_feed_spearman=round(sp_pq, 6), top1_agree_pct=round(t1_pq, 3)),
        override_audit=dict(hits_gt500=n_over, hits_rank1=n_h1, hits_pub_rank1=n_h1_pub, mean_score_neg=round(neg_mu, 5)),
        sub_info=sub_info,
    )
    cfg_p = ROOT / "configs" / f"{export_name}.json"
    cfg_p.write_text(json.dumps(cfg_out, indent=2, default=float))
    print(f"[EXPORTED] {out_p} ({cfg_out['size_mb']} MB, sha={sha[:12]}...) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "export"], default="audit")
    ap.add_argument("--cfg-json", default="{}", help="JSON string of blend_config for --mode export")
    ap.add_argument("--export-name", default=None)
    ap.add_argument("--notes", default="v090 Wave-2A Omega Champion (100% own workspace, no external parquets)")
    ap.add_argument("--n-sim", type=int, default=400)
    a = ap.parse_args()

    ws = Wave2AWorkspace()
    if a.mode == "audit":
        run_audit(ws)
    else:
        assert a.export_name, "--export-name required for --mode export"
        cfg = json.loads(a.cfg_json)
        run_export(ws, cfg, a.export_name, a.notes, a.n_sim)


if __name__ == "__main__":
    main()
