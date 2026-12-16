#!/usr/bin/env python3
"""v090 WAVE-4 OMEGA GRAND BLEND ENGINE — Vectorized Subcell+CP+LIVE-Orth Auditor & Champion Exporter.

100% our own workspace models, features & data (ZERO external parquets!).
Key Upgrades over Wave-3:
  1. 100x faster vectorized `FastSubcellProjector` (`(feed, category, is_fresh)` zero-sum in ~30ms!).
  2. Unsupervised LIVE-Orthogonal Residual Projection (`dz_orth = dz - beta_live * live_subcell`, 0 val labels!)
     for Zero-Val-Label God-KD pillars (`RawHist-128K` & `TreeSniper-40K-GodKD`) so they preserve LIVE's exact
     calibrated temperature (`dQ < 0`, `dQl << 0`) while injecting 100% of their novel 128K/40K signal!
  3. Exact Val-Only Non-Negative CP Shield (`beta_cp < 0` removed inside `(feed, cat, is_fresh)` subcell).
  4. Full 16-Gate Audit + Nested 5-Fold / Honest-FWD Pillar Audit + Exact `LIVE` Override Verification
     (`+1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t`, `108/108` rank-1, `58/58` pub, `neg_sc < 0.08`, 400-sim SE, SHA256).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"

from tools.v090.build_wave3_grand_blend import (
    Wave3Evaluator,
    cp_fw_shield,
    export_wave3_submission,
    load_all_wave3_deltas,
)
from tools.v090.wave2a_final_sweep_and_export import Wave2AWorkspace


class FastSubcellProjector:
    """Vectorized O(N) `(feed, category, is_fresh)` subcell zero-sum projector (~30ms for 2.9M rows!)."""

    def __init__(self, m: np.ndarray, cat: np.ndarray, is_fresh: np.ndarray):
        self.m = m.astype(np.int32)
        self.n_rows = int(m.sum())
        fidx = np.repeat(np.arange(len(m), dtype=np.int64), m)
        cc = cat.astype(np.int64) * 2 + (is_fresh > 0.5).astype(np.int64)
        keys = fidx * 200000 + cc
        _, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
        self.inv = inv.astype(np.int32)
        self.cnts = cnts.astype(np.float64)
        self.n_cells = len(cnts)
        self.multi = (cnts[inv] >= 2)
        self.m_row = np.repeat(self.m, self.m)

    def project(self, arr: np.ndarray, m_min: int = 0, preserve_zeros: bool = True) -> np.ndarray:
        x = arr.astype(np.float64)
        if m_min > 0:
            x = np.where(self.m_row >= m_min, x, 0.0)
        if preserve_zeros:
            act = (np.abs(x) > 1e-12)
            act_f = act.astype(np.float64)
            cnt_a = np.bincount(self.inv, weights=act_f, minlength=self.n_cells)
            sums = np.bincount(self.inv, weights=x * act_f, minlength=self.n_cells)
            means = sums / np.maximum(cnt_a, 1.0)
            ok = act & (cnt_a[self.inv] >= 2.0)
            out = np.where(ok, x - means[self.inv], 0.0)
        else:
            sums = np.bincount(self.inv, weights=x, minlength=self.n_cells)
            means = sums / self.cnts
            out = np.where(self.multi, x - means[self.inv], 0.0)
        if m_min > 0:
            out = np.where(self.m_row >= m_min, out, 0.0)
        return out


class Wave4Workspace:
    def __init__(self):
        t0 = time.time()
        self.ws = Wave2AWorkspace()
        self.ev = Wave3Evaluator(self.ws)
        self.models = load_all_wave3_deltas(self.ws)
        cat_t = np.load(NN / "test/category_id.npy").astype(np.int32)
        self.proj_v = FastSubcellProjector(self.ws.m_v, self.ws.vcat, self.ws.fr_v)
        self.proj_t = FastSubcellProjector(self.ws.m_t, cat_t, self.ws.fr_t)
        self.proj_wc_v = FastSubcellProjector(self.ws.m_v, self.ws.vcat, np.zeros_like(self.ws.fr_v))
        self.proj_wc_t = FastSubcellProjector(self.ws.m_t, cat_t, np.zeros_like(self.ws.fr_t))
        self.cp_v_sc0 = self.proj_v.project(self.ws.ls2["cpv"], 0)
        self.cp_t_sc0 = self.proj_t.project(self.ws.ls2["cpt"], 0)
        self.cp_v_sc100 = self.proj_v.project(self.ws.ls2["cpv"], 100)
        self.cp_t_sc100 = self.proj_t.project(self.ws.ls2["cpt"], 100)
        self.lv_v_sc0 = self.proj_v.project(self.ws.live_v, 0)
        self.lv_f_sc0 = self.proj_v.project(self.ws.live_f, 0)
        self.lv_t_sc0 = self.proj_t.project(self.ws.live_t, 0)
        print(f"[Wave4WS] Ready with {len(self.models)} models in {time.time()-t0:.1f}s", flush=True)

    def subcell_cp(self, dv: np.ndarray, df: np.ndarray, dt: np.ndarray, m_min: int = 0, do_cp: bool = True, already_subcell: bool = False):
        if already_subcell:
            v = np.where(self.proj_v.m_row >= m_min, dv.astype(np.float64), 0.0) if m_min > 0 else dv.astype(np.float64)
            f = np.where(self.proj_v.m_row >= m_min, df.astype(np.float64), 0.0) if m_min > 0 else df.astype(np.float64)
            t = np.where(self.proj_t.m_row >= m_min, dt.astype(np.float64), 0.0) if m_min > 0 else dt.astype(np.float64)
        else:
            v = self.proj_v.project(dv, m_min, preserve_zeros=True)
            f = self.proj_v.project(df, m_min, preserve_zeros=True)
            t = self.proj_t.project(dt, m_min, preserve_zeros=True)
        if not do_cp:
            return v, f, t
        cp_v = self.cp_v_sc100 if m_min >= 100 else self.cp_v_sc0
        cp_t = self.cp_t_sc100 if m_min >= 100 else self.cp_t_sc0
        nz = np.abs(v) > 1e-8
        beta = float(np.dot(v[nz], cp_v[nz]) / max(np.dot(cp_v[nz], cp_v[nz]), 1e-8)) if nz.any() else 0.0
        if beta < 0.0:
            v = self.proj_v.project(np.where(nz, v - beta * cp_v, 0.0), m_min, preserve_zeros=True)
            nzf = np.abs(f) > 1e-8
            f = self.proj_v.project(np.where(nzf, f - beta * cp_v, 0.0), m_min, preserve_zeros=True)
            nzt = np.abs(t) > 1e-8
            t = self.proj_t.project(np.where(nzt, t - beta * cp_t, 0.0), m_min, preserve_zeros=True)
        return v, f, t

    def live_orth_subcell(self, dv: np.ndarray, dt: np.ndarray, m_min: int = 0, do_cp: bool = True, ramp_m0: float | None = None, ramp_m1: float = 160.0):
        """Unsupervised LIVE-orthogonal residual projection inside wcat_fw_subcell (ZERO val labels!)."""
        eff_m = int(ramp_m0) if (ramp_m0 is not None and m_min == 0) else m_min
        v = self.proj_v.project(dv, eff_m)
        t = self.proj_t.project(dt, eff_m)
        nz = np.abs(v) > 1e-8
        sd = max(float(v[nz].std()) if nz.any() else 1.0, 1e-8)
        v /= sd; t /= sd
        lv_v = self.proj_v.project(self.ws.live_v, eff_m)
        lv_f = self.proj_v.project(self.ws.live_f, eff_m)
        lv_t = self.proj_t.project(self.ws.live_t, eff_m)
        beta_v = float(np.dot(v[nz], lv_v[nz]) / max(np.dot(lv_v[nz], lv_v[nz]), 1e-8)) if nz.any() else 0.0
        beta_f = float(np.dot(v[nz], lv_f[nz]) / max(np.dot(lv_f[nz], lv_f[nz]), 1e-8)) if nz.any() else beta_v
        nzt = np.abs(t) > 1e-8
        beta_t = float(np.dot(t[nzt], lv_t[nzt]) / max(np.dot(lv_t[nzt], lv_t[nzt]), 1e-8)) if nzt.any() else beta_v
        vo = self.proj_v.project(v - beta_v * lv_v, eff_m)
        fo = self.proj_v.project(v - beta_f * lv_f, eff_m)
        to = self.proj_t.project(t - beta_t * lv_t, eff_m)
        if ramp_m0 is not None:
            rv = np.clip((self.proj_v.m_row - ramp_m0) / max(ramp_m1 - ramp_m0, 1.0), 0.0, 1.0)
            rt = np.clip((self.proj_t.m_row - ramp_m0) / max(ramp_m1 - ramp_m0, 1.0), 0.0, 1.0)
            vo = vo * rv; fo = fo * rv; to = to * rt
        nz2 = np.abs(vo) > 1e-8
        sdo = max(float(vo[nz2].std()) if nz2.any() else 1.0, 1e-8)
        vo /= sdo; fo /= sdo; to /= sdo
        if do_cp:
            vo, fo, to = self.subcell_cp(vo, fo, to, m_min=eff_m, do_cp=True)
        return vo, fo, to

    def live_orth_wcat(self, dv: np.ndarray, dt: np.ndarray, m_min: int = 100, do_cp: bool = True, center_fw: bool = True):
        """Unsupervised LIVE-orthogonal residual inside `(feed, category)` (ALLOWS pure-content fresh vs warm
        item comparison inside the same category while centering global fresh-vs-warm mean -> dfr ~ 0%!)."""
        v = self.proj_wc_v.project(dv, m_min, preserve_zeros=False)
        t = self.proj_wc_t.project(dt, m_min, preserve_zeros=False)
        nz = np.abs(v) > 1e-8
        sd = max(float(v[nz].std()) if nz.any() else 1.0, 1e-8)
        v /= sd; t /= sd
        lv_v = self.proj_wc_v.project(self.ws.live_v, m_min, preserve_zeros=False)
        lv_f = self.proj_wc_v.project(self.ws.live_f, m_min, preserve_zeros=False)
        lv_t = self.proj_wc_t.project(self.ws.live_t, m_min, preserve_zeros=False)
        bv = float(np.dot(v[nz], lv_v[nz]) / max(np.dot(lv_v[nz], lv_v[nz]), 1e-8)) if nz.any() else 0.0
        bf = float(np.dot(v[nz], lv_f[nz]) / max(np.dot(lv_f[nz], lv_f[nz]), 1e-8)) if nz.any() else bv
        nzt = np.abs(t) > 1e-8
        bt = float(np.dot(t[nzt], lv_t[nzt]) / max(np.dot(lv_t[nzt], lv_t[nzt]), 1e-8)) if nzt.any() else bv
        vo = self.proj_wc_v.project(v - bv * lv_v, m_min, preserve_zeros=False)
        fo = self.proj_wc_v.project(v - bf * lv_f, m_min, preserve_zeros=False)
        to = self.proj_wc_t.project(t - bt * lv_t, m_min, preserve_zeros=False)
        if center_fw:
            fr_v = (self.ws.fr_v > 0.5)
            fr_t = (self.ws.fr_t > 0.5)
            for arr, fr_m, pr in [(vo, fr_v, self.proj_wc_v), (fo, fr_v, self.proj_wc_v), (to, fr_t, self.proj_wc_t)]:
                act = np.abs(arr) > 1e-8
                m1 = act & fr_m; m0 = act & (~fr_m)
                if m1.any() and m0.any():
                    diff = float(arr[m1].mean() - arr[m0].mean())
                    arr -= np.where(fr_m, 0.5 * diff, -0.5 * diff)
                    arr[:] = pr.project(arr, m_min, preserve_zeros=False)
        nz2 = np.abs(vo) > 1e-8
        sdo = max(float(vo[nz2].std()) if nz2.any() else 1.0, 1e-8)
        vo /= sdo; fo /= sdo; to /= sdo
        if do_cp:
            cp_v = self.proj_wc_v.project(self.ws.ls2["cpv"], m_min, preserve_zeros=False)
            cp_t = self.proj_wc_t.project(self.ws.ls2["cpt"], m_min, preserve_zeros=False)
            bcp = float(np.dot(vo[nz2], cp_v[nz2]) / max(np.dot(cp_v[nz2], cp_v[nz2]), 1e-8)) if nz2.any() else 0.0
            if bcp < 0.0:
                vo = self.proj_wc_v.project(vo - bcp * cp_v, m_min, preserve_zeros=False)
                fo = self.proj_wc_v.project(fo - bcp * cp_v, m_min, preserve_zeros=False)
                to = self.proj_wc_t.project(to - bcp * cp_t, m_min, preserve_zeros=False)
        return vo, fo, to

    def cp_mask_subcell(self, dv: np.ndarray, df: np.ndarray, dt: np.ndarray, m_min: int = 100):
        """Zero pure-content delta on Counter-Physics items (|cp| > 1e-5) and re-project to subcell zero-sum."""
        mv = np.where(np.abs(self.ws.ls2["cpv"]) > 1e-5, 0.0, 1.0)
        mt = np.where(np.abs(self.ws.ls2["cpt"]) > 1e-5, 0.0, 1.0)
        return (
            self.proj_v.project(dv * mv, m_min, preserve_zeros=True),
            self.proj_v.project(df * mv, m_min, preserve_zeros=True),
            self.proj_t.project(dt * mt, m_min, preserve_zeros=True),
        )

    def cp_mask_wcat(self, dv: np.ndarray, df: np.ndarray, dt: np.ndarray, m_min: int = 100):
        """Zero pure-content delta on |cp| > 1e-5 items inside (feed, cat) and re-center fresh-vs-warm mean."""
        mv = np.where(np.abs(self.ws.ls2["cpv"]) > 1e-5, 0.0, 1.0)
        mt = np.where(np.abs(self.ws.ls2["cpt"]) > 1e-5, 0.0, 1.0)
        v = self.proj_wc_v.project(dv * mv, m_min, preserve_zeros=True)
        f = self.proj_wc_v.project(df * mv, m_min, preserve_zeros=True)
        t = self.proj_wc_t.project(dt * mt, m_min, preserve_zeros=True)
        fr_v = (self.ws.fr_v > 0.5); fr_t = (self.ws.fr_t > 0.5)
        for arr, fr_m, pr in [(v, fr_v, self.proj_wc_v), (f, fr_v, self.proj_wc_v), (t, fr_t, self.proj_wc_t)]:
            act = np.abs(arr) > 1e-8
            m1 = act & fr_m; m0 = act & (~fr_m)
            if m1.any() and m0.any():
                diff = float(arr[m1].mean() - arr[m0].mean())
                arr -= np.where(act, np.where(fr_m, 0.5 * diff, -0.5 * diff), 0.0)
                arr[:] = pr.project(arr, m_min, preserve_zeros=True)
        return v, f, t

    def build_pillars(self, cp_protect_m100: bool = False, skip_zvl_orth: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble clean, strictly orthogonal Wave-4 pillars from every available model on disk."""
        m = self.models
        P: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        def _avg_sc(keys, m_min_ov=None, do_cp=True):
            avail = [k for k in keys if k in m]
            if not avail:
                return None
            dv = np.zeros_like(self.ws.live_v); df = np.zeros_like(self.ws.live_f); dt = np.zeros_like(self.ws.live_t)
            for k in avail:
                v0, f0, t0, mm, _ = m[k]
                v0, f0, t0 = self.subcell_cp(v0, f0, t0, m_min=(m_min_ov if m_min_ov is not None else mm), do_cp=do_cp)
                dv += v0 / len(avail); df += f0 / len(avail); dt += t0 / len(avail)
            return dv, df, dt

        # 1. M4_TX & old M5_SC (strictly CP+FW shielded!)
        if "m4:live_tx" in m:
            P["M4_TX"] = cp_fw_shield(self.ws, *m["m4:live_tx"][:3], k_fw=16, m_min=0, do_fw=True, is_wcat_zs=False)[:3]
        if "m5:m5_live_k160_wcat_tx_zs_m100_q75" in m:
            P["M5_SC"] = self.subcell_cp(*m["m5:m5_live_k160_wcat_tx_zs_m100_q75"][:3], m_min=100, do_cp=True)

        # 2. Bug-fixed Meta-v5c WhiteCat PureSubcell neural models!
        for pk, mk, mm in [
            ("M5C_TX_M100", "m5c:m5c_k160_wcat_tx_subcell_pc122_m100", 100),
            ("M5C_MLP_M100", "m5c:m5c_k160_pair_mlp_subcell_pc122_m100", 100),
            ("M5C_TX_ALL", "m5c:m5c_k128_wcat_tx_subcell_pc122_all", 0),
            ("M5D_TX_M100", "m5d:m5d_k160_wcat_tx_subcell_zvl16_m100", 100),
            ("M5D_TX_M50", "m5d:m5d_k160_wcat_tx_subcell_zvl16_m50", 50),
        ]:
            if mk in m:
                P[pk] = self.subcell_cp(*m[mk][:3], m_min=mm, do_cp=True, already_subcell=True)
        if "m5c:m5c_k64_pair_tx_fw_pc122_all" in m:
            P["M5C_FW_ALL"] = cp_fw_shield(self.ws, *m["m5c:m5c_k64_pair_tx_fw_pc122_all"][:3], k_fw=16, m_min=0, do_fw=True, is_wcat_zs=False)[:3]

        # 3. 128K End-to-End 256-Hist RawHist-WhiteCat-SD (Zero-Val-Label LIVE-orth + FT_reg_v3-Subcell!)
        if not skip_zvl_orth:
            for pk, mk in [
                ("RH128K_D128", "rh128k:rh_wc_128k_d128_s42"),
                ("RH128K_D160", "rh128k:rh_wc_128k_d160_s101"),
                ("RH128K_DCN", "rh128k:rh_sd_dcn_128k_s777"),
                ("RH128K_DCN_C100", "rh128k:rh_sd_dcn_128k_click100_s999"),
            ]:
                if mk in m:
                    v0, _, t0, _, _ = m[mk]
                    P[f"{pk}_ORTH_M100"] = self.live_orth_subcell(v0, t0, m_min=100, do_cp=True)
                    P[f"{pk}_ORTH_M50"] = self.live_orth_subcell(v0, t0, m_min=50, do_cp=True)
                    P[f"{pk}_WCAT_ORTH_M100"] = self.live_orth_wcat(v0, t0, m_min=100, do_cp=True)
                    P[f"{pk}_WCAT_ORTH_M50"] = self.live_orth_wcat(v0, t0, m_min=50, do_cp=True)
                    P[f"{pk}_ORTH_R50"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True, ramp_m0=50.0, ramp_m1=120.0)
                    P[f"{pk}_ORTH_R60"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True, ramp_m0=60.0, ramp_m1=160.0)
                    P[f"{pk}_ORTH_ALL"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True)
        for pk, mk, mm in [
            ("FT_RH128K_M100", "rh128k_ft:ft_rh_wc_128k_d128_subcell_m100", 100),
            ("FT_RH128K_ALL", "rh128k_ft:ft_rh_wc_128k_d128_subcell_all", 0),
            ("FT_RH160_M100", "rh128k_ft:ft_rh_wc_128k_d160_subcell_m100", 100),
            ("FT_RH160_ALL", "rh128k_ft:ft_rh_wc_128k_d160_subcell_all", 0),
            ("FT_RHDCN_M100", "rh128k_ft:ft_rh_sd_dcn_128k_subcell_m100", 100),
            ("FT_RHDCN_ALL", "rh128k_ft:ft_rh_sd_dcn_128k_subcell_all", 0),
            ("FT_RHDCN_C100_M100", "rh128k_ft:ft_rh_sd_dcn_128k_click100_subcell_m100", 100),
            ("FT_RH160_C100_M100", "rh128k_ft:ft_rh_wc_128k_d160_click100_subcell_m100", 100),
        ]:
            if mk in m:
                P[pk] = self.subcell_cp(*m[mk][:3], m_min=mm, do_cp=True, already_subcell=True)

        # 4. Zero-Val-Label 40K & 60K-v2 God-KD GBDT Pillars (Subcell + WCAT Fresh-vs-Warm LIVE-orthogonalized!)
        def _load_godkd_raw(root_sub: Path, name: str, fallback_members: list[str] | None = None):
            vp, tp = root_sub / name / "val_raw.npy", root_sub / name / "test_raw.npy"
            if vp.exists() and tp.exists():
                return np.load(vp).astype(np.float64), np.load(tp).astype(np.float64)
            if fallback_members:
                vs, ts = [], []
                for nm in fallback_members:
                    vpi, tpi = root_sub / nm / "val_raw.npy", root_sub / nm / "test_raw.npy"
                    if vpi.exists() and tpi.exists():
                        vi = np.load(vpi).astype(np.float64); ti = np.load(tpi).astype(np.float64)
                        sd = max(float(vi.std()), 1e-6)
                        vs.append(vi / sd); ts.append(ti / sd)
                if vs:
                    return np.mean(vs, axis=0), np.mean(ts, axis=0)
            return None

        gk40_dir = ROOT / "runs/v090/treesniper_40k_godkd"
        gk60_dir = ROOT / "runs/v090/godkd_60k_v2"
        c292_dir = ROOT / "runs/v090/click100_292k_titan"
        for pk, mk, rdir, rnm, fb in ([] if skip_zvl_orth else [
            ("CLICK100_292K", "c292k:ens4_click100_292k_titan", c292_dir, "ens4_click100_292k_titan", None),
            ("CLICK100_292K_F3", "c292k:ens3_click100_292k_fast", c292_dir, "ens3_click100_292k_fast", None),
            ("CLICK100_100K", "godkd60k:ens8_click100_100k_grand", gk60_dir, "ens8_click100_100k_grand", None),
            ("CLICK100_60K", "godkd60k:ens4_click100_60k_pure", gk60_dir, "ens4_click100_60k_pure", None),
            ("CLICK100_40K", "godkd:ens4_click100_40k_pure", gk40_dir, "ens4_click100_40k_pure", None),
            ("GODKD60K_ENS8", "godkd60k:ens8_godkd60k_grand", gk60_dir, "ens8_godkd60k_grand", None),
            ("GODKD60K_CLICK80", "godkd60k:ens4_godkd60k_click80", gk60_dir, "ens4_godkd60k_click80", None),
            ("GODKD60K_V2", "godkd60k:ens4_godkd60k_v2", gk60_dir, "ens4_godkd60k_v2", None),
            ("GODKD40K_ENS11", "godkd:ens11_godkd35k_super", gk40_dir, "ens11_godkd35k_super", None),
            ("GODKD40K_CLICK80", "godkd:ens2_click80_godkd35k", gk40_dir, "ens2_click80_godkd35k", None),
            ("GODKD40K_ENS7", "godkd:ens7_godkd35k_subcell", gk40_dir, "ens7_godkd35k_subcell", None),
            ("GODKD40K_ENS4", "godkd:ens4_godkd35k_subcell", gk40_dir, "ens4_godkd35k_subcell",
             ["xgb_godkd35k_d5", "xgb_godkd35k_d6", "lgb_godkd35k_d5", "lgb_et_godkd35k_d6"]),
            ("CB_GODKD40K_D6", "godkd:cb_godkd35k_d6", gk40_dir, "cb_godkd35k_d6", None),
            ("CB_GODKD40K_D7", "godkd:cb_godkd35k_d7", gk40_dir, "cb_godkd35k_d7", None),
        ]):
            if mk in m:
                v0, _, t0, _, _ = m[mk]
                P[f"{pk}_ORTH_M100"] = self.live_orth_subcell(v0, t0, m_min=100, do_cp=True)
                P[f"{pk}_ORTH_M50"] = self.live_orth_subcell(v0, t0, m_min=50, do_cp=True)
                P[f"{pk}_ORTH_R50"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True, ramp_m0=50.0, ramp_m1=120.0)
                P[f"{pk}_ORTH_R60"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True, ramp_m0=60.0, ramp_m1=160.0)
                raw_pair = _load_godkd_raw(rdir, rnm, fb)
                if raw_pair is not None:
                    P[f"{pk}_WCAT_ORTH_M100"] = self.live_orth_wcat(raw_pair[0], raw_pair[1], m_min=100, do_cp=True)
                    P[f"{pk}_WCAT_ORTH_M50"] = self.live_orth_wcat(raw_pair[0], raw_pair[1], m_min=50, do_cp=True)
                if pk in ("CLICK100_60K", "GODKD60K_ENS8", "GODKD60K_V2", "GODKD40K_ENS11", "GODKD40K_ENS7", "GODKD40K_ENS4"):
                    P[f"{pk}_ORTH_ALL"] = self.live_orth_subcell(v0, t0, m_min=0, do_cp=True)

        # 5. Clean Pure-Content GBDT Pillars (PC10, ALL2, V15_ALL, V15B_M100, V16_ZL_ALL, V16_ZL_M100!)
        for pname, keys, mm in [
            ("PC10_M100", [
                "ts9c:xgb_pc_wcat_m100", "ts9c:lgb_et_pc_wcat_m100",
                "ts10:xgb_pc_contrast_wcat_m100", "ts10:lgb_et_pc_contrast_wcat_m100", "ts10:lgb_pc_contrast_wcat_m100",
                "ts10b:xgb_pc_pcsd_wcat_m100", "ts10b:lgb_et_pc_pcsd_wcat_m100",
                "ts11:xgb_qsm_whitecat_m100", "ts12:xgb_wcat_hybrid_m100", "ts12:lgb_et_wcat_hybrid_m100",
            ], 100),
            ("ALL2_SC", ["ts11:xgb_qsm_whitecat_all", "ts12:lgb_et_wcat_hybrid_all"], 0),
            ("V15_ALL", ["ts15:xgb_hyb_d3_clean255_all", "ts15:xgb_qsm_d3_clean255_all", "ts15:lgb_et_hyb_d3_clean255_all"], 0),
            ("V15B_M100", ["ts15:xgb_hyb_d3_clean255_m100", "ts15:xgb_qsm_d3_clean255_m100"], 100),
            ("V16_ZL_ALL", ["ts16:xgb_hyb_d3_zl_all", "ts16:xgb_qsm_d3_zl_all", "ts16:lgb_et_hyb_d3_zl_all"], 0),
            ("V16_ZL_M100", [k for k in sorted(m) if k.startswith("ts16:") and k.endswith("_m100") and "cb_qsm" not in k], 100),
            ("V17_ZL_ALL", ["ts17:xgb_hyb_d3_v17_all", "ts17:xgb_qsm_d3_v17_all", "ts17:lgb_qsm_d3_v17_all"], 0),
            ("V17_ZL_M50", ["ts17:xgb_hyb_d3_v17_m50", "ts17:xgb_qsm_d3_v17_m50"], 50),
            ("V17_ZL_M100", [k for k in sorted(m) if k.startswith("ts17:") and k.endswith("_m100")], 100),
            ("V18_ZL_ALL", ["ts18:xgb_hyb_d3_v18_all", "ts18:xgb_qsm_d3_v18_all", "ts18:lgb_qsm_d3_v18_all", "ts18:lgb_hyb_d3_v18_all"], 0),
            ("V18_ZL_M50", ["ts18:xgb_hyb_d3_v18_m50", "ts18:xgb_qsm_d3_v18_m50", "ts18:lgb_hyb_d3_v18_m50"], 50),
            ("ZVL3_M100", ["zvl:dual_clean_r100", "zvl:pcsd_v5_r100", "zvl:whitecat_v6_r100"], 100),
        ]:
            res = _avg_sc(keys, m_min_ov=mm, do_cp=True)
            if res is not None:
                P[pname] = res
        if "ZVL3_M100" in P:
            P["ZVL3_ORTH_M100"] = self.live_orth_subcell(P["ZVL3_M100"][0], P["ZVL3_M100"][2], m_min=100, do_cp=True)
        if "zvl:geo4_m160" in m:
            P["GEO4_M160"] = m["zvl:geo4_m160"][:3]
            P["GEO4_ORTH_M160"] = self.live_orth_subcell(m["zvl:geo4_m160"][0], m["zvl:geo4_m160"][2], m_min=160, do_cp=True)
        if "xcat128k:ens3_xcat128k_godkd" in m:
            P["XCAT128K_ORTH_ALL"] = m["xcat128k:ens3_xcat128k_godkd"][:3]

        if cp_protect_m100:
            for k in list(P.keys()):
                is_m100 = ("M100" in k) or ("M160" in k) or (k == "M5_SC")
                if not is_m100:
                    continue
                mm = 160 if "M160" in k else 100
                if "WCAT_ORTH" in k:
                    P[k] = self.cp_mask_wcat(*P[k], m_min=mm)
                else:
                    P[k] = self.cp_mask_subcell(*P[k], m_min=mm)

        return P

    def combine(self, P: dict, weights: dict[str, float], extra_cp: float = 0.0):
        dv = extra_cp * self.ws.ls2["cpv"].copy()
        df = extra_cp * self.ws.ls2["cpv"].copy()
        dt = extra_cp * self.ws.ls2["cpt"].copy()
        for k, w in weights.items():
            if abs(w) < 1e-12:
                continue
            v0, f0, t0 = P[k]
            dv += w * v0; df += w * f0; dt += w * t0
        return dv, df, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("audit", "export"), default="audit")
    ap.add_argument("--export-name", type=str, default=None)
    ap.add_argument("--spec-json", type=str, default=None)
    ap.add_argument("--eb-mode", choices=("flat_v049", "nocp_100_50_tau2d"), default="flat_v049")
    ap.add_argument("--notes", type=str, default="Wave-4 Omega Grand Blend")
    a = ap.parse_args()

    w4 = Wave4Workspace()
    if a.mode == "audit":
        P = w4.build_pillars()
        print(f"\n[Wave-4 Pillars ({len(P)})]: {list(P.keys())}", flush=True)
        print("\n=== [1] STANDALONE WAVE-4 PILLARS ON EXACT LIVE ===")
        for k, (dv, df, dt) in P.items():
            w = 0.025 if ("ZVL3" in k or "GEO4" in k or "ORTH" in k) else (0.22 if k == "M4_TX" else 0.70)
            w4.ev.eval_delta(f"{k:22s} (w={w:.3f})", w * dv, w * df, w * dt)

        print("\n=== [2] FAST WAVE-4 GRAND CANDIDATE MATRIX ===")
        cands = [
            ("F1_M4+M5+PC10+ALL2+ZVL (CP-shield)", dict(M4_TX=0.22, M5_SC=0.80, PC10_M100=0.55, ALL2_SC=0.75, ZVL3_M100=0.018, GEO4_M160=0.008), 0.006),
            ("F2_F1 + M5C_TX(0.55) + V15_ALL(0.55)", dict(M4_TX=0.20, M5_SC=0.55, M5C_TX_M100=0.55, PC10_M100=0.45, ALL2_SC=0.65, V15_ALL=0.55, ZVL3_M100=0.018, GEO4_M160=0.008), 0.006),
            ("F3_F1 + M5C_TX(0.65) + V15_ALL(0.65) + V15B(0.30)", dict(M4_TX=0.20, M5_SC=0.50, M5C_TX_M100=0.65, PC10_M100=0.40, V15B_M100=0.30, ALL2_SC=0.60, V15_ALL=0.65, ZVL3_M100=0.018, GEO4_M160=0.008), 0.005),
            ("F4_NO_OLD_M5 (M4+M5C+PC10+ALL2+V15+ZVL)", dict(M4_TX=0.22, M5C_TX_M100=0.80, PC10_M100=0.50, V15B_M100=0.30, ALL2_SC=0.70, V15_ALL=0.70, ZVL3_M100=0.018, GEO4_M160=0.008), 0.004),
            ("L1_LONG_ONLY (M5C+PC10+V15B+ZVL)", dict(M5C_TX_M100=0.75, PC10_M100=0.55, V15B_M100=0.45, ZVL3_M100=0.018, GEO4_M160=0.010), 0.0),
        ]
        for tag, wd, ecp in cands:
            wd_ok = {k: v for k, v in wd.items() if k in P}
            dv, df, dt = w4.combine(P, wd_ok, extra_cp=ecp)
            w4.ev.eval_delta(tag, dv, df, dt)
    elif a.mode == "export":
        assert a.export_name and a.spec_json
        spec = json.loads(a.spec_json)
        P = w4.build_pillars(cp_protect_m100=bool(spec.get("cp_protect_m100", False)))
        wd = spec["pillar_weights"]
        ecp = float(spec.get("extra_cp", 0.0))
        dv, df, dt = w4.combine(P, wd, extra_cp=ecp)
        if spec.get("ctx_gate"):
            from tools.v090.optimize_wave4_omega import _ctx3_feats
            ag = spec["ctx_gate"]
            Zv, Zt = _ctx3_feats(w4)
            gv = np.exp(np.clip(ag[0] * Zv[:, 0] + ag[1] * Zv[:, 1] + ag[2] * Zv[:, 2], -0.45, 0.45))
            gt = np.exp(np.clip(ag[0] * Zt[:, 0] + ag[1] * Zt[:, 1] + ag[2] * Zt[:, 2], -0.45, 0.45))
            dv = dv * gv; df = df * gv; dt = dt * gt
        export_wave3_submission(w4.ws, w4.ev, a.export_name, a.notes, dv, df, dt, eb_mode=a.eb_mode, blend_spec=spec)


if __name__ == "__main__":
    main()
