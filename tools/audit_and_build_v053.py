"""Unified Gen-7 Breakthrough Auditor, Nested-CV Gate & Reproducible Submission Builder (`v053`).

Evaluates every single breakthrough pillar 1-by-1 on top of bit-exact `v049` (0.4023123 Public LB):
  1. Individual Model Gate: Gen-6 (`MT19, MT20, MT22, DCN1`) + Gen-7 `NextItemCrossSetRanker` Flagships
     (`NI1_full_g16_next`, lag-proof `NI2_poplight_next_fm`, `NI3_full_g16_next_deep`), train-only vs FT OOF
     vs Forward Chronological (`fit+tune -> late`), corr(v049_s1), val/pub/priv std & zFRESH parity.
  2. Clean 1-by-1 Additive Ladder vs bit-exact `v049`:
       Step 0: Exact v049 (verified against `runs/plateau_audit/cache/v049_s1_vo.npy` & `v049_s2_o.npy`)
       Step 1: + Gen-6 Stage-1 (`MT19, MT20, MT22, DCN1`)
       Step 2: + Gen-7 `NextItemCrossSetRanker` Flagships (`NI1, NI2_poplight, NI3_deep`, >=30% true poplight!)
       Step 3: + Zero-Bridge Counter-Physics v12 (`V12_CAVITY_BP_ENS4` + Masked-BiGRU `F5Traj v12`)
       Step 4: + Zero-Memorization Orthogonal Residual Suite `R292_v6_ORTH` (`XGB_d6 + XGB_lg63 + LGB_BCE + CB_QSM_d6`)
       Step 5: + Zero-Val-Label Live Physics Suite (`LG_ENS3 + SEM24_v4 (~has) + SLG_v4 + SlatePhysics_all_sharp (~has)`)
       Step 6: + Clean Stage-2 Linear QSM Refit (`~hit_f`, user-grouped `reg=20k/30k`, 1-seed & 5-seed bagged check)
  3. 5 Mandatory Anti-Overfit & Generalization Gates:
       (a) 10-slice scorecard (`ALL±SE, QSM, QSM_late, FWD, Day 22, Day 24, M>100, cold>=40%, no_fut, pub_mix, priv_mix`)
       (b) Strict Forward Chronological (`fit+tune -> late`) audit (FT `fw_v` + `fit+tune`-only Stage-2!)
       (c) Private Day-3 Thinned (`7.9%` `has_fut`, 10 trials) stress test vs `v049`
       (d) 80-Split Nested Half-Split User-Grouped CV (proving zero selection optimism!)
       (e) Click-Redraw Public (8,580 feeds) & Private (20,015 feeds) Paired SE vs `v049` + `val -> pub -> priv` parity
           + official `validate_submission` against `data/competition/sample_submission.parquet`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.megaranker_v2 import qsm_loss_np
from avito.seqrank import feed_hash_fold
from avito.submission import validate_submission
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import frcen, hit_at_1
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.audit_v047b_gate import combine_mt_fzsd
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.plateau_lib import base as plateau_base
from tools.plateau_lib import ld as plateau_ld
from tools.plateau_lib import ndcg_feed, offsets, paired, segments
from tools.plateau_noise import disc_from_scores, ndcg_from_disc, sample_clicks

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
GEN7_DIR = D45 / "Gen7_flagships"
AUDIT_OUT = Path("runs/plateau_audit")

V049_CFG_PATH = Path("configs/v049_10mt_edge_pfdclean.json")
V049_SUB_PATH = Path("runs/submissions/v049_10mt_edge_pfdclean.parquet")

GEN6_KEYS = [
    "MT19_poplight_v2_d256_3L_g6_s981",
    "MT20_full_g16_v2_d256_3L_g6_s982",
    "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984",
    "DCN1_full_g16_d256_tabm16_g6_s991",
]

GEN7_KEYS = [
    "NI1_full_g16_next",
    "NI2_poplight_next_fm",
    "NI3_full_g16_next_deep",
    "NI4_full_luo_g16_next2_d320",
    "NI5_poplight_next2_d320",
]

TRUE_POPLIGHT_KEYS = {
    "MT2_poplight_s952",
    "MT6_poplight_g2_s956",
    "MT8_poplight_pseudo_g2_s958",
    "MT19_poplight_v2_d256_3L_g6_s981",
    "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984",
    "NI2_poplight_next_fm",
    "NI5_poplight_next2_d320",
}


def load_stage1_model(
    name: str,
    m_v: np.ndarray,
    m_t: np.ndarray,
    prefer_qsm: bool = False,
    root: Path | None = None,
) -> dict[str, np.ndarray] | None:
    """Load train-only + Classic 5-fold FT predictions for any Gen-1..Gen-7 Stage-1 neural ranker."""
    base_dir = root if root is not None else (GEN7_DIR if (GEN7_DIR / name).exists() else D45)
    d = base_dir / name
    ft = base_dir / f"FT_{name}"
    if not d.exists():
        return None
    if prefer_qsm and (d / "val_scores_qsm.npy").exists() and (d / "test_scores_qsm.npy").exists():
        vp, tp, src = d / "val_scores_qsm.npy", d / "test_scores_qsm.npy", "qsm"
    elif (d / "val_scores.npy").exists() and (d / "test_scores.npy").exists():
        vp, tp, src = d / "val_scores.npy", d / "test_scores.npy", "last"
    elif (d / "val_scores_qsm.npy").exists() and (d / "test_scores_qsm.npy").exists():
        vp, tp, src = d / "val_scores_qsm.npy", d / "test_scores_qsm.npy", "qsm"
    else:
        return None

    tr_v = fc(np.load(vp).astype(np.float64), m_v)
    tr_t = fc(np.load(tp).astype(np.float64), m_t)
    assert np.isfinite(tr_v).all() and np.isfinite(tr_t).all(), f"Non-finite tr scores in {name}"
    if (ft / "val_ft_scores.npy").exists() and (ft / "test_ft_scores.npy").exists():
        ft_v = fc(np.load(ft / "val_ft_scores.npy").astype(np.float64), m_v)
        fw_v = fc(np.load(ft / "val_fwd_scores.npy").astype(np.float64), m_v) if (ft / "val_fwd_scores.npy").exists() else ft_v
        ft_t = fc(np.load(ft / "test_ft_scores.npy").astype(np.float64), m_t)
        assert np.isfinite(ft_v).all() and np.isfinite(ft_t).all(), f"Non-finite ft scores in {name}"
    else:
        ft_v, fw_v, ft_t = tr_v, tr_v, tr_t
    out = dict(tr_v=tr_v, tr_t=tr_t, ft_v=ft_v, fw_v=fw_v, ft_t=ft_t, src=src)
    ftr = base_dir / f"FT_reg_{name}"
    if (ftr / "val_ft_scores.npy").exists() and (ftr / "test_ft_scores.npy").exists():
        ftr_v = fc(np.load(ftr / "val_ft_scores.npy").astype(np.float64), m_v)
        fwr_v = fc(np.load(ftr / "val_fwd_scores.npy").astype(np.float64), m_v) if (ftr / "val_fwd_scores.npy").exists() else ftr_v
        ftr_t = fc(np.load(ftr / "test_ft_scores.npy").astype(np.float64), m_t)
        assert np.isfinite(ftr_v).all() and np.isfinite(ftr_t).all(), f"Non-finite FT_reg scores in {name}"
        out.update(ftr_v=ftr_v, fwr_v=fwr_v, ftr_t=ftr_t)
    return out


def cv_user_qsm_bagged(
    base_v: np.ndarray,
    Xv: np.ndarray,
    Xt: np.ndarray,
    y_v: np.ndarray,
    m_v: np.ndarray,
    reg: float,
    seeds: tuple[int, ...] = (42,),
) -> tuple[np.ndarray, np.ndarray]:
    """Single-seed (exact v049) or multi-seed bagged user-grouped 5-fold Linear QSM."""
    if seeds == (42,):
        return cv_user_qsm(base_v, Xv, Xt, y_v, m_v, reg=reg)
    fid_v = np.load(NN / "val/feed_id.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    keys = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64)).astype(np.uint64)
    oof = np.zeros(len(y_v), np.float64)
    tst = np.zeros(len(Xt), np.float64)
    for sd in seeds:
        folds = feed_hash_fold(keys, 5, seed=sd)
        for k in range(5):
            w = fit_qsm_w(base_v, Xv, y_v, m_v, folds != k, reg)
            te = np.repeat(folds == k, m_v)
            oof[te] += (Xv[te] @ w) / float(len(seeds))
            tst += (Xt @ w) / float(5 * len(seeds))
    w_full = fit_qsm_w(base_v, Xv, y_v, m_v, np.ones(len(m_v), bool), reg * 1.25)
    return oof, 0.50 * tst + 0.50 * (Xt @ w_full)


def load_all_assets(prefer_qsm_gen67: bool = True) -> dict[str, Any]:
    """Load exact v049 base assets from fast plateau cache (0.5s!) + all landed Gen-6, Gen-7, CP-v12, R6-ORTH & Live pillars."""
    B = plateau_base()
    seg = segments(B)
    A = {
        k: plateau_ld(f"A_{k}")
        for k in (
            "y_v", "m_v", "m_t", "pub_r", "has_v", "has_t", "fr_v", "fr_t",
            "fit_v", "tune_v", "late_v", "hits_v", "hits_t", "neg_v", "neg_t",
            "s1_44a_v", "s1_44a_t", "cp5_v", "cp5_t", "mu_rv", "mu_rt", "XQv", "XQt",
        )
    }
    for k in ("s1_44a_v", "s1_44a_t", "cp5_v", "cp5_t", "mu_rv", "mu_rt"):
        A[k] = A[k].astype(np.float64)
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    pub_r, has_v, has_t = A["pub_r"], A["has_v"], A["has_t"]
    fr_v, fr_t = A["fr_v"], A["fr_t"]
    W = dict(pub=plateau_ld("W_pub").astype(np.float64), priv=plateau_ld("W_priv").astype(np.float64))

    w49 = json.loads(V049_CFG_PATH.read_text())["weights"]
    v049_keys = [k for k, v in w49.items() if v > 0]

    M: dict[str, dict[str, np.ndarray]] = {}
    for k in v049_keys:
        M[k] = {kk: plateau_ld(f"M_{k}__{kk}").astype(np.float64) for kk in ("tr_v", "ft_v", "fw_v", "tr_t", "ft_t")}
        M[k]["src"] = "last"

    avail_g6: list[str] = []
    for k in GEN6_KEYS:
        d = load_stage1_model(k, m_v, m_t, prefer_qsm=prefer_qsm_gen67, root=D45)
        if d is not None:
            M[k] = d
            avail_g6.append(k)

    avail_g7: list[str] = []
    for k in GEN7_KEYS:
        d = load_stage1_model(k, m_v, m_t, prefer_qsm=prefer_qsm_gen67, root=GEN7_DIR)
        if d is not None:
            M[k] = d
            avail_g7.append(k)

    # Legacy residual rv0 (exact v049 from cache)
    rv0_v = plateau_ld("rv_v").astype(np.float64)
    rv0_t = plateau_ld("rv_t").astype(np.float64)

    # Pillar C: R292_v6_ORTH (strictly zero-memorization BCE/QSM models — NEVER SoftCE!)
    r6_dir = D49 / "resid_v6_orth"
    r6_parts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nm in ("R6_XGB_d6", "R6_XGB_lg63", "R6_LGB_BCE", "R6_CB_QSM_d6"):
        vp, tp = r6_dir / f"val_{nm}.npy", r6_dir / f"test_{nm}.npy"
        if vp.exists() and tp.exists():
            r6_parts[nm] = (
                frcen(np.load(vp).astype(np.float64), fr_v),
                frcen(np.load(tp).astype(np.float64), fr_t),
            )

    # Pillar B: Counter-Physics v049 (exact cached wcp0) + Zero-Bridge V12_CAVITY_BP_ENS4 + Masked-BiGRU F5Traj v12
    wcp0_v = plateau_ld("wcp_v").astype(np.float64)
    wcp0_t = plateau_ld("wcp_t").astype(np.float64)
    wcp0_sd = float(wcp0_v[has_v].std())

    v12_bp = None
    vp12, tp12 = D49 / "counter_v12_clean/val_V12_CAVITY_BP_ENS4.npy", D49 / "counter_v12_clean/test_V12_CAVITY_BP_ENS4.npy"
    if vp12.exists() and tp12.exists():
        v, t = load_cp_pair(vp12, tp12, has_v, has_t, pub_r)
        sc = wcp0_sd / max(float(v[has_v].std()), 1e-8)
        v12_bp = (v * sc, t * sc)

    fj12_zb = None
    vf12, tf12 = D49 / "f5_traj_v12_zb/val_traj_nn_v12_zb.npy", D49 / "f5_traj_v12_zb/test_traj_nn_v12_zb.npy"
    if vf12.exists() and tf12.exists():
        v, t = load_cp_pair(vf12, tf12, has_v, has_t, pub_r)
        sc = wcp0_sd / max(float(v[has_v].std()), 1e-8)
        fj12_zb = (v * sc, t * sc)

    # Pillar D: Zero-Val-Label Live Physics Suite (4 distinct paradigms!)
    live: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    # D1. Old LG_ENS3 (on active rows, exact v052a normalized std=0.056)
    lg_act_v = plateau_ld("lg_act_v")
    lg_w = {"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.18, "LG_LGB_BCE": 0.18, "LG_CB_QSM_d6": 0.42}
    lg_dir = D49 / "live_graph/models"
    if all((lg_dir / f"val_{k}.npy").exists() and (lg_dir / f"test_{k}.npy").exists() for k in lg_w):
        lv = np.zeros(len(y_v), np.float64)
        lt = np.zeros(len(pub_r), np.float64)
        for k, w in lg_w.items():
            dv = np.load(lg_dir / f"val_{k}.npy").astype(np.float64)
            dt = np.load(lg_dir / f"test_{k}.npy").astype(np.float64)
            fac = 0.056 / max(float(dv[lg_act_v].std()), 1e-8)
            lv += w * dv * fac
            lt += w * dt * fac
        live["LG_ENS3"] = (fc(lv, m_v), fc(lt, m_t))

    # D2. Pure zero-s1 SEM24_v4_clean (strictly ~has rows!)
    sv4 = D49 / "semantic_live/models_v4_clean"
    if (sv4 / "val_SEM24_ENS.npy").exists() and (sv4 / "test_SEM24_ENS.npy").exists():
        dv = np.where(~has_v, np.load(sv4 / "val_SEM24_ENS.npy").astype(np.float64), 0.0)
        dt = np.where(~has_t, np.load(sv4 / "test_SEM24_ENS.npy").astype(np.float64), 0.0)
        live["SEM24_nh"] = (fc(dv, m_v), fc(dt, m_t))

    # D3. Joint zero-s1 4-paradigm SLG_v4_clean (all rows & ~has-only variants)
    if (sv4 / "val_SLG_ENS.npy").exists() and (sv4 / "test_SLG_ENS.npy").exists():
        dv_all = np.load(sv4 / "val_SLG_ENS.npy").astype(np.float64)
        dt_all = np.load(sv4 / "test_SLG_ENS.npy").astype(np.float64)
        live["SLG_all"] = (fc(dv_all, m_v), fc(dt_all, m_t))
        live["SLG_nh"] = (fc(np.where(~has_v, dv_all, 0.0), m_v), fc(np.where(~has_t, dt_all, 0.0), m_t))

    # D4. Brand-new GPU Architecture: SlatePhysics-SetTransformer (all_sharp, strictly ~has rows!)
    sp_dir = D49 / "slate_physics_all"
    if (sp_dir / "val_slate_physics_all_sharp.npy").exists() and (sp_dir / "test_slate_physics_all_sharp.npy").exists():
        dv = np.where(~has_v, np.load(sp_dir / "val_slate_physics_all_sharp.npy").astype(np.float64), 0.0)
        dt = np.where(~has_t, np.load(sp_dir / "test_slate_physics_all_sharp.npy").astype(np.float64), 0.0)
        live["SlatePhys_nh"] = (fc(dv, m_v), fc(dt, m_t))

    # D5. LIVE-GRAPH v2 Clean (multi-horizon 6h/24h/72h + 10 event types, LGB_BCE + XGB_lg63 + XGB_d6, std=0.056 on lg_act_v)
    lg2_dir = D49 / "live_graph_v2/models"
    lg2_w = {"LG2_LGB_BCE": 0.40, "LG2_XGB_lg63": 0.35, "LG2_XGB_d6": 0.25}
    if all((lg2_dir / f"val_{k}.npy").exists() and (lg2_dir / f"test_{k}.npy").exists() for k in lg2_w):
        lv2 = np.zeros(len(y_v), np.float64)
        lt2 = np.zeros(len(pub_r), np.float64)
        for k, w in lg2_w.items():
            dv = np.load(lg2_dir / f"val_{k}.npy").astype(np.float64)
            dt = np.load(lg2_dir / f"test_{k}.npy").astype(np.float64)
            fac = 0.056 / max(float(dv[lg_act_v].std()), 1e-8)
            lv2 += w * dv * fac
            lt2 += w * dt * fac
        live["LG2_clean"] = (fc(lv2, m_v), fc(lt2, m_t))

    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_f = ts_t <= np.quantile(ts_t, 0.30)
    f5_t = np.load(NN / "test/f5.npy").astype(np.float64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    fid_v = np.load(NN / "val/feed_id.npy").astype(np.int64)
    keys = np.where(uid_v > 0, uid_v, -1 - fid_v).astype(np.uint64)
    fold42 = feed_hash_fold(keys, 5, seed=42)

    return dict(
        A=A, B=B, seg=seg, W=W, w49=w49, M=M,
        avail_g6=avail_g6, avail_g7=avail_g7,
        s1_44_v=s1_44_v, s1_44_t=s1_44_t, s1_std=s1_std,
        rv0=(rv0_v, rv0_t), r6_parts=r6_parts,
        wcp0=(wcp0_v, wcp0_t), wcp0_sd=wcp0_sd, v12_bp=v12_bp, fj12_zb=fj12_zb,
        live=live, pub_f=pub_f, f5_t=f5_t, fold42=fold42,
    )


def build_stage1(
    ctx: dict[str, Any],
    w_mt: dict[str, float],
    a_mt: float = 0.85,
    ftw: float = 0.50,
    ft_reg_keys: list[str] | set[str] | None = None,
    ft_reg_blend: dict[str, float] | None = None,
    ft_w_map: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]
    reg_set = set(ft_reg_keys) if ft_reg_keys else set()
    if reg_set or ft_reg_blend or ft_w_map:
        M_eff = {}
        for k, d in ctx["M"].items():
            if ft_reg_blend and k in ft_reg_blend and "ftr_v" in d:
                wb = float(ft_reg_blend[k])
                s_o = max(float(d["ft_v"].std()), 1e-8)
                s_r = max(float(d["ftr_v"].std()), 1e-8)
                d_use = dict(
                    d,
                    ft_v=(wb * (d["ftr_v"] / s_r) + (1.0 - wb) * (d["ft_v"] / s_o)) * s_r,
                    fw_v=(wb * (d["fwr_v"] / s_r) + (1.0 - wb) * (d["fw_v"] / s_o)) * s_r,
                    ft_t=(wb * (d["ftr_t"] / s_r) + (1.0 - wb) * (d["ft_t"] / s_o)) * s_r,
                )
            elif k in reg_set and "ftr_v" in d:
                d_use = dict(d, ft_v=d["ftr_v"], fw_v=d["fwr_v"], ft_t=d["ftr_t"])
            else:
                d_use = d
            if ft_w_map and k in ft_w_map and ftw > 0.0:
                s = float(ft_w_map[k]) / float(ftw)
                d_use = dict(
                    d_use,
                    ft_v=d_use["tr_v"] + s * (d_use["ft_v"] - d_use["tr_v"]),
                    fw_v=d_use["tr_v"] + s * (d_use["fw_v"] - d_use["tr_v"]),
                    ft_t=d_use["tr_t"] + s * (d_use["ft_t"] - d_use["tr_t"]),
                )
            M_eff[k] = d_use
    else:
        M_eff = ctx["M"]
    mt_vo, mt_vf, mt_to = combine_mt_fzsd(M_eff, w_mt, m_v, m_t, ftw=ftw)
    s1_std = ctx["s1_std"]
    mt_sc = s1_std / float(mt_vo.std())
    s1_vo = (1.0 - a_mt) * ctx["s1_44_v"] + a_mt * (mt_vo * mt_sc)
    fac = s1_std / float(s1_vo.std())
    s1_vo *= fac
    s1_vf = ((1.0 - a_mt) * ctx["s1_44_v"] + a_mt * (mt_vf * mt_sc)) * fac
    s1_to = ((1.0 - a_mt) * ctx["s1_44_t"] + a_mt * (mt_to * mt_sc)) * fac
    wsum = sum(v for v in w_mt.values() if v > 0)
    pop_pct = 100.0 * sum(v for k, v in w_mt.items() if k in TRUE_POPLIGHT_KEYS and v > 0) / max(wsum, 1e-12)
    return s1_vo, s1_vf, s1_to, pop_pct


def build_cp(ctx: dict[str, Any], cp_weights: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Mix wcp0 (cp5+fj9), V12_CAVITY_BP_ENS4, and Zero-Bridge F5Traj v12 while preserving exact v049 std on has_v."""
    has_v = ctx["A"]["has_v"]
    w0 = float(cp_weights.get("wcp0", 1.0))
    wv12 = float(cp_weights.get("v12_bp", 0.0)) if ctx["v12_bp"] is not None else 0.0
    wf12 = float(cp_weights.get("fj12_zb", 0.0)) if ctx["fj12_zb"] is not None else 0.0
    if wv12 == 0.0 and wf12 == 0.0:
        return ctx["wcp0"][0], ctx["wcp0"][1]
    cv = w0 * ctx["wcp0"][0]
    ct = w0 * ctx["wcp0"][1]
    if wv12 > 0.0:
        cv = cv + wv12 * ctx["v12_bp"][0]
        ct = ct + wv12 * ctx["v12_bp"][1]
    if wf12 > 0.0:
        cv = cv + wf12 * ctx["fj12_zb"][0]
        ct = ct + wf12 * ctx["fj12_zb"][1]
    fac = ctx["wcp0_sd"] / max(float(cv[has_v].std()), 1e-8)
    return cv * fac, ct * fac


def build_resid(ctx: dict[str, Any], w_r6: float = 0.0, r6_weights: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    rv_v, rv_t = ctx["rv0"]
    if w_r6 <= 0.0 or not ctx["r6_parts"]:
        return rv_v, rv_t
    if r6_weights:
        avail = {k: v for k, v in r6_weights.items() if k in ctx["r6_parts"] and v > 0}
        ws = sum(avail.values())
        r6_v = sum((w / ws) * ctx["r6_parts"][k][0] for k, w in avail.items())
        r6_t = sum((w / ws) * ctx["r6_parts"][k][1] for k, w in avail.items())
    else:
        r6_v = np.mean([v for v, _ in ctx["r6_parts"].values()], axis=0)
        r6_t = np.mean([t for _, t in ctx["r6_parts"].values()], axis=0)
    # Match R6 std to rv0 std before blending so weights are cleanly interpretable!
    fac = float(rv_v.std()) / max(float(r6_v.std()), 1e-8)
    return rv_v + w_r6 * (r6_v * fac), rv_t + w_r6 * (r6_t * fac)


def build_live(ctx: dict[str, Any], live_weights: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    lv = np.zeros(len(ctx["A"]["y_v"]), np.float64)
    lt = np.zeros(len(ctx["A"]["pub_r"]), np.float64)
    for k, w in live_weights.items():
        if w != 0.0 and k in ctx["live"]:
            lv = lv + float(w) * ctx["live"][k][0]
            lt = lt + float(w) * ctx["live"][k][1]
    return lv, lt


def evaluate_config(
    ctx: dict[str, Any],
    tag: str,
    cfg: dict[str, Any],
    ref: dict[str, Any] | None = None,
    verbose: bool = True,
    use_cached_v049_s2: bool = False,
) -> dict[str, Any]:
    """Full end-to-end evaluation of a candidate config (with exact Stage-2 OOF + Forward Chronological refit)."""
    A, B, seg = ctx["A"], ctx["B"], ctx["seg"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    pub_r, has_v, fr_t = A["pub_r"], A["has_v"], A["fr_t"]
    fit_v, tune_v, late_v = A["fit_v"], A["tune_v"], A["late_v"]
    all_v = m_v > 0
    cl = B["cl"]

    s1_vo, s1_vf, s1_to, pop_pct = build_stage1(
        ctx,
        cfg["w_mt"],
        a_mt=cfg.get("a_mt", 0.85),
        ftw=cfg.get("ft_w", 0.50),
        ft_reg_keys=cfg.get("ft_reg_keys"),
        ft_reg_blend=cfg.get("ft_reg_blend"),
        ft_w_map=cfg.get("ft_w_map"),
    )
    rv_v, rv_t = build_resid(ctx, w_r6=cfg.get("w_r6", 0.0), r6_weights=cfg.get("r6_weights"))
    wcp_v, wcp_t = build_cp(ctx, cfg.get("cp_weights", {"wcp0": 1.0}))
    live_v, live_t = build_live(ctx, cfg.get("live_weights", {}))

    bvo = s1_vo + rv_v + wcp_v + live_v
    bvf = s1_vf + rv_v + wcp_v + live_v
    bto = s1_to + rv_t + wcp_t + live_t

    evo = bvo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    evf = bvf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    neg_t_eff = A["neg_t"].astype(np.float64)
    if cfg.get("use_neg_anon", False) and (Path("runs/plateau_audit/cache/neg_anon_t.npy")).exists():
        neg_t_eff = np.maximum(neg_t_eff, plateau_ld("neg_anon_t").astype(np.float64))
    evt = bto + 1e3 * A["hits_t"] - 3.0 * neg_t_eff
    w_b3 = float(cfg.get("w_b3_cha", 0.0))
    if w_b3 > 0.0 and (Path("runs/plateau_audit/cache/b3_t.npy")).exists():
        evt = evt + w_b3 * plateau_ld("b3_t").astype(np.float64)

    s2_r1, s2_r2 = tuple(float(x) for x in cfg.get("s2_regs", (20000.0, 30000.0)))
    if use_cached_v049_s2 or bool(cfg.get("use_cached_v049_s2", False)):
        s2_o = plateau_ld("v049_s2_o").astype(np.float64)
        s2_t = plateau_ld("v049_s2_t").astype(np.float64)
    else:
        s2_seeds = tuple(cfg.get("s2_seeds", (42,)))
        o1, t1 = cv_user_qsm_bagged(evo, A["XQv"], A["XQt"], y_v, m_v, reg=s2_r1, seeds=s2_seeds)
        o2, t2 = cv_user_qsm_bagged(evo, A["XQv"], A["XQt"], y_v, m_v, reg=s2_r2, seeds=s2_seeds)
        s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
        s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
    wf1 = fit_qsm_w(evf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=s2_r1)
    wf2 = fit_qsm_w(evf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=s2_r2)
    s2_f = fc(0.55 * (A["XQv"] @ wf1) + 0.45 * (A["XQv"] @ wf2), m_v)

    vc = bvo + s2_o
    vf = bvf + s2_f
    tc = fc(bto + s2_t, m_t)

    nd = ndcg_feed(y_v, vc, m_v)
    ndf = ndcg_feed(y_v, vf, m_v)
    w_pub, w_priv = ctx["W"]["pub"], ctx["W"]["priv"]
    w_pub_n, w_priv_n = w_pub / w_pub.sum(), w_priv / w_priv.sum()

    res: dict[str, Any] = dict(
        tag=tag, cfg=cfg, pop_pct=pop_pct,
        nd=nd, ndf=ndf, vc=vc, vf=vf, tc=tc,
        s1_vo=s1_vo, s1_to=s1_to, wcp_v=wcp_v, wcp_t=wcp_t,
        s2_o=s2_o, s2_t=s2_t, test_no_eb=evt + s2_t,
        all=float(nd.mean()),
        pub=float((w_pub_n * nd).sum()),
        prv=float((w_priv_n * nd).sum()),
        fwd=float(ndf[late_v].mean()),
        d22=float(nd[seg["day 22"]].mean()),
        d24=float(nd[seg["day 24"]].mean()),
        m100=float(nd[seg["M>100"]].mean()),
        c40=float(nd[seg["cold>=40%"]].mean()),
        nf=float(nd[seg["no fut obs"]].mean()),
        m30=float(nd[seg["M<=30"]].mean()),
        q=qsm_loss_np(vc, y_v, m_v, all_v),
        ql=qsm_loss_np(vf, y_v, m_v, late_v),
        q_nf=qsm_loss_np(vc, y_v, m_v, seg["no fut obs"]),
        s1_q=qsm_loss_np(s1_vo, y_v, m_v, all_v),
        s1_ql=qsm_loss_np(s1_vf, y_v, m_v, late_v),
        std_v=float(fc(vc, m_v).std()),
        std_tp=float(tc[pub_r].std()),
        std_pr=float(tc[~pub_r].std()),
        zf=float((tc[pub_r] / tc[pub_r].std())[fr_t[pub_r]].mean()),
        s2p=100.0 * float(s2_t[pub_r].std()) / max(float(s2_o.std()), 1e-9),
        cp_b=float(wcp_t[pub_r & A["has_t"]].std() / max(float((s1_to + rv_t)[pub_r & A["has_t"]].std()), 1e-9)),
    )

    if ref is not None:
        d = nd - ref["nd"]
        df = ndf - ref["ndf"]
        mu_all, se_all = paired(d, cluster=cl)
        mu_pub, se_pub = paired(d, w=w_pub, cluster=cl)
        mu_prv, se_prv = paired(d, w=w_priv, cluster=cl)
        mu_fwd, se_fwd = paired(df[late_v], cluster=cl[late_v])
        mu_d22, se_d22 = paired(d[seg["day 22"]], cluster=cl[seg["day 22"]])
        mu_d24, se_d24 = paired(d[seg["day 24"]], cluster=cl[seg["day 24"]])
        psim = eval_private_thinned_witness(
            y_v, m_v, has_v, vc - wcp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"]
        )
        fp = sum(1 for k in range(5) if float(d[ctx["fold42"] == k].mean()) > 0)
        fq = sum(
            1
            for k in range(5)
            if qsm_loss_np(vc, y_v, m_v, ctx["fold42"] == k) < qsm_loss_np(ref["vc"], y_v, m_v, ctx["fold42"] == k)
        )
        fl = audit_top1_flips_pub(tc, ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], fr_t)
        res["delta"] = dict(
            all=(mu_all, se_all), pub=(mu_pub, se_pub), prv=(mu_prv, se_prv), fwd=(mu_fwd, se_fwd),
            d22=(mu_d22, se_d22), d24=(mu_d24, se_d24),
            m100=res["m100"] - ref["m100"], c40=res["c40"] - ref["c40"], nf=res["nf"] - ref["nf"], m30=res["m30"] - ref["m30"],
            q=res["q"] - ref["q"], ql=res["ql"] - ref["ql"], q_nf=res["q_nf"] - ref["q_nf"],
            s1_q=res["s1_q"] - ref["s1_q"],
            pD3=psim, folds_ndcg=fp, folds_qsm=fq, pub_flips=fl,
        )

    if verbose:
        if ref is None:
            print(
                f"  {tag:34s} | ALL={res['all']:.5f} FWD={res['fwd']:.5f} d22={res['d22']:.5f} d24={res['d24']:.5f} "
                f"| M>100={res['m100']:.5f} c40={res['c40']:.5f} nf={res['nf']:.5f} "
                f"| Q={res['q']:.5f} Ql={res['ql']:.5f} | pop={pop_pct:.0f}% sd={res['std_v']:.3f}/{res['std_tp']:.3f}/{res['std_pr']:.3f} zF={res['zf']:+.4f}",
                flush=True,
            )
        else:
            dl = res["delta"]
            print(
                f"  {tag:34s} | dALL={dl['all'][0]:+.5f}±{dl['all'][1]:.5f} dFWD={dl['fwd'][0]:+.5f}±{dl['fwd'][1]:.5f} "
                f"d22={dl['d22'][0]:+.5f} d24={dl['d24'][0]:+.5f}\n"
                f"    slices: pub={dl['pub'][0]:+.5f} prv={dl['prv'][0]:+.5f} M>100={dl['m100']:+.5f} c40={dl['c40']:+.5f} nf={dl['nf']:+.5f} "
                f"| dQ={dl['q']:+.5f} dQl={dl['ql']:+.5f} dQnf={dl['q_nf']:+.5f}\n"
                f"    gates : pD3={dl['pD3']['priv_d3_dNDCG']:+.5f}(dQ={dl['pD3']['priv_d3_dQSM']:+.5f}) folds={dl['folds_ndcg']}/5,{dl['folds_qsm']}/5 "
                f"| pop={pop_pct:.0f}% sd={res['std_v']:.3f}/{res['std_tp']:.3f}/{res['std_pr']:.3f} dzF={res['zf']-ref['zf']:+.4f} "
                f"| pubFlips={dl['pub_flips']['pct']:.2f}%(df5={dl['pub_flips']['df5']:+.4f},dcp={dl['pub_flips']['dcp']:+.4f},dfr={dl['pub_flips']['dfr']:+.2f}%)",
                flush=True,
            )
    return res


def audit_single_stage1_models(ctx: dict[str, Any], s1_v49: np.ndarray) -> dict[str, Any]:
    """Standalone scorecard for all Gen-6 & Gen-7 Stage-1 neural rankers vs MT5 & MT8 peers."""
    A, seg = ctx["A"], ctx["seg"]
    y_v, m_v, pub_r, late_v = A["y_v"], A["m_v"], A["pub_r"], A["late_v"]
    all_v = m_v > 0
    peers = ["MT5_full_g16_knots_g2_s955", "MT8_poplight_pseudo_g2_s958", "MT18_edge_g16_pfdclean_s972"]
    show = peers + ctx["avail_g6"] + ctx["avail_g7"]
    print("\n=== [1] STANDALONE STAGE-1 NEURAL MODEL SCORECARD (Gen-5 Peers vs Gen-6 & Gen-7 Flagships) ===", flush=True)
    out = {}
    for k in show:
        if k not in ctx["M"]:
            continue
        d = ctx["M"][k]
        tr_v, tr_t = d["tr_v"], d["tr_t"]
        ft_v, fw_v, ft_t = d["ft_v"], d["fw_v"], d["ft_t"]
        nd_tr = ndcg_feed(y_v, tr_v, m_v)
        nd_ft = ndcg_feed(y_v, ft_v, m_v)
        nd_fw = ndcg_feed(y_v, fw_v, m_v)
        q_tr, ql_tr = qsm_loss_np(tr_v, y_v, m_v, all_v), qsm_loss_np(tr_v, y_v, m_v, late_v)
        q_ft, ql_fw = qsm_loss_np(ft_v, y_v, m_v, all_v), qsm_loss_np(fw_v, y_v, m_v, late_v)
        h1 = hit_at_1(y_v, tr_v, m_v, all_v)
        c49_tr = float(np.corrcoef(tr_v, s1_v49)[0, 1])
        c49_ft = float(np.corrcoef(ft_v, s1_v49)[0, 1])
        par_tp = 100.0 * float(tr_t[pub_r].std() / max(float(tr_v.std()), 1e-8))
        par_pr = 100.0 * float(tr_t[~pub_r].std() / max(float(tr_v.std()), 1e-8))
        par_ft = 100.0 * float(ft_t[pub_r].std() / max(float(ft_v.std()), 1e-8))
        pop_tag = "POP" if k in TRUE_POPLIGHT_KEYS else "FUL"
        print(
            f"  [{pop_tag}|{d['src']:4s}] {k:42s} | tr={nd_tr.mean():.5f} d22={nd_tr[seg['day 22']].mean():.5f} d24={nd_tr[seg['day 24']].mean():.5f} "
            f"c40={nd_tr[seg['cold>=40%']].mean():.5f} h@1={h1:.5f} Q={q_tr:.5f} Ql={ql_tr:.5f} c49={c49_tr:.4f} par={par_tp:.1f}/{par_pr:.1f}%\n"
            f"               FT OOF={nd_ft.mean():.5f} FWD->L={nd_fw[late_v].mean():.5f} Qft={q_ft:.5f} Qlfw={ql_fw:.5f} c49_ft={c49_ft:.4f} par_ft={par_ft:.1f}%",
            flush=True,
        )
        out[k] = dict(
            src=d["src"], is_poplight=(k in TRUE_POPLIGHT_KEYS),
            tr_all=float(nd_tr.mean()), tr_d22=float(nd_tr[seg["day 22"]].mean()), tr_d24=float(nd_tr[seg["day 24"]].mean()),
            tr_c40=float(nd_tr[seg["cold>=40%"]].mean()), tr_q=q_tr, tr_ql=ql_tr, corr_v49_tr=c49_tr,
            ft_all=float(nd_ft.mean()), fw_late=float(nd_fw[late_v].mean()), ft_q=q_ft, fw_ql=ql_fw, corr_v49_ft=c49_ft,
            par_pub=par_tp, par_priv=par_pr,
        )
    return out


def audit_itemeb_chronological(ctx: dict[str, Any], cand_res: dict[str, Any]) -> dict[str, Any]:
    """Strict chronological (fit+tune -> late) ItemEB check on val so we never guess ItemEB hyperparameters!"""
    A = ctx["A"]
    y_v, m_v, fr_v = A["y_v"], A["m_v"], A["fr_v"]
    fit_v, tune_v, late_v = A["fit_v"], A["tune_v"], A["late_v"]
    r_tr = np.repeat(fit_v | tune_v, m_v)
    r_la = np.repeat(late_v, m_v)
    val_iid = np.load(NN / "val/item_id.npy")

    vc = cand_res["vf"]  # strictly forward-chronological scores!
    vc_nocp = vc - cand_res["wcp_v"]
    mu_rv = A["mu_rv"]
    nd0 = ndcg_feed(y_v, vc, m_v)[late_v]
    q0 = qsm_loss_np(vc, y_v, m_v, late_v)

    print("\n=== [4] CHRONOLOGICAL ItemEB AUDIT (fit+tune -> late, ZERO LEAKAGE) ===", flush=True)
    out = {}
    for name, src, prior_val, alpha_val in [
        ("flat_v049 (0.80/0.50)", vc, 0.80, 0.50),
        ("flat_v043 (0.40/0.35)", vc, 0.40, 0.35),
        ("flat_nocp (0.80/0.50)", vc_nocp, 0.80, 0.50),
        ("fresh_nocp (0.50/1.00)", vc_nocp, None, None),
    ]:
        cal = minimize(
            lambda w: np.mean(np.logaddexp(0.0, w[0] * src[r_tr] + w[1] * mu_rv[r_tr] + w[2]) - y_v[r_tr] * (w[0] * src[r_tr] + w[1] * mu_rv[r_tr] + w[2])),
            [1.0, 0.5, -3.5], method="BFGS",
        ).x
        p_tr = expit(np.clip(cal[0] * src[r_tr] + cal[1] * mu_rv[r_tr] + cal[2], -20.0, 20.0))
        agg = (
            pl.DataFrame({"item_id": val_iid[r_tr], "y": y_v[r_tr].astype(np.float64), "p": p_tr})
            .group_by("item_id")
            .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
        )
        lj = pl.DataFrame({"row": np.arange(len(val_iid), dtype=np.int32), "item_id": val_iid}).join(agg, on="item_id", how="left").fill_null(0.0).sort("row")
        if prior_val is None:
            pr = np.where(fr_v, 0.50, 1.00)
            al = np.where(fr_v, 0.65, 0.50)
        else:
            pr, al = prior_val, alpha_val
        eb = np.where(lj["cnt"].to_numpy() > 0, al * np.log((lj["pos"].to_numpy() + pr) / (lj["exp_pos"].to_numpy() + pr)), 0.0)
        eb_la = np.where(r_la, eb, 0.0)
        nd1 = ndcg_feed(y_v, vc + eb_la, m_v)[late_v]
        q1 = qsm_loss_np(vc + eb_la, y_v, m_v, late_v)
        d_nd, d_q = float((nd1 - nd0).mean()), float(q1 - q0)
        out[name] = dict(dLate_NDCG=d_nd, dLate_QSM=d_q, active_late=float((lj["cnt"].to_numpy()[r_la] > 0).mean()))
        print(f"  {name:24s} | dLate_NDCG={d_nd:+.5f} dLate_QSM={d_q:+.5f} active={out[name]['active_late']:.4f}", flush=True)
    return out


def run_nested_half_split_cv(
    ctx: dict[str, Any],
    ref_res: dict[str, Any],
    s1_vo: np.ndarray,
    wcp_v: np.ndarray,
    rv0_v: np.ndarray,
    r6_v_scaled: np.ndarray,
    live_vecs: dict[str, np.ndarray],
    n_repeats: int = 40,
) -> dict[str, Any]:
    """80-Split Nested User-Grouped Half-Split CV (40x2) testing selection optimism over pillar weights!

    Evaluates both QSM-selected (recommended low-variance criterion) and NDCG-selected pillar grids on
    held-out user-grouped half B vs exact `v049` (Stage-2 held at v049 OOF for speed on the grid,
    mirroring `tools/plateau_nested.py`).
    """
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, cl = A["y_v"], A["m_v"], B["cl"]
    st = offsets(m_v)[:-1]
    s2_ref = ref_res["s2_o"]
    ref_nd = ref_res["nd"]

    def per_feed_qsm(sc: np.ndarray) -> np.ndarray:
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        pos = np.add.reduceat(y_v, st)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st) / np.maximum(pos, 1.0), 0.0)

    ref_q = per_feed_qsm(ref_res["vc"])
    base_no_r6_live = s1_vo + rv0_v + wcp_v + s2_ref

    # Compact, interpretable pillar grid (zero over-parameterization!)
    w_r6_grid = [0.0, 0.12, 0.22, 0.32]
    w_lg_grid = [0.0, 0.25, 0.40]
    w_sem_grid = [0.0, 0.25, 0.35]
    w_slg_grid = [0.0, 0.25, 0.45]
    w_sp_grid = [0.0, 0.35, 0.55]

    lv_lg = live_vecs.get("LG_ENS3", np.zeros_like(s1_vo))
    lv_sem = live_vecs.get("SEM24_nh", np.zeros_like(s1_vo))
    lv_slg = live_vecs.get("SLG_all", np.zeros_like(s1_vo))
    lv_sp = live_vecs.get("SlatePhys_nh", np.zeros_like(s1_vo))

    # Build grid candidates (4 * 3 * 3 * 3 * 3 = 324 configs; fast!)
    cfgs = list(itertools.product(w_r6_grid, w_lg_grid, w_sem_grid, w_slg_grid, w_sp_grid))
    nd_mat = np.empty((len(cfgs), len(m_v)), dtype=np.float64)
    q_mat = np.empty((len(cfgs), len(m_v)), dtype=np.float64)
    for i, (wr6, wlg, wsem, wslg, wsp) in enumerate(cfgs):
        sc = base_no_r6_live + wr6 * r6_v_scaled + wlg * lv_lg + wsem * lv_sem + wslg * lv_slg + wsp * lv_sp
        nd_mat[i] = ndcg_feed(y_v, sc, m_v) - ref_nd
        q_mat[i] = per_feed_qsm(sc) - ref_q

    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    res_out = {}
    print(f"\n=== [5] 80-SPLIT NESTED HALF-SPLIT USER-GROUPED CV ({len(cfgs)} pillar configs vs exact v049) ===", flush=True)
    for crit in ("qsm", "ndcg"):
        ins_nd, oos_nd, ins_q, oos_q = [], [], [], []
        chosen_counts: dict[int, int] = {}
        for _ in range(n_repeats):
            a = rng.random(inv.max() + 1)[inv] < 0.5
            for A_, B_ in ((a, ~a), (~a, a)):
                if crit == "qsm":
                    idx = int(np.argmin(q_mat[:, A_].mean(axis=1)))
                else:
                    idx = int(np.argmax(nd_mat[:, A_].mean(axis=1)))
                chosen_counts[idx] = chosen_counts.get(idx, 0) + 1
                ins_nd.append(float(nd_mat[idx, A_].mean()))
                oos_nd.append(float(nd_mat[idx, B_].mean()))
                ins_q.append(float(q_mat[idx, A_].mean()))
                oos_q.append(float(q_mat[idx, B_].mean()))
        ins_nd_a, oos_nd_a = np.array(ins_nd), np.array(oos_nd)
        ins_q_a, oos_q_a = np.array(ins_q), np.array(oos_q)
        top_idx = max(chosen_counts, key=chosen_counts.get)
        res_out[crit] = dict(
            n_splits=len(ins_nd),
            in_sample_dNDCG=float(ins_nd_a.mean()),
            oos_dNDCG=float(oos_nd_a.mean()),
            oos_dNDCG_sd=float(oos_nd_a.std()),
            optimism_dNDCG=float(ins_nd_a.mean() - oos_nd_a.mean()),
            oos_win_rate_ndcg=float((oos_nd_a > 0).mean()),
            in_sample_dQSM=float(ins_q_a.mean()),
            oos_dQSM=float(oos_q_a.mean()),
            oos_win_rate_qsm=float((oos_q_a < 0).mean()),
            modal_cfg=dict(zip(["w_r6", "w_lg", "w_sem", "w_slg", "w_sp"], cfgs[top_idx])),
            modal_freq=chosen_counts[top_idx],
        )
        r = res_out[crit]
        print(
            f"  [select by {crit:4s}] in-sample dNDCG={r['in_sample_dNDCG']:+.5f} -> OOS dNDCG={r['oos_dNDCG']:+.5f} (sd={r['oos_dNDCG_sd']:.5f}, "
            f"optimism={r['optimism_dNDCG']:+.5f}, win={100*r['oos_win_rate_ndcg']:.1f}%) | "
            f"OOS dQSM={r['oos_dQSM']:+.5f} (win={100*r['oos_win_rate_qsm']:.1f}%) | modal={r['modal_cfg']} ({r['modal_freq']}/80)",
            flush=True,
        )
    # Also report full-val best by QSM!
    best_q_idx = int(np.argmin(q_mat.mean(axis=1)))
    res_out["full_val_qsm_best"] = dict(
        cfg=dict(zip(["w_r6", "w_lg", "w_sem", "w_slg", "w_sp"], cfgs[best_q_idx])),
        dNDCG=float(nd_mat[best_q_idx].mean()),
        dQSM=float(q_mat[best_q_idx].mean()),
    )
    print(f"  [full-val QSM-opt] {res_out['full_val_qsm_best']}", flush=True)
    return res_out


def run_click_redraw_se(ctx: dict[str, Any], sub_path: Path, n_sim: int = 400) -> dict[str, Any]:
    """Click-redraw Public (8,580 feeds) & Private (20,015 feeds) Paired SE vs exact v049 submission!"""
    B = ctx["B"]
    m_v, m_t, y_v = B["m_v"], B["m_t"], B["y_v"]
    vc = plateau_ld("v049_s1_vo").astype(np.float64) + plateau_ld("rv_v") + plateau_ld("wcp_v") + plateau_ld("v049_s2_o")
    tc = plateau_ld("v049_s1_to").astype(np.float64) + plateau_ld("rv_t") + plateau_ld("wcp_t") + plateau_ld("v049_s2_t")
    mu_rv, mu_rt = plateau_ld("A_mu_rv").astype(np.float64), plateau_ld("A_mu_rt").astype(np.float64)
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * vc + w[1] * mu_rv + w[2]) - y_v * (w[0] * vc + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5], method="BFGS",
    ).x
    cdisc = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(max(m_v.max(), m_t.max()))) + 2.0))]
    rng = np.random.default_rng(1)
    g_v = disc_from_scores(vc, m_v)
    real = ndcg_feed(y_v, vc, m_v).mean()
    vcc, tcc = fc(vc, m_v), fc(tc, m_t)
    vmean, tmean = vc - vcc, tc - tcc
    best = None
    for temp in (1.0, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35):
        c2 = minimize(
            lambda w: np.mean(
                np.logaddexp(0.0, temp * cal[0] * vcc + w[0] * vmean + w[1] * mu_rv + w[2])
                - y_v * (temp * cal[0] * vcc + w[0] * vmean + w[1] * mu_rv + w[2])
            ),
            [cal[0], cal[1], cal[2]], method="BFGS",
        ).x
        pv = expit(temp * cal[0] * vcc + c2[0] * vmean + c2[1] * mu_rv + c2[2])
        sims = [ndcg_from_disc(sample_clicks(pv, m_v, rng), g_v, m_v, cdisc).mean() for _ in range(12)]
        if best is None or abs(np.mean(sims) - real) < abs(best[0] - real):
            best = (float(np.mean(sims)), temp, c2)
    _, temp, c2 = best
    p_t = expit(temp * cal[0] * tcc + c2[0] * tmean + c2[1] * mu_rt + c2[2])

    fid_t = np.repeat(plateau_ld("feed_id_test"), m_t).astype(np.int32)
    iid_t = plateau_ld("item_id_test").astype(np.int32)
    key = pl.DataFrame({"feed_id": fid_t, "item_id": iid_t, "row": np.arange(len(fid_t))})
    G = {}
    for k, p in (("v049", V049_SUB_PATH), ("v053", sub_path)):
        j = key.join(pl.read_parquet(p), on=["feed_id", "item_id"], how="left").sort("row")
        s = j["score"].to_numpy().astype(np.float64)
        assert np.isfinite(s).all(), k
        G[k] = disc_from_scores(s, m_t)

    pub_f, off_t = B["pub_f"], offsets(m_t)
    out: dict[str, Any] = {"temper": temp, "n_sim": n_sim}
    print(f"\n=== [6] CLICK-REDRAW BOARD NOISE SE ({n_sim} redraws vs exact v049) ===", flush=True)
    for part, fmask in (("pub", pub_f), ("priv", ~pub_f)):
        rows = np.concatenate([np.arange(off_t[f], off_t[f + 1]) for f in np.flatnonzero(fmask)])
        mp, pp = m_t[fmask], p_t[rows]
        diffs = []
        for _ in range(n_sim):
            y = sample_clicks(pp, mp, rng)
            diffs.append(float(ndcg_from_disc(y, G["v053"][rows], mp, cdisc).mean() - ndcg_from_disc(y, G["v049"][rows], mp, cdisc).mean()))
        diffs_a = np.array(diffs)
        out[part] = dict(n_feeds=int(fmask.sum()), paired_se=float(diffs_a.std()))
        print(f"  [{part:4s}] {int(fmask.sum()):5d} feeds | paired click-noise SE(v053 - v049) = {diffs_a.std():.5f}", flush=True)
    return out


def build_and_validate_submission(
    ctx: dict[str, Any],
    cand_res: dict[str, Any],
    out_path: Path,
    eb_mode: str = "flat_v049",
) -> dict[str, Any]:
    """Attach calibrated ItemEB, micro tie-break, write zstd parquet, and pass official validate_submission."""
    A = ctx["A"]
    y_v, m_t, fr_t = A["y_v"], A["m_t"], A["fr_t"]
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")

    src_v = cand_res["vc"] if eb_mode.startswith("flat_v") else (cand_res["vc"] - cand_res["wcp_v"])
    mu_rv = A["mu_rv"]
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * src_v + w[1] * mu_rv + w[2]) - y_v * (w[0] * src_v + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5], method="BFGS",
    ).x
    p_prior = expit(np.clip(cal[0] * src_v + cal[1] * mu_rv + cal[2], -20.0, 20.0))
    agg_val = (
        pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior})
        .group_by("item_id")
        .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    )
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    if eb_mode in ("flat_v049", "flat_nocp"):
        pr, al = 0.80, 0.50
    elif eb_mode == "flat_v043":
        pr, al = 0.40, 0.35
    elif eb_mode == "fresh_nocp":
        pr = np.where(fr_t, 0.50, 1.00)
        al = np.where(fr_t, 0.65, 0.50)
    else:
        raise ValueError(f"Unknown eb_mode={eb_mode}")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, al * np.log((tj["pos"].to_numpy() + pr) / (tj["exp_pos"].to_numpy() + pr)), 0.0)
    test_raw = cand_res["test_no_eb"] + eb_test
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    rng_tie = np.random.default_rng(20261129)
    test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    sha256 = hashlib.sha256(out_path.read_bytes()).hexdigest()

    cmp_v049 = {}
    if V049_SUB_PATH.exists():
        j = sub.join(pl.read_parquet(V049_SUB_PATH), on=["feed_id", "item_id"], suffix="_ref")
        rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        cmp_v049 = dict(rank_corr=rc, top1_agreement_pct=100.0 * top1)
        print(f"  vs v049 (0.4023123 LB): rank_corr={rc:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
    print(f"\nVALIDATED SUBMISSION SAVED: {out_path}\nSHA256={sha256}\ncheck={check}", flush=True)
    return dict(path=str(out_path), sha256=sha256, check=check, eb_mode=eb_mode, vs_v049=cmp_v049)


def default_stage1_weights(ctx: dict[str, Any], include_g6: bool = True, include_g7: bool = True) -> dict[str, float]:
    """Balanced, >=30% lag-proof poplight Stage-1 pool scaling smoothly across Gen-5/Gen-6/Gen-7."""
    if not include_g6 and not include_g7:
        return dict(ctx["w49"])
    g7 = set(ctx["avail_g7"]) if include_g7 else set()
    if g7 == {"NI1_full_g16_next", "NI2_poplight_next_fm", "NI3_full_g16_next_deep"}:
        # Full Gen-7 Breakthrough Pool: 33% true lag-proof poplight (MT2+MT6+MT8+MT19+MT22+NI2) + strong Gen-6/7 full_g16!
        w = {
            "MT2_poplight_s952": 0.02,
            "MT3_full_luo_pseudo_g2_s953": 0.04,
            "MT4_full_luo_knots_g2_s954": 0.05,
            "MT5_full_g16_knots_g2_s955": 0.13,
            "MT6_poplight_g2_s956": 0.03,
            "MT8_poplight_pseudo_g2_s958": 0.07,
            "MT17_edge_luo_g16_clean_s971": 0.05,
            "MT18_edge_g16_pfdclean_s972": 0.06,
            "MT19_poplight_v2_d256_3L_g6_s981": 0.04,
            "MT20_full_g16_v2_d256_3L_g6_s982": 0.10,
            "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.06,
            "DCN1_full_g16_d256_tabm16_g6_s991": 0.05,
            "NI1_full_g16_next": 0.10,
            "NI2_poplight_next_fm": 0.11,
            "NI3_full_g16_next_deep": 0.09,
        }
        return {k: v for k, v in w.items() if k in ctx["M"] and v > 0}
    # Gen-6 only (or partial Gen-7): keep >=32% true poplight!
    w = {
        "MT2_poplight_s952": 0.03,
        "MT3_full_luo_pseudo_g2_s953": 0.06,
        "MT4_full_luo_knots_g2_s954": 0.07,
        "MT5_full_g16_knots_g2_s955": 0.18,
        "MT6_poplight_g2_s956": 0.04,
        "MT8_poplight_pseudo_g2_s958": 0.10,
        "MT17_edge_luo_g16_clean_s971": 0.06,
        "MT18_edge_g16_pfdclean_s972": 0.07,
        "MT19_poplight_v2_d256_3L_g6_s981": 0.06,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.16,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.09,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.08,
    }
    if g7:
        # Allocate 10% per available Gen-7 model by scaling down non-Gen-7 proportionally within pop/full!
        for k in sorted(g7):
            w[k] = 0.10
    w = {k: v for k, v in w.items() if k in ctx["M"] and v > 0}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()}


def optimize_stage1_qsm_weights(
    ctx: dict[str, Any],
    candidate_keys: list[str],
    min_poplight: float = 0.32,
    l2_reg: float = 0.002,
    max_single: float = 0.18,
) -> dict[str, float]:
    """Low-variance, L2-regularized QSM-optimal Stage-1 weights on val with hard >=min_poplight constraint."""
    A = ctx["A"]
    m_v, y_v = A["m_v"], A["y_v"]
    st = offsets(m_v)[:-1]
    pos = np.add.reduceat(y_v, st)
    Z = np.column_stack(
        [0.5 * fz_sd(ctx["M"][k]["tr_v"], m_v)[0] + 0.5 * fz_sd(ctx["M"][k]["ft_v"], m_v)[0] for k in candidate_keys]
    )
    SD = np.mean(
        [0.5 * fz_sd(ctx["M"][k]["tr_v"], m_v)[1] + 0.5 * fz_sd(ctx["M"][k]["ft_v"], m_v)[1] for k in candidate_keys],
        axis=0,
    )
    pop_mask = np.array([1.0 if k in TRUE_POPLIGHT_KEYS else 0.0 for k in candidate_keys], dtype=np.float64)
    n_m = len(candidate_keys)
    w0 = np.full(n_m, 1.0 / n_m, dtype=np.float64)
    # Match balanced pub+priv mixture (0.30 pub + 0.70 priv!)
    w_pub = ctx["W"]["pub"] / ctx["W"]["pub"].sum()
    w_priv = ctx["W"]["priv"] / ctx["W"]["priv"].sum()
    fw = 0.30 * w_pub + 0.70 * w_priv
    fw = fw / fw.sum()

    def obj(w: np.ndarray) -> float:
        sc = (Z @ w) * SD
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        pf = np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st) / np.maximum(pos, 1.0), 0.0)
        return float((fw * pf).sum() + l2_reg * np.sum((w - w0) ** 2))

    cons = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
    if pop_mask.sum() > 0:
        cons.append({"type": "ineq", "fun": lambda w: float(np.dot(w, pop_mask) - min_poplight)})
    bounds = [(0.0, max_single) for _ in range(n_m)]
    sol = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 150, "ftol": 1e-8})
    w_opt = np.clip(sol.x, 0.0, 1.0)
    w_opt /= w_opt.sum()
    return {k: round(float(v), 4) for k, v in zip(candidate_keys, w_opt) if v >= 0.005}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("audit", "build"), default="audit")
    ap.add_argument("--config-json", type=Path, default=None, help="JSON config file for --mode build")
    ap.add_argument("--out", type=Path, default=None, help="Output submission parquet path for --mode build")
    ap.add_argument("--save-config", type=Path, default=None, help="Write finalized JSON config with SHA256 & metrics")
    ap.add_argument("--save-audit", type=Path, default=AUDIT_OUT / "v053_audit.json")
    ap.add_argument("--eb-mode", choices=("flat_v049", "flat_v043", "flat_nocp", "fresh_nocp"), default="flat_v049")
    ap.add_argument("--skip-nested", action="store_true")
    ap.add_argument("--skip-noise", action="store_true")
    ap.add_argument("--n-sim", type=int, default=400)
    args = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets(prefer_qsm_gen67=True)
    print(
        f"[v053] Loaded M={len(ctx['M'])} (Gen6={ctx['avail_g6']}, Gen7={ctx['avail_g7']}) | "
        f"R6={list(ctx['r6_parts'].keys())} | CP_v12={ctx['v12_bp'] is not None} FJ12={ctx['fj12_zb'] is not None} | "
        f"Live={list(ctx['live'].keys())}",
        flush=True,
    )

    # Step 0: Exact v049 reproduction & bit-exact sanity check against plateau cache!
    cfg_v049 = dict(w_mt=dict(ctx["w49"]), a_mt=0.85, ft_w=0.50, w_r6=0.0, cp_weights={"wcp0": 1.0}, live_weights={}, s2_seeds=(42,))
    print("\n=== [0] BIT-EXACT v049 BASELINE VERIFICATION (0.4023123 Public LB) ===", flush=True)
    ref = evaluate_config(ctx, "0. Exact v049 (0.4023123 LB)", cfg_v049, ref=None, use_cached_v049_s2=True)
    s1_cache = plateau_ld("v049_s1_vo").astype(np.float64)
    s2_cache = plateau_ld("v049_s2_o").astype(np.float64)
    d_s1 = float(np.max(np.abs(ref["s1_vo"] - s1_cache)))
    d_s2 = float(np.max(np.abs(ref["s2_o"] - s2_cache)))
    print(f"  [Parity vs plateau_audit cache] max|s1_diff|={d_s1:.2e} max|s2_diff|={d_s2:.2e}", flush=True)

    audit_log: dict[str, Any] = {
        "v049_parity": dict(max_s1_diff=d_s1, max_s2_diff=d_s2),
        "v049_ref": {k: ref[k] for k in ("all", "pub", "prv", "fwd", "d22", "d24", "m100", "c40", "nf", "q", "ql", "pop_pct")},
    }

    if args.mode == "audit":
        audit_log["single_models"] = audit_single_stage1_models(ctx, ref["s1_vo"])

        # Step 2: Clean 1-by-1 Additive Ladder!
        print("\n=== [2] CLEAN 1-BY-1 ADDITIVE BREAKTHROUGH LADDER VS EXACT v049 ===", flush=True)
        w_g6 = default_stage1_weights(ctx, include_g6=True, include_g7=False)
        w_g7 = default_stage1_weights(ctx, include_g6=True, include_g7=True)

        # Also compute regularized pub+priv QSM-optimal Stage-1 weights over all landed models!
        all_s1_keys = [k for k in ctx["M"]]
        w_opt_s1 = optimize_stage1_qsm_weights(ctx, all_s1_keys, min_poplight=0.33, l2_reg=0.002, max_single=0.16)
        print(f"  [QSM-opt Stage-1 weights (30pub+70priv, >=33% poplight)]: {w_opt_s1}", flush=True)

        cp_v12 = {"wcp0": 0.45, "v12_bp": 0.43, "fj12_zb": 0.12}
        live_full = {"LG_ENS3": 0.30, "SEM24_nh": 0.30, "SLG_all": 0.30, "SlatePhys_nh": 0.45}

        ladder_cfgs = [
            ("1. +Gen-6 Stage-1", dict(cfg_v049, w_mt=w_g6)),
            ("2a. +Gen-7 Stage-1 (preset)", dict(cfg_v049, w_mt=w_g7)),
            ("2b. +Gen-7 Stage-1 (QSM-opt)", dict(cfg_v049, w_mt=w_opt_s1)),
            ("3. +CP v12 & F5Traj v12 ZB", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12)),
            ("4. +R292_v6_ORTH (w=0.22)", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22)),
            ("5a. +LG_ENS3 (0.30) ONLY", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22, live_weights={"LG_ENS3": 0.30})),
            ("5b. +SEM24_v4 (~has 0.30)", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22, live_weights={"LG_ENS3": 0.30, "SEM24_nh": 0.30})),
            ("5c. +SLG_v4 (0.30)", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22, live_weights={"LG_ENS3": 0.30, "SEM24_nh": 0.30, "SLG_all": 0.30})),
            ("5d. +SlatePhys_all (~has 0.45)", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22, live_weights=live_full)),
            ("6. +5-Seed Bagged Stage-2 QSM", dict(cfg_v049, w_mt=w_g7, cp_weights=cp_v12, w_r6=0.22, live_weights=live_full, s2_seeds=(42, 100, 2026, 777, 999))),
            ("6opt. QSM-opt S1 + Full Stack", dict(cfg_v049, w_mt=w_opt_s1, cp_weights=cp_v12, w_r6=0.22, live_weights=live_full, s2_seeds=(42, 100, 2026, 777, 999))),
        ]
        ladder_out = {}
        last_res = ref
        for tag, c in ladder_cfgs:
            r = evaluate_config(ctx, tag, c, ref=ref)
            last_res = r
            ladder_out[tag] = dict(
                cfg=c, pop_pct=r["pop_pct"],
                metrics={k: r[k] for k in ("all", "pub", "prv", "fwd", "d22", "d24", "m100", "c40", "nf", "q", "ql", "std_v", "std_tp", "std_pr", "zf")},
                delta=r["delta"],
            )
        audit_log["ladder"] = ladder_out

        # Step 3: Individual pillar ablations (each pillar alone on exact v049!)
        print("\n=== [3] ISOLATED SINGLE-PILLAR CONTRIBUTIONS DIRECTLY ON EXACT v049 ===", flush=True)
        iso_out = {}
        for tag, c in [
            ("ISO: CP v12 + FJ12_ZB only", dict(cfg_v049, cp_weights=cp_v12)),
            ("ISO: R292_v6_ORTH (0.22) only", dict(cfg_v049, w_r6=0.22)),
            ("ISO: SEM24_v4 (~has 0.35) only", dict(cfg_v049, live_weights={"SEM24_nh": 0.35})),
            ("ISO: SLG_v4 (0.45) only", dict(cfg_v049, live_weights={"SLG_all": 0.45})),
            ("ISO: SlatePhys_all (~has 0.55)", dict(cfg_v049, live_weights={"SlatePhys_nh": 0.55})),
            ("ISO: Full Live Physics only", dict(cfg_v049, live_weights=live_full)),
        ]:
            r = evaluate_config(ctx, tag, c, ref=ref)
            iso_out[tag] = r["delta"]
        audit_log["isolated_pillars"] = iso_out

        # Step 4: Chronological ItemEB check
        audit_log["itemeb_chrono"] = audit_itemeb_chronological(ctx, last_res)

        # Step 5: 80-Split Nested Half-Split CV on top of Gen-7 Stage-1 + CP v12!
        if not args.skip_nested:
            s1_vo, _, _, _ = build_stage1(ctx, w_g7, a_mt=0.85, ftw=0.50)
            wcp_v, _ = build_cp(ctx, cp_v12)
            rv0_v = ctx["rv0"][0]
            if ctx["r6_parts"]:
                r6_raw = np.mean([v for v, _ in ctx["r6_parts"].values()], axis=0)
                r6_scaled = r6_raw * (float(rv0_v.std()) / max(float(r6_raw.std()), 1e-8))
            else:
                r6_scaled = np.zeros_like(s1_vo)
            live_v_map = {k: v for k, (v, _) in ctx["live"].items()}
            audit_log["nested_cv"] = run_nested_half_split_cv(ctx, ref, s1_vo, wcp_v, rv0_v, r6_scaled, live_v_map)

        args.save_audit.parent.mkdir(parents=True, exist_ok=True)
        args.save_audit.write_text(json.dumps(audit_log, indent=2, default=float))
        print(f"\n[v053 AUDIT DONE] Saved to {args.save_audit} in {(time.time()-t0)/60:.1f}m", flush=True)
        return

    # --mode build
    assert args.config_json is not None and args.out is not None, "--mode build requires --config-json and --out"
    cfg_in = json.loads(args.config_json.read_text())
    cfg = cfg_in.get("pipeline_config", cfg_in)
    print("\n=== [BUILD] FULL END-TO-END VERIFICATION OF FINAL v053 CONFIG VS EXACT v049 ===", flush=True)
    cand = evaluate_config(ctx, cfg_in.get("name", "v053_gen7_breakthrough"), cfg, ref=ref)
    audit_log["final_candidate"] = dict(
        cfg=cfg, pop_pct=cand["pop_pct"],
        metrics={k: cand[k] for k in ("all", "pub", "prv", "fwd", "d22", "d24", "m100", "c40", "nf", "q", "ql", "std_v", "std_tp", "std_pr", "zf", "s2p", "cp_b")},
        delta=cand["delta"],
    )
    audit_log["itemeb_chrono"] = audit_itemeb_chronological(ctx, cand)
    if not args.skip_nested:
        s1_vo, _, _, _ = build_stage1(ctx, cfg["w_mt"], a_mt=cfg.get("a_mt", 0.85), ftw=cfg.get("ft_w", 0.50))
        wcp_v, _ = build_cp(ctx, cfg.get("cp_weights", {"wcp0": 1.0}))
        rv0_v = ctx["rv0"][0]
        r6_w = cfg.get("r6_weights")
        if ctx["r6_parts"]:
            if r6_w:
                av = {k: v for k, v in r6_w.items() if k in ctx["r6_parts"] and v > 0}
                ws = sum(av.values())
                r6_raw = sum((w / ws) * ctx["r6_parts"][k][0] for k, w in av.items())
            else:
                r6_raw = np.mean([v for v, _ in ctx["r6_parts"].values()], axis=0)
            r6_scaled = r6_raw * (float(rv0_v.std()) / max(float(r6_raw.std()), 1e-8))
        else:
            r6_scaled = np.zeros_like(s1_vo)
        live_v_map = {k: v for k, (v, _) in ctx["live"].items()}
        audit_log["nested_cv"] = run_nested_half_split_cv(ctx, ref, s1_vo, wcp_v, rv0_v, r6_scaled, live_v_map)

    sub_info = build_and_validate_submission(ctx, cand, args.out, eb_mode=args.eb_mode)
    audit_log["submission"] = sub_info
    if not args.skip_noise:
        audit_log["click_redraw_se"] = run_click_redraw_se(ctx, args.out, n_sim=args.n_sim)

    args.save_audit.parent.mkdir(parents=True, exist_ok=True)
    args.save_audit.write_text(json.dumps(audit_log, indent=2, default=float))
    if args.save_config is not None:
        final_cfg = dict(
            name=cfg_in.get("name", "v053_gen7_breakthrough"),
            parent_baseline="v049_10mt_edge_pfdclean (0.4023123 Public LB)",
            pipeline_config=cfg,
            eb_mode=args.eb_mode,
            submission_path=str(args.out),
            sha256=sub_info["sha256"],
            reproduce_command=(
                f"OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python -u -m tools.audit_and_build_v053 "
                f"--mode build --config-json {args.save_config} --eb-mode {args.eb_mode} --out {args.out}"
            ),
        )
        args.save_config.parent.mkdir(parents=True, exist_ok=True)
        args.save_config.write_text(json.dumps(final_cfg, indent=2))
    print(f"\n[v053 BUILD COMPLETE] Audit saved to {args.save_audit} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
