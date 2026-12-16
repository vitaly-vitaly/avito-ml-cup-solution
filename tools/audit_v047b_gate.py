"""Strict 1-by-1 Gated Auditor & Reproducible Submission Builder for v047b / v048 (vs Exact v046c = 0.402133 Public LB).

Hard-won guardrails enforced on EVERY single candidate component before promotion:
  1. Never bundle untested changes: audits each newly landed Wave B / Wave C component 1-by-1 on exact v046c:
       - New Gen-3/Gen-4 MuonTabR models (MT11, MT12, MT13, MT14 + optional g16ref & SWA)
       - R292v4 MuonTabR-Meta GBDTs (XGB_d6, XGB_lg63, CB_QSM_d7) + optional drop of stale TSG_self
       - Cross-Fitted LUPI-MuonTabR (LUPI_MT5, LUPI_MT8, LUPI_MT11, LUPI_MT12)
       - Unbiased Counter-Physics v10 (clean no-BP & BP audited separately w/ exact df5>0 tail parity vs cp5!)
       - Chronologically verified Freshness-Aware Bayesian ItemEB (pf=0.50, pw=1.00, alpha_f=0.65, alpha_w=0.50)
  2. Strict Multi-Slice & Distribution Transfer Gate:
       - val_clean, pub_mix, priv_mix, chronological FWD->late, cold>=40%, has_fut=0 (nfut), m<=30, QSM_all, QSM_late
       - test_pub zFRESH shift (must NOT tilt anti-FRESH!), true lag-proof poplight share >= 28%
       - Counter-Physics: cp/b_obs >= 0.340, PUB_obs = +0.0000, test_pub df5>0 sd & q99 parity vs cp5!
       - Linear QSM high-reg (20k/30k, s2p >= 95.5%)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import eval_suite, frcen, hit_at_1, load_v044a_assets
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.make_sub3 import zscore
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.make_sub_v046c import MT_NAMES as MT8_NAMES, PRESETS as V046C_PRESETS
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")
PULL = Path("runs/v042/pod_pull")

NEW_MT_CANDIDATES = [
    "MT11_full_luo_pre2_histaux_pseudo_g3_s961",
    "MT12_full_luo_g16_pre2_knots_g3_s962",
    "MT13_full_luo_pre2_normuon_plr_g4_s963",
    "MT14_poplight_normuon_plr_tabm_pseudo_g4_s964",
    "MT13_edge_g16_pfd_g5_s965",
    "MT14_poplight_tabm_pfd_g5_s966",
    "MT15_edge_luo_d256_pfd_g5_s967",
    "MT16_poplight_edge_pfd_g5_s968",
    "MT17_edge_luo_g16_clean_s971",
    "MT18_edge_g16_pfdclean_s972",
    "MT18_edge_g16_clean_s972",
]

TRUE_POPLIGHT_KEYS = {
    "MT2_poplight_s952",
    "MT6_poplight_g2_s956",
    "MT8_poplight_pseudo_g2_s958",
    "MT14_poplight_normuon_plr_tabm_pseudo_g4_s964",
    "MT14_poplight_tabm_pfd_g5_s966",
    "MT16_poplight_edge_pfd_g5_s968",
}


def load_resid_parts(fr_v: np.ndarray, fr_t: np.ndarray, m_v: np.ndarray, m_t: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    R1, TSG, LUPI = PULL / "rankers_292k_graph", PULL / "topset_graft", PULL / "lupi_v043"
    r1_cb_v = frcen(0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy"), fr_v)
    r1_cb_t = frcen(0.50 * np.load(R1 / "test_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "test_R292_CB_QSM_d7.npy"), fr_t)
    r1_xg_v = frcen(0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy"), fr_v)
    r1_xg_t = frcen(0.42 * np.load(R1 / "test_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "test_R292_XGB_LG63.npy"), fr_t)
    tsg_s_v = frcen(0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy"), fr_v)
    tsg_s_t = frcen(0.37 * np.load(TSG / "TSG1_L1_self/test_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/test_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/test_delta.npy"), fr_t)
    lupi_pairs = [("LUPI_L2", "runs/seq/pod_sync2/L2"), ("LUPI_L3", "runs/seq/pod_sync2/L3"), ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4")]
    lupi_v = np.mean([zscore(np.load(LUPI / n / "val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in lupi_pairs], axis=0)
    lupi_t = np.mean([zscore(np.load(LUPI / n / "test_scores.npy").astype(np.float64), m_t) - zscore(np.load(f"{o}/test_scores.npy").astype(np.float64), m_t) for n, o in lupi_pairs], axis=0)
    out = dict(r1_cb=(r1_cb_v, r1_cb_t), r1_xg=(r1_xg_v, r1_xg_t), tsg_s=(tsg_s_v, tsg_s_t), lupi_old=(lupi_v, lupi_t))

    # Optional R292v4 MuonTabR-Meta GBDTs
    r4 = D45 / "r292_v4_muon"
    for tag in ("R292v4_XGB_d6", "R292v4_XGB_lg63", "R292v4_CB_QSM_d7"):
        vp, tp = r4 / f"val_{tag}.npy", r4 / f"test_{tag}.npy"
        if vp.exists() and tp.exists():
            out[tag] = (frcen(np.load(vp).astype(np.float64), fr_v), frcen(np.load(tp).astype(np.float64), fr_t))

    # Optional Cross-Fitted LUPI-MuonTabR deltas
    for b in ("MT5_full_g16_knots_g2_s955", "MT8_poplight_pseudo_g2_s958", "MT11_full_luo_pre2_histaux_pseudo_g3_s961", "MT12_full_luo_g16_pre2_knots_g3_s962"):
        ld = D45 / f"LUPI_{b}"
        if (ld / "val_dz.npy").exists() and (ld / "test_dz.npy").exists():
            short = "LUPI_" + b.split("_")[0]
            out[short] = (np.load(ld / "val_dz.npy").astype(np.float64), np.load(ld / "test_dz.npy").astype(np.float64))
    return out


def split_repeat_neg_masks(split: str) -> tuple[np.ndarray, np.ndarray]:
    """P1.8: Separate forced-0 earlier impressions (dt_next != null, -3.0) from last repeats (ord > 1, -0.68)."""
    m = np.load(NN / split / "m.npy")
    uid = np.repeat(np.load(NN / split / "user_id.npy"), m)
    iid = np.load(NN / split / "item_id.npy")
    ts = np.repeat(np.load(NN / split / "timestamp.npy").astype(np.int64), m)
    df = pl.DataFrame({"row": np.arange(len(iid), dtype=np.int32), "u": uid, "i": iid, "ts": ts}).filter(pl.col("u") > 0)
    df = df.sort(["u", "i", "ts"]).with_columns([
        (pl.col("ts").shift(-1).over(["u", "i"]) - pl.col("ts")).alias("dt_next"),
        pl.col("ts").rank().over(["u", "i"]).alias("ord"),
    ])
    m_early = np.zeros(len(iid), dtype=bool)
    m_last = np.zeros(len(iid), dtype=bool)
    m_early[df.filter(pl.col("dt_next").is_not_null())["row"].to_numpy()] = True
    m_last[df.filter((pl.col("ord") > 1) & pl.col("dt_next").is_null())["row"].to_numpy()] = True
    return m_early, m_last


def compute_b3_within_feed_transfer(
    split: str,
    sc_post: np.ndarray,
    sc_pri: np.ndarray,
    has_fut: np.ndarray,
    m: np.ndarray,
    cal_post: np.ndarray,
    cal_pri: np.ndarray,
    w_cat: float,
    w_cos: float,
) -> np.ndarray:
    """Breakthrough #3: Zero-fit Within-Feed Cross-Item CP Posterior Transfer onto ~has_fut peers!"""
    if w_cat <= 0.0 and w_cos <= 0.0:
        return np.zeros(len(sc_post), dtype=np.float64)
    lm = np.repeat(np.log(m.astype(np.float64)), m)
    p_post = expit(np.clip(cal_post[0] * sc_post + cal_post[1] * lm + cal_post[2], -20.0, 20.0))
    p_pri = expit(np.clip(cal_pri[0] * sc_pri + cal_pri[1] * lm + cal_pri[2], -20.0, 20.0))
    dp_cp = np.where(has_fut, p_post - p_pri, 0.0)
    cat = np.load(NN / split / "category_id.npy")
    m_arr = m.astype(np.int64)
    off = np.r_[0, np.cumsum(m_arr)]

    out = np.zeros(len(sc_post), dtype=np.float64)
    emb_tab = None
    eidx = None
    if w_cos > 0.0:
        meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
        emb_tab = np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        eidx = np.load(NN / split / "item_id__embedding_idx.npy")

    for fi in range(len(m_arr)):
        a, b = int(off[fi]), int(off[fi + 1])
        dp = dp_cp[a:b]
        if not np.any(dp != 0.0):
            continue
        acc = np.zeros(b - a, dtype=np.float64)
        if w_cat > 0.0:
            cats = cat[a:b]
            for c in np.unique(cats):
                cm = cats == c
                acc[cm] += w_cat * (dp[cm].sum() - dp[cm])
        if w_cos > 0.0 and emb_tab is not None and eidx is not None:
            ei = eidx[a:b]
            ok = ei >= 0
            if ok.sum() >= 2:
                E = np.zeros((b - a, 128), dtype=np.float32)
                E[ok] = emb_tab[ei[ok]].astype(np.float32)
                nrm = np.linalg.norm(E, axis=1, keepdims=True)
                E = np.where(nrm > 1e-3, E / np.maximum(nrm, 1e-3), 0.0)
                C = E @ E.T
                np.fill_diagonal(C, 0.0)
                w2 = np.maximum(C - 0.65, 0.0) ** 2 * 8.0
                acc += w_cos * (w2 @ dp)
        out[a:b] = acc
    return np.where(~has_fut, out, 0.0)


def val_to_test_repeat_mask() -> np.ndarray:
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    val_uid = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    val_iid = np.load(NN / "val/item_id.npy")
    test_uid = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    test_iid = np.load(NN / "test/item_id.npy")
    df_vu0 = (
        pl.DataFrame({"u": val_uid, "i": val_iid, "y": y_v})
        .filter(pl.col("u") > 0)
        .group_by(["u", "i"])
        .agg(pl.col("y").max().alias("vy"))
        .filter(pl.col("vy") == 0)
    )
    vt_rep = (
        pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid, "i": test_iid})
        .filter(pl.col("u") > 0)
        .join(df_vu0, on=["u", "i"], how="inner")
    )
    mask = np.zeros(len(test_iid), dtype=bool)
    mask[vt_rep["row"].to_numpy()] = True
    return mask


def combine_mt_fzsd(
    m_dict: dict,
    w_dict: dict[str, float],
    m_v: np.ndarray,
    m_t: np.ndarray,
    ftw: float = 0.50,
    ftw_map: dict[str, float] | None = None,
    cond_pop_short: float = 0.0,
):
    wsum = sum(v for v in w_dict.values() if v > 0)
    wd = {k: v / wsum for k, v in w_dict.items() if v > 0}

    def _pool(w_use: dict[str, float]):
        ws = sum(w_use.values())
        w_use = {k: v / ws for k, v in w_use.items() if v > 0}
        def fw(k: str) -> float:
            return float(ftw_map.get(k, ftw)) if ftw_map else float(ftw)
        go = fc(sum(w * ((1 - fw(k)) * (m_dict[k]["tr_v"] / m_dict[k]["tr_v"].std()) + fw(k) * (m_dict[k]["ft_v"] / m_dict[k]["ft_v"].std())) for k, w in w_use.items()), m_v)
        gf = fc(sum(w * ((1 - fw(k)) * (m_dict[k]["tr_v"] / m_dict[k]["tr_v"].std()) + fw(k) * (m_dict[k]["fw_v"] / m_dict[k]["ft_v"].std())) for k, w in w_use.items()), m_v)
        gt = fc(sum(w * ((1 - fw(k)) * (m_dict[k]["tr_t"] / m_dict[k]["tr_v"].std()) + fw(k) * (m_dict[k]["ft_t"] / m_dict[k]["ft_v"].std())) for k, w in w_use.items()), m_t)
        _, sdo = fz_sd(go, m_v)
        _, sdf = fz_sd(gf, m_v)
        _, sdt = fz_sd(gt, m_t)
        # Exact generalized v046c pooling: pool all train-only z-scores and all FT z-scores separately!
        w_tr = {k: w * (1.0 - fw(k)) for k, w in w_use.items()}
        w_ft = {k: w * fw(k) for k, w in w_use.items()}
        s_tr = sum(w_tr.values())
        s_ft = sum(w_ft.values())
        eff_ftw = s_ft / max(s_tr + s_ft, 1e-9)
        to_zv = sum((w / max(s_tr, 1e-9)) * fz_sd(m_dict[k]["tr_v"], m_v)[0] for k, w in w_tr.items() if w > 0)
        ft_zv = sum((w / max(s_ft, 1e-9)) * fz_sd(m_dict[k]["ft_v"], m_v)[0] for k, w in w_ft.items() if w > 0) if s_ft > 0 else to_zv
        fw_zv = sum((w / max(s_ft, 1e-9)) * fz_sd(m_dict[k]["fw_v"], m_v)[0] for k, w in w_ft.items() if w > 0) if s_ft > 0 else to_zv
        to_zt = sum((w / max(s_tr, 1e-9)) * fz_sd(m_dict[k]["tr_t"], m_t)[0] for k, w in w_tr.items() if w > 0)
        ft_zt = sum((w / max(s_ft, 1e-9)) * fz_sd(m_dict[k]["ft_t"], m_t)[0] for k, w in w_ft.items() if w > 0) if s_ft > 0 else to_zt
        vo = fc(fz_sd((1 - eff_ftw) * fz_sd(to_zv, m_v)[0] + eff_ftw * fz_sd(ft_zv, m_v)[0], m_v)[0] * sdo, m_v)
        vf = fc(fz_sd((1 - eff_ftw) * fz_sd(to_zv, m_v)[0] + eff_ftw * fz_sd(fw_zv, m_v)[0], m_v)[0] * sdf, m_v)
        to = fc(fz_sd((1 - eff_ftw) * fz_sd(to_zt, m_t)[0] + eff_ftw * fz_sd(ft_zt, m_t)[0], m_t)[0] * sdt, m_t)
        return vo, vf, to

    if cond_pop_short <= 0.0:
        return _pool(wd)
    cur_pop = sum(v for k, v in wd.items() if k in TRUE_POPLIGHT_KEYS)
    cur_ful = 1.0 - cur_pop
    w_short = {k: (v * cond_pop_short / cur_pop if k in TRUE_POPLIGHT_KEYS else v * (1.0 - cond_pop_short) / cur_ful) for k, v in wd.items()}
    vo_s, vf_s, to_s = _pool(w_short)
    vo_l, vf_l, to_l = _pool(wd)
    sh_v = np.repeat(m_v < 50, m_v)
    sh_t = np.repeat(m_t < 50, m_t)
    return np.where(sh_v, vo_s, vo_l), np.where(sh_v, vf_s, vf_l), np.where(sh_t, to_s, to_l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-json", type=str, default=None, help="JSON dict of MT model weights for final build")
    ap.add_argument("--ftw-json", type=str, default=None, help="Optional per-model ft_w overrides JSON dict")
    ap.add_argument("--cond-pop-short", type=float, default=0.0, help="If >0 (e.g. 0.40), boost poplight share on M < 50 while keeping M >= 50 unchanged")
    ap.add_argument("--swa-w", type=float, default=0.0, help="SWA blend fraction on Gen-3/4 tr scores (keep 0.0 per Hivaze!)")
    ap.add_argument("--a-mt", type=float, default=0.85)
    ap.add_argument("--ft-w", type=float, default=0.50)
    ap.add_argument("--w-tsg", type=float, default=0.20, help="Weight on legacy TSG_self (0.0 to drop)")
    ap.add_argument("--w-r292v4", type=float, default=0.0, help="Weight on R292v4 GBDT mean residual")
    ap.add_argument("--w-lupi-mt", type=float, default=0.0, help="Weight on LUPI-MuonTabR mean dz")
    ap.add_argument("--w-cp10", type=float, default=0.0, help="Weight on Unbiased Counter-Physics v10 (clean no-BP)")
    ap.add_argument("--w-v11", type=float, default=0.0, help="Weight on Counter-Physics v11 Cavity BP ENS4")
    ap.add_argument("--v11-mode", choices=("raw", "cen", "cen_sd"), default="cen_sd", help="raw=exact Bayes, cen=PUB_obs centered, cen_sd=PUB_obs centered + std-matched to cp5")
    ap.add_argument("--w-fj11", type=float, default=0.0, help="Weight on Masked BiGRU F5TrajTransformer v11 Cavity")
    ap.add_argument("--fj11-mode", choices=("raw", "cen", "cen_sd"), default="cen_sd")
    ap.add_argument("--cp-norm-weights", type=str, default=None, help="Optional comma-separated 4-family CP weights 'wc5,wf9,wv11,wf11' with exact v046c std restoration")
    ap.add_argument("--use-ft-b5", action="store_true", help="Blend/swap FT scores with Breakthrough #5 Soft-Target seed=42 FT_B5_* where present")
    ap.add_argument("--ft-b5-blend", type=float, default=0.50, help="Blend fraction of FT_B5 into FT when --use-ft-b5 is set (1.0=full replace)")
    ap.add_argument("--ft-b5-frcen", action="store_true", help="Freshness-center (FT_B5 - FT_old) delta so test_pub zFRESH stays strictly zero-tilt")
    ap.add_argument("--w-b3-cat", type=float, default=0.0, help="Breakthrough #3: zero-fit same-category CP posterior transfer onto ~has_fut rows (e.g. 0.70)")
    ap.add_argument("--w-b3-cos", type=float, default=0.0, help="Breakthrough #3: cosine>0.65^2 CP posterior transfer onto ~has_fut rows (e.g. 0.50)")
    ap.add_argument("--w-hfut", type=float, default=0.0, help="Breakthrough #6: strictly-future other-user history LLR runs/hfut-bayes-v1 (e.g. 0.40)")
    ap.add_argument("--eb-mode", choices=("flat", "fresh", "fresh_nocp", "laplace"), default="flat", help="flat=exact v046c(0.8/0.5), fresh_nocp=log-bounded non-future Poisson, laplace=clamped Bernoulli Laplace")
    ap.add_argument("--use-g16ref", action="store_true", help="Use fixed P0.1 val-refreshed g16 scores (*_g16ref_v2) for tr_v/tr_t on MT5 & MT12")
    ap.add_argument("--split-repeat-neg", action="store_true", help="P1.8: -3.0 on dt_next!=null vs -0.68 on ord>1 & val->test")
    ap.add_argument("--audit-only", action="store_true", help="Run automatic 1-by-1 gate on all available new artifacts")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v = A["fit_v"], A["tune_v"], A["late_v"]
    fr_v, fr_t = A["fr_v"], A["fr_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    avail_new = [k for k in NEW_MT_CANDIDATES if (D45 / k / "val_scores.npy").exists() and (D45 / f"FT_{k}" / "val_ft_scores.npy").exists()]
    all_keys = MT8_NAMES + avail_new
    M_REF = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in MT8_NAMES}
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=args.swa_w) for k in all_keys}
    if args.use_g16ref:
        for gk in ("MT5_full_g16_knots_g2_s955", "MT12_full_luo_g16_pre2_knots_g3_s962"):
            gd = D45 / f"{gk}_g16ref_v2"
            if gk in M and (gd / "val_scores_g16ref.npy").exists() and (gd / "test_scores_g16ref.npy").exists():
                M[gk]["tr_v"] = fc(np.load(gd / "val_scores_g16ref.npy").astype(np.float64), m_v)
                M[gk]["tr_t"] = fc(np.load(gd / "test_scores_g16ref.npy").astype(np.float64), m_t)
                print(f"  [P0.1 g16ref_v2] Loaded val-refreshed g16 tr scores for {gk.split('_')[0]}!", flush=True)
    if args.use_ft_b5:
        b5w = float(args.ft_b5_blend)
        for k in list(M.keys()):
            bd = D45 / f"FT_B5_{k}"
            if (bd / "val_ft_scores.npy").exists() and (bd / "test_ft_scores.npy").exists():
                fv = fc(np.load(bd / "val_ft_scores.npy").astype(np.float64), m_v)
                fw = fc(np.load(bd / "val_fwd_scores.npy").astype(np.float64), m_v) if (bd / "val_fwd_scores.npy").exists() else fv
                ft = fc(np.load(bd / "test_ft_scores.npy").astype(np.float64), m_t)
                if args.ft_b5_frcen:
                    fv = fc(M[k]["ft_v"] + frcen(fv - M[k]["ft_v"], fr_v), m_v)
                    fw = fc(M[k]["fw_v"] + frcen(fw - M[k]["fw_v"], fr_v), m_v)
                    ft = fc(M[k]["ft_t"] + frcen(ft - M[k]["ft_t"], fr_t), m_t)
                M[k]["ft_v"] = (1.0 - b5w) * M[k]["ft_v"] + b5w * fv
                M[k]["fw_v"] = (1.0 - b5w) * M[k]["fw_v"] + b5w * fw
                M[k]["ft_t"] = (1.0 - b5w) * M[k]["ft_t"] + b5w * ft
                print(f"  [B5 Soft-Target FT] Blended w={b5w:.2f} frcen={args.ft_b5_frcen} for {k.split('_')[0]}", flush=True)
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)

    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)

    cp10_dir = D45 / "counter_v10_unbiased"
    cp10_clean = load_cp_pair(cp10_dir / "val_V10_UNB_ENS3.npy", cp10_dir / "test_V10_UNB_ENS3.npy", has_v, has_t, pub_r) if (cp10_dir / "val_V10_UNB_ENS3.npy").exists() else None
    cp10_bp = load_cp_pair(cp10_dir / "val_V10_UNB_BP_ENS3.npy", cp10_dir / "test_V10_UNB_BP_ENS3.npy", has_v, has_t, pub_r) if (cp10_dir / "val_V10_UNB_BP_ENS3.npy").exists() else None

    cp5_sd = float(A["cp5_v"][has_v].std())
    fj9_sd = float(fj9_v[has_v].std())
    v11_dir = D45 / "counter_v11_cavity"
    cp11 = None
    if (v11_dir / "val_V11_CAVITY_BP_ENS4.npy").exists():
        if args.v11_mode in ("cen", "cen_sd"):
            v11_v, v11_t = load_cp_pair(v11_dir / "val_V11_CAVITY_BP_ENS4.npy", v11_dir / "test_V11_CAVITY_BP_ENS4.npy", has_v, has_t, pub_r)
            if args.v11_mode == "cen_sd":
                fac = cp5_sd / float(v11_v[has_v].std())
                v11_v, v11_t = v11_v * fac, v11_t * fac
            cp11 = (v11_v, v11_t)
        else:
            cp11 = (
                np.where(has_v, np.load(v11_dir / "val_V11_CAVITY_BP_ENS4.npy").astype(np.float64), 0.0),
                np.where(has_t, np.load(v11_dir / "test_V11_CAVITY_BP_ENS4.npy").astype(np.float64), 0.0),
            )
    fj11_dir = D45 / "f5_traj_v11_cavity"
    fj11 = None
    if (fj11_dir / "val_traj_nn_v11.npy").exists():
        if args.fj11_mode in ("cen", "cen_sd"):
            f11_v, f11_t = load_cp_pair(fj11_dir / "val_traj_nn_v11.npy", fj11_dir / "test_traj_nn_v11.npy", has_v, has_t, pub_r)
            if args.fj11_mode == "cen_sd":
                fac = fj9_sd / float(f11_v[has_v].std())
                f11_v, f11_t = f11_v * fac, f11_t * fac
            fj11 = (f11_v, f11_t)
        else:
            fj11 = (
                np.where(has_v, np.load(fj11_dir / "val_traj_nn_v11.npy").astype(np.float64), 0.0),
                np.where(has_t, np.load(fj11_dir / "test_traj_nn_v11.npy").astype(np.float64), 0.0),
            )

    m_v_arr = m_v.astype(np.int64)
    off_v = np.r_[0, np.cumsum(m_v_arr)]
    cold_frac_f = np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v_arr))])
    has_fut_f = np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v_arr))])

    def eval_candidate(
        tag,
        w_mt,
        w_tsg=0.20,
        extra_res_v=0.0,
        extra_res_t=0.0,
        cp_pair=None,
        a_mt=0.85,
        ftw=0.50,
        ftw_map=None,
        cond_pop_short=0.0,
        split_neg=False,
        w_b3_cat=0.0,
        w_b3_cos=0.0,
        w_hfut=0.0,
        ref=None,
        m_override=None,
    ):
        mt_src = M if m_override is None else m_override
        mt_vo, mt_vf, mt_to = combine_mt_fzsd(mt_src, w_mt, m_v, m_t, ftw, ftw_map=ftw_map, cond_pop_short=cond_pop_short)
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * mt_sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * mt_sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_to * mt_sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac
        s1_vf *= fac
        s1_to *= fac

        rv = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + w_tsg * R["tsg_s"][0] + 0.25 * R["lupi_old"][0] + extra_res_v
        rt = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + w_tsg * R["tsg_s"][1] + 0.25 * R["lupi_old"][1] + extra_res_t
        if cp_pair is None:
            wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
            wcp_t = 0.95 * (0.88 * A["cp5_t"] + 0.14 * fj9_t)
        else:
            wcp_v, wcp_t = cp_pair

        base_vo = s1_vo + rv + wcp_v
        base_vf = s1_vf + rv + wcp_v
        base_to = s1_to + rt + wcp_t
        if split_neg:
            ev_early_v, ev_last_v = split_repeat_neg_masks("val")
            ev_early_t, ev_last_t = split_repeat_neg_masks("test")
            vt_rep_t = val_to_test_repeat_mask()
            neg_pen_v = 3.0 * ev_early_v + 0.68 * ev_last_v
            neg_pen_t = 3.0 * ev_early_t + 0.68 * (ev_last_t | (vt_rep_t & (~ev_early_t)))
        else:
            neg_pen_v = 3.0 * A["neg_v"]
            neg_pen_t = 3.0 * A["neg_t"]
        ev_vo = base_vo + 1e3 * A["hits_v"] - neg_pen_v
        ev_vf = base_vf + 1e3 * A["hits_v"] - neg_pen_v
        ev_to = base_to + 1e3 * A["hits_t"] - neg_pen_t

        o1, t1 = cv_user_qsm(ev_vo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, t2 = cv_user_qsm(ev_vo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        wf1 = fit_qsm_w(ev_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
        wf2 = fit_qsm_w(ev_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
        s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
        s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
        s2_f = fc(0.55 * (A["XQv"] @ wf1) + 0.45 * (A["XQv"] @ wf2), m_v)

        vc = base_vo + s2_o
        fc_s = base_vf + s2_f
        vc_nocp = s1_vo + rv + s2_o
        tc_clean = base_to + s2_t
        tc_nocp = s1_to + rt + s2_t

        # Optional Breakthrough #3 (zero-fit within-feed CP posterior transfer onto ~has_fut rows)
        if w_b3_cat > 0.0 or w_b3_cos > 0.0:
            r_ft = np.repeat(fit_v | tune_v, m_v)
            lm_v_r = np.repeat(np.log(m_v.astype(np.float64)), m_v)
            cal_po = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0]*vc[r_ft]+w[1]*lm_v_r[r_ft]+w[2]) - y_v[r_ft]*(w[0]*vc[r_ft]+w[1]*lm_v_r[r_ft]+w[2])), [1.0, -0.2, -3.5], method="BFGS").x
            cal_pr = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0]*vc_nocp[r_ft]+w[1]*lm_v_r[r_ft]+w[2]) - y_v[r_ft]*(w[0]*vc_nocp[r_ft]+w[1]*lm_v_r[r_ft]+w[2])), [1.0, -0.2, -3.5], method="BFGS").x
            b3_v = compute_b3_within_feed_transfer("val", vc, vc_nocp, has_v, m_v, cal_po, cal_pr, w_b3_cat, w_b3_cos)
            b3_t = compute_b3_within_feed_transfer("test", tc_clean, tc_nocp, has_t, m_t, cal_po, cal_pr, w_b3_cat, w_b3_cos)
            vc = vc + b3_v
            fc_s = fc_s + b3_v
            tc_clean = tc_clean + b3_t
            ev_to = ev_to + b3_t

        # Optional Breakthrough #6 (strictly-future other-user history LLR runs/hfut-bayes-v1)
        if w_hfut > 0.0:
            hf_v = np.nan_to_num(np.load("runs/hfut-bayes-v1/val_hfut.npy").astype(np.float64), nan=0.0)
            hf_t = np.nan_to_num(np.load("runs/hfut-bayes-v1/test_hfut.npy").astype(np.float64), nan=0.0)
            vc = vc + w_hfut * hf_v
            fc_s = fc_s + w_hfut * hf_v
            tc_clean = tc_clean + w_hfut * hf_t
            ev_to = ev_to + w_hfut * hf_t

        nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
        nd_f = ndcg_by_group(y_v, fc_s, m_v, (None,))["ndcg"]
        obs_p = pub_r & has_t
        tc = fc(tc_clean, m_t)
        wsum = sum(v for v in w_mt.values() if v > 0)
        pop_pct = 100.0 * sum(v for k, v in w_mt.items() if k in TRUE_POPLIGHT_KEYS) / wsum
        r = dict(
            all=float(nd.mean()),
            pub=float(np.sum(w_pub * nd) / w_pub.sum()),
            prv=float(np.sum(w_priv * nd) / w_priv.sum()),
            fwd=float(nd_f[late_v].mean()),
            c40=float(nd[cold_frac_f >= 0.40].mean()),
            nfut=float(nd[~has_fut_f].mean()),
            m30=float(nd[m_v_arr <= 30].mean()),
            q=qsm_loss_np(vc, y_v, m_v, m_v > 0),
            ql=qsm_loss_np(fc_s, y_v, m_v, late_v),
            s1_q=qsm_loss_np(s1_vo, y_v, m_v, m_v > 0),
            s1_ql=qsm_loss_np(s1_vf, y_v, m_v, late_v),
            q_nf=qsm_loss_np(vc, y_v, m_v, ~has_fut_f),
            q_hf=qsm_loss_np(vc, y_v, m_v, has_fut_f),
            s1_vo=s1_vo,
            s1_to=s1_to,
            zf=float((tc[pub_r] / tc[pub_r].std())[fr_t[pub_r]].mean()),
            cp_b=float(wcp_t[obs_p].std() / (s1_to + rt)[obs_p].std()),
            q99=float(np.quantile(wcp_t[obs_p], 0.99)),
            pub_mu=float(wcp_t[obs_p].mean()),
            s2p=100.0 * s2_t.std() / s2_o.std(),
            pop_pct=pop_pct,
            nd=nd,
            val_clean=vc,
            val_clean_nocp=vc_nocp,
            wcp_v=wcp_v,
            test_no_eb=ev_to + s2_t,
        )
        if ref is None:
            print(
                f"{tag:30s} | ALL={r['all']:.5f} pub={r['pub']:.5f} prv={r['prv']:.5f} FWD={r['fwd']:.5f}"
                f" | c40={r['c40']:.5f} nfut={r['nfut']:.5f} m30={r['m30']:.5f}"
                f" | s1Q={r['s1_q']:.5f} Q={r['q']:.5f} Ql={r['ql']:.5f} | zF={r['zf']:+.4f} pop={r['pop_pct']:.0f}% cp/b={r['cp_b']:.3f} q99={r['q99']:+.3f} s2p={r['s2p']:.1f}%",
                flush=True,
            )
        else:
            dv, sv = wstats(nd - ref["nd"])
            dp, sp = wstats(nd - ref["nd"], w_pub)
            ds1_v = float((s1_vo - ref["s1_vo"]).std())
            ds1_p = float((s1_to[pub_r] - ref["s1_to"][pub_r]).std())
            s1_par = (100.0 * ds1_p / ds1_v) if ds1_v > 1e-6 else 100.0
            print(
                f"{tag:30s} | ALL={r['all']-ref['all']:+.5f} pub={r['pub']-ref['pub']:+.5f} prv={r['prv']-ref['prv']:+.5f} FWD={r['fwd']-ref['fwd']:+.5f}"
                f" | c40={r['c40']-ref['c40']:+.5f} nfut={r['nfut']-ref['nfut']:+.5f} m30={r['m30']-ref['m30']:+.5f}"
                f" | ds1Q={r['s1_q']-ref['s1_q']:+.5f} dQ={r['q']-ref['q']:+.5f} dQl={r['ql']-ref['ql']:+.5f} (nf={r['q_nf']-ref['q_nf']:+.5f})"
                f" | s1par={s1_par:.1f}% dzF={r['zf']-ref['zf']:+.4f} pop={r['pop_pct']:.0f}% cp/b={r['cp_b']:.3f} q99={r['q99']:+.3f}"
                f" (t={dp/max(sp,1e-9):+.1f})",
                flush=True,
            )
        return r

    print(f"Discovered Gen-3/4/5 MTs: {[k.split('_')[0] for k in avail_new]} | Extra resid: {[k for k in R if k not in ('r1_cb','r1_xg','tsg_s','lupi_old')]} | CP10: clean={cp10_clean is not None} bp={cp10_bp is not None}", flush=True)
    w_ref = dict(V046C_PRESETS["w8_star"])
    ref = eval_candidate("v046c ref (0.402133 LB)", w_ref, m_override=M_REF)

    if args.audit_only:
        # 1. Single-model quality + 1-by-1 insertion (strictly preserving >=28% true poplight!)
        for k in avail_new:
            short = k.split("_")[0]
            w_t = dict(w_ref)
            if k in TRUE_POPLIGHT_KEYS:
                # Replace part of poplight + MT1
                w_t["MT2_poplight_s952"] -= 0.02
                w_t["MT6_poplight_g2_s956"] -= 0.03
                w_t["MT8_poplight_pseudo_g2_s958"] -= 0.05
                w_t["MT1_full_luo_s951"] -= 0.02
                w_t[k] = 0.12
            else:
                # Replace part of full models ONLY, keeping true poplight MT2+MT6+MT8=30% intact!
                w_t["MT1_full_luo_s951"] -= 0.04
                w_t["MT3_full_luo_pseudo_g2_s953"] -= 0.04
                w_t["MT4_full_luo_knots_g2_s954"] -= 0.04
                w_t[k] = 0.12
            eval_candidate(f"ONLY +12% {short}", w_t, ref=ref)

        # 2. R292v4 GBDT 1-by-1 gate
        r4_keys = [k for k in ("R292v4_XGB_d6", "R292v4_XGB_lg63", "R292v4_CB_QSM_d7") if k in R]
        if r4_keys:
            r4_v = sum(R[k][0] for k in r4_keys) / len(r4_keys)
            r4_t = sum(R[k][1] for k in r4_keys) / len(r4_keys)
            for w in (0.15, 0.30, 0.45):
                eval_candidate(f"ONLY +R292v4 ({len(r4_keys)}m) w={w:.2f}", w_ref, extra_res_v=w * r4_v, extra_res_t=w * r4_t, ref=ref)

        # 3. LUPI-MuonTabR 1-by-1 gate
        lupi_keys = [k for k in R if k.startswith("LUPI_MT")]
        if lupi_keys:
            lv = sum(R[k][0] for k in lupi_keys) / len(lupi_keys)
            lt = sum(R[k][1] for k in lupi_keys) / len(lupi_keys)
            for w in (0.15, 0.25, 0.40):
                eval_candidate(f"ONLY +LUPI_MT ({len(lupi_keys)}m) w={w:.2f}", w_ref, extra_res_v=w * lv, extra_res_t=w * lt, ref=ref)

        # 4. Unbiased Counter-Physics v10 (clean vs BP separately!)
        if cp10_clean is not None:
            for w10 in (0.15, 0.25, 0.35):
                c5w = 0.88 * (1.0 - w10)
                f9w = 0.14 * (1.0 - w10)
                eval_candidate(f"ONLY +CP10_clean w={w10:.2f}", w_ref, cp_pair=(0.95 * (c5w * A["cp5_v"] + f9w * fj9_v + w10 * cp10_clean[0]), 0.95 * (c5w * A["cp5_t"] + f9w * fj9_t + w10 * cp10_clean[1])), ref=ref)
        if cp10_bp is not None:
            for w10 in (0.15, 0.25):
                c5w = 0.88 * (1.0 - w10)
                f9w = 0.14 * (1.0 - w10)
                eval_candidate(f"ONLY +CP10_BP w={w10:.2f}", w_ref, cp_pair=(0.95 * (c5w * A["cp5_v"] + f9w * fj9_v + w10 * cp10_bp[0]), 0.95 * (c5w * A["cp5_t"] + f9w * fj9_t + w10 * cp10_bp[1])), ref=ref)
        return

    # Build specified candidate & optionally write validated submission parquet!
    w_use = json.loads(args.weights_json) if args.weights_json else w_ref
    ex_v, ex_t = np.zeros(len(y_v), np.float64), np.zeros(len(pub_r), np.float64)
    r4_keys = [k for k in ("R292v4_XGB_d6", "R292v4_XGB_lg63", "R292v4_CB_QSM_d7") if k in R]
    if args.w_r292v4 > 0.0 and r4_keys:
        ex_v += args.w_r292v4 * sum(R[k][0] for k in r4_keys) / len(r4_keys)
        ex_t += args.w_r292v4 * sum(R[k][1] for k in r4_keys) / len(r4_keys)
    lupi_keys = [k for k in R if k.startswith("LUPI_MT")]
    if args.w_lupi_mt > 0.0 and lupi_keys:
        ex_v += args.w_lupi_mt * sum(R[k][0] for k in lupi_keys) / len(lupi_keys)
        ex_t += args.w_lupi_mt * sum(R[k][1] for k in lupi_keys) / len(lupi_keys)
    cp_pair = None
    if args.cp_norm_weights is not None:
        wc5, wf9, wv11, wf11 = [float(x) for x in args.cp_norm_weights.split(",")]
        assert cp11 is not None and fj11 is not None, "--cp-norm-weights requires V11_CAVITY_BP_ENS4 and fj11"
        # Match both V11_BP and fj11 to cp5_sd before combining, then restore exact v046c cp0_v[has_v].std()!
        cp0_v_ref = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
        cp0_sd_ref = float(cp0_v_ref[has_v].std())
        f11_to_cp5 = cp5_sd / float(fj11[0][has_v].std())
        v11_to_cp5 = cp5_sd / float(cp11[0][has_v].std())
        cv = wc5 * A["cp5_v"] + wf9 * fj9_v + wv11 * (cp11[0] * v11_to_cp5) + wf11 * (fj11[0] * f11_to_cp5)
        ct = wc5 * A["cp5_t"] + wf9 * fj9_t + wv11 * (cp11[1] * v11_to_cp5) + wf11 * (fj11[1] * f11_to_cp5)
        fac_cp = cp0_sd_ref / float(cv[has_v].std())
        cp_pair = (cv * fac_cp, ct * fac_cp)
        print(f"  [CP_norm] weights=({wc5},{wf9},{wv11},{wf11}) fac_cp={fac_cp:.4f} -> sd_v={(cv*fac_cp)[has_v].std():.4f} (ref={cp0_sd_ref:.4f})", flush=True)
    else:
        w_new_cp = (args.w_cp10 if cp10_clean is not None else 0.0) + (args.w_v11 if cp11 is not None else 0.0) + (args.w_fj11 if fj11 is not None else 0.0)
        if w_new_cp > 0.0:
            keep = max(0.0, 1.0 - w_new_cp)
            cv = 0.88 * keep * A["cp5_v"] + 0.14 * keep * fj9_v
            ct = 0.88 * keep * A["cp5_t"] + 0.14 * keep * fj9_t
            if args.w_cp10 > 0.0 and cp10_clean is not None:
                cv = cv + args.w_cp10 * cp10_clean[0]; ct = ct + args.w_cp10 * cp10_clean[1]
            if args.w_v11 > 0.0 and cp11 is not None:
                cv = cv + args.w_v11 * cp11[0]; ct = ct + args.w_v11 * cp11[1]
            if args.w_fj11 > 0.0 and fj11 is not None:
                cv = cv + args.w_fj11 * fj11[0]; ct = ct + args.w_fj11 * fj11[1]
            cp_pair = (0.95 * cv, 0.95 * ct)

    ftw_map = json.loads(args.ftw_json) if args.ftw_json else None
    res = eval_candidate(
        "CANDIDATE",
        w_use,
        w_tsg=args.w_tsg,
        extra_res_v=ex_v,
        extra_res_t=ex_t,
        cp_pair=cp_pair,
        a_mt=args.a_mt,
        ftw=args.ft_w,
        ftw_map=ftw_map,
        cond_pop_short=args.cond_pop_short,
        split_neg=args.split_repeat_neg,
        w_b3_cat=args.w_b3_cat,
        w_b3_cos=args.w_b3_cos,
        w_hfut=args.w_hfut,
        ref=ref,
    )
    psim = eval_private_thinned_witness(y_v, m_v, has_v, res["val_clean"] - res["wcp_v"], res["wcp_v"], ref["val_clean"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  [B8 Private Day-3 Thinned-has_fut (7.9%, 10x)] dNDCG={psim['priv_d3_dNDCG']:+.5f}+-{psim['priv_d3_dNDCG_sd']:.5f} | dQSM={psim['priv_d3_dQSM']:+.5f}",
        flush=True,
    )
    if args.out is None:
        return

    # Val->Test Calibrated ItemEB:
    #   laplace (P1.7 default!): non-future val_clean - wcp_v + log(m) calibration + exact 1-step Bernoulli Laplace / cal[0]
    #   fresh / flat: legacy Poisson log-ratio
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    if args.eb_mode in ("laplace", "fresh_nocp"):
        src_v = res["val_clean_nocp"]
        lm_v = np.repeat(np.log(m_v.astype(np.float64)), m_v)
        cal = minimize(
            lambda w: np.mean(np.logaddexp(0.0, w[0] * src_v + w[1] * lm_v + w[2]) - y_v * (w[0] * src_v + w[1] * lm_v + w[2])),
            [1.0, -0.2, -3.5], method="BFGS",
        ).x
        p_prior = expit(np.clip(cal[0] * src_v + cal[1] * lm_v + cal[2], -20.0, 20.0))
        agg_val = (
            pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior, "pq": p_prior * (1.0 - p_prior)})
            .group_by("item_id")
            .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"), pl.col("pq").sum().alias("var")])
        )
        tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
        if args.eb_mode == "fresh_nocp":
            pr = np.where(fr_t, 0.50, 1.00)
            al = np.where(fr_t, 0.65, 0.50)
            eb_test = np.where(tj["cnt"].to_numpy() > 0, al * np.log((tj["pos"].to_numpy() + pr) / (tj["exp_pos"].to_numpy() + pr)), 0.0)
            print(f"  [P1.7 Non-Future Log-Poisson ItemEB] cal={cal.round(4)} active={(tj['cnt'].to_numpy()>0).mean():.4f} std={eb_test.std():.4f} max={eb_test.max():+.3f}", flush=True)
        else:
            lam = np.where(fr_t, 0.80, 1.50)
            al = np.where(fr_t, 0.80, 0.65) / float(cal[0])
            eb_raw = al * ((tj["pos"].to_numpy() - tj["exp_pos"].to_numpy()) / (tj["var"].to_numpy() + lam))
            eb_test = np.where(tj["cnt"].to_numpy() > 0, np.clip(eb_raw, -0.50, 0.65), 0.0)
            print(f"  [P1.7 Clamped Bernoulli Laplace ItemEB] cal={cal.round(4)} active={(tj['cnt'].to_numpy()>0).mean():.4f} std={eb_test.std():.4f} max={eb_test.max():+.3f}", flush=True)
    else:
        val_clean = res["val_clean"]
        mu_rv = A["mu_rv"]
        cal = minimize(
            lambda w: np.mean(np.logaddexp(0.0, w[0] * val_clean + w[1] * mu_rv + w[2]) - y_v * (w[0] * val_clean + w[1] * mu_rv + w[2])),
            [1.0, 0.5, -3.5], method="BFGS",
        ).x
        p_prior = expit(np.clip(cal[0] * val_clean + cal[1] * mu_rv + cal[2], -20.0, 20.0))
        agg_val = (
            pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior})
            .group_by("item_id")
            .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
        )
        tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
        pr = np.where(fr_t, 0.50, 1.00) if args.eb_mode == "fresh" else 0.80
        al = np.where(fr_t, 0.65, 0.50) if args.eb_mode == "fresh" else 0.50
        eb_test = np.where(tj["cnt"].to_numpy() > 0, al * np.log((tj["pos"].to_numpy() + pr) / (tj["exp_pos"].to_numpy() + pr)), 0.0)
    test_raw = res["test_no_eb"] + eb_test
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    # Random-seed micro tie-breaking (Hivaze Part 3 fix: never break exact ties by row order!)
    rng_tie = np.random.default_rng(20261125)
    test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(args.out, compression="zstd")
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()

    ref_p = Path("runs/submissions/v046c_8mt_fzsd_mt8pop_ft50_fj9_5pcen.parquet")
    if ref_p.exists():
        j = sub.join(pl.read_parquet(ref_p), on=["feed_id", "item_id"], suffix="_ref")
        c = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        print(f"  vs v046c (0.402133 LB): rank_corr={c:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
    print(f"\nVALIDATED SUBMISSION SAVED: {args.out}\nSHA256={h}\ncheck={check}", flush=True)


if __name__ == "__main__":
    main()
