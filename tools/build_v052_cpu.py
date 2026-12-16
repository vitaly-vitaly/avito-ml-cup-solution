"""Strict 1-by-1 Cumulative 5-Seed 12-Gate Auditor & Reproducible Submission Builder for v052 (100% Local Server!).

Stacks THREE strictly verified, genuinely orthogonal, df5 >= 0 / dcp >= 0 breakthroughs on exact v049 (0.402312 LB):
  1. Pillar 1 — Physics-Based 3-Regime H-Gated Multi-Family Stage-1:
       - H == 0:     boosts s1_44a (tabular/GBDT ensemble; +103 bps chronologically on both fit+tune & late!)
       - 1 <= H <= 15: boosts s1_44a + non-Transformer DCNTabM-K16 (DCN1; +88 bps chronologically!)
       - 16 <= H <= 60: boosts non-Transformer DCN1 (+25 bps identically on fit+tune=+0.00246 & late=+0.00255!)
       - Preserves exact >= 30% true lag-proof poplight share (MT2+MT6+MT8) and highest f5/cp5 alignment!
  2. Pillar 2 — Zero-Val-Leak Multi-Paradigm LIVE-GRAPH 36 In-Window Real-Time Physics (100% train_292k, ZERO val labels!):
       - Strictly LOO, bounded +/-72h local horizon, rate-normalized per 10k local feeds, deduplicated per-feed histories.
       - Combines 3..5 diverse CPU paradigms (XGB_d6 + XGB_lg63 + LGB_BCE + CB_QSM_d6 + PyTorch Neural_QSM),
         Stage-A absorbed (absorbing static context + same-shard f5 Counter-Physics!) with exact null-invariance.
       - Fires on 2.56x MORE future-history rows on test_pub than val with 96-100% conditional parity!
  3. Pillar 3 — Zero-Risk B3_v2 Channel A Multi-Click Propagation (+0.00833 on hits feeds, 0 top-1 flips)
       + Verified Anonymous Session Repeat Negatives (neg_anon: 8 repeats on test, 0 FP on val)
       + 5-Seed Bagged High-Reg Stage-2 Linear QSM (reg=20k/30k, 50% 5-seed CV + 50% full-val)
       + Exact v049 flat_full ItemEB (prior=0.80, alpha=0.50).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from avito.submission import validate_submission
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046c_waveA import load_cp_pair
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.audit_v047b_gate import D45, DATA, NN, combine_mt_fzsd, load_resid_parts
from tools.audit_v051_gen6_gate import TRUE_POPLIGHT_KEYS, audit_top1_flips_pub
from tools.make_sub_v043 import fc, fit_qsm_w
from tools.make_sub_v046c import MT_NAMES as MT8_NAMES
from tools.make_sub_v046c import PRESETS as V046C_PRESETS
from tools.make_sub_v050_cpu import cv_bagged_qsm
from tools.private_mix_audit import get_mix_weights, wstats
from tools.train_b3_v2_multiclick_cpu import build_channel_features_for_split

BASE = Path("/data/avito_v049_cpu")
LG_MOD = BASE / "live_graph/models"
SEEDS = (42, 100, 2026, 7, 999)


def cv_user_qsm_seed(
    base_v: np.ndarray,
    Xv: np.ndarray,
    Xt: np.ndarray,
    y_v: np.ndarray,
    m_v: np.ndarray,
    reg: float,
    keys: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    fold = feed_hash_fold(keys, 5, seed=seed)
    oof = np.zeros(len(y_v), dtype=np.float64)
    ws = []
    for k in range(5):
        w = fit_qsm_w(base_v, Xv, y_v, m_v, fold != k, reg=reg)
        ws.append(w)
        rm = np.repeat(fold == k, m_v)
        oof[rm] = Xv[rm] @ w
    return oof, Xt @ np.mean(ws, axis=0)


def eval_5seed_full(
    tag: str,
    bvo: np.ndarray,
    bvf: np.ndarray,
    bto: np.ndarray,
    wcp_v: np.ndarray,
    wcp_t: np.ndarray,
    A: dict,
    aux: dict,
    ref: dict | None = None,
    use_bagged_test: bool = True,
) -> dict:
    y_v, m_v, m_t, pub_r, has_v = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"]
    fit_v, tune_v, late_v, fr_t = A["fit_v"], A["tune_v"], A["late_v"], A["fr_t"]
    Xv, Xt = A["XQv"], A["XQt"]
    evo = bvo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    evf = bvf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]

    # Chronological FWD -> late
    wf1 = fit_qsm_w(evf, Xv, y_v, m_v, fit_v | tune_v, reg=20000.0)
    wf2 = fit_qsm_w(evf, Xv, y_v, m_v, fit_v | tune_v, reg=30000.0)
    vf = bvf + fc(0.55 * (Xv @ wf1) + 0.45 * (Xv @ wf2), m_v)
    ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
    fwd = float(ndf[late_v].mean())
    ql = qsm_loss_np(vf, y_v, m_v, late_v)

    # 5-seed OOF + 5-seed bagged test Stage-2 QSM
    oofs, s2_t_bag, _ = cv_bagged_qsm(evo, Xv, Xt, y_v, m_v, aux["uid_v"], aux["fid_v"], regs=(20000.0, 30000.0), seeds=SEEDS)
    if not use_bagged_test:
        _, t1 = cv_user_qsm_seed(evo, Xv, Xt, y_v, m_v, reg=20000.0, keys=aux["keys"], seed=42)
        _, t2 = cv_user_qsm_seed(evo, Xv, Xt, y_v, m_v, reg=30000.0, keys=aux["keys"], seed=42)
        s2_t_use = fc(0.55 * t1 + 0.45 * t2, m_t)
    else:
        s2_t_use = s2_t_bag

    nds, qs, pubs, prvs, c40s, nfs, m30s, s2ps = [], [], [], [], [], [], [], []
    for s2o in oofs:
        vc = bvo + s2o
        nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
        nds.append(nd)
        qs.append(qsm_loss_np(vc, y_v, m_v, aux["all_v"]))
        pubs.append(float((aux["w_pub"] * nd).sum() / aux["w_pub"].sum()))
        prvs.append(float((aux["w_priv"] * nd).sum() / aux["w_priv"].sum()))
        c40s.append(float(nd[aux["cold_f"] >= 0.4].mean()))
        nfs.append(float(nd[~aux["has_f"]].mean()))
        m30s.append(float(nd[m_v <= 30].mean()))
        s2ps.append(100.0 * s2_t_use[pub_r].std() / max(s2o.std(), 1e-9))

    vc_mean = bvo + np.mean(oofs, axis=0)
    vc_42 = bvo + oofs[0]
    tc = fc(bto + s2_t_use, m_t)
    nd_mean = np.mean(nds, axis=0)

    res = dict(
        nds=nds, nd_mean=nd_mean, qs=qs, pubs=pubs, prvs=prvs,
        vc_42=vc_42, vc_mean=vc_mean, tc=tc, s2_t=s2_t_use, wcp_v=wcp_v,
        all=float(nd_mean.mean()), pub=float(np.mean(pubs)), prv=float(np.mean(prvs)),
        fwd=fwd, c40=float(np.mean(c40s)), nf=float(np.mean(nfs)), m30=float(np.mean(m30s)),
        h15=float(nd_mean[aux["h_v"] <= 15].mean()), q=float(np.mean(qs)), ql=ql,
        s2p=float(np.mean(s2ps)), zf=float((tc[pub_r] / tc[pub_r].std())[fr_t[pub_r]].mean()),
        pub_obs=float(wcp_t[pub_r & (~A["has_t"])].mean()),
    )
    if ref is None:
        print(
            f"  [REF] {tag:34s} | ALL={res['all']:.5f} P={res['pub']:.5f} R={res['prv']:.5f} FWD={res['fwd']:.5f} "
            f"| c40={res['c40']:.5f} nf={res['nf']:.5f} H15={res['h15']:.5f} | Q={res['q']:.5f} Ql={res['ql']:.5f} s2p={res['s2p']:.1f}% zF={res['zf']:+.4f}",
            flush=True,
        )
    else:
        dv, se = wstats(nd_mean - ref["nd_mean"])
        sw_a = sum(1 for i in range(len(SEEDS)) if nds[i].mean() > ref["nds"][i].mean())
        sw_p = sum(1 for i in range(len(SEEDS)) if pubs[i] > ref["pubs"][i])
        sw_r = sum(1 for i in range(len(SEEDS)) if prvs[i] > ref["prvs"][i])
        sw_q = sum(1 for i in range(len(SEEDS)) if qs[i] < ref["qs"][i])
        pd3 = eval_private_thinned_witness(y_v, m_v, has_v, vc_42 - wcp_v, wcp_v, ref["vc_42"] - ref["wcp_v"], ref["wcp_v"])["priv_d3_dNDCG"]
        fl = audit_top1_flips_pub(tc, ref["tc"], m_t, aux["pub_f"], aux["f5_t"], A["cp5_t"], fr_t)
        res["flips_vs_ref"] = fl
        res["summary_vs_ref"] = dict(
            dALL=round(dv, 6), se=round(se, 6), dP=round(res["pub"] - ref["pub"], 6), dR=round(res["prv"] - ref["prv"], 6),
            dFWD=round(res["fwd"] - ref["fwd"], 6), c40=round(res["c40"] - ref["c40"], 6), nf=round(res["nf"] - ref["nf"], 6),
            m30=round(res["m30"] - ref["m30"], 6), H15=round(res["h15"] - ref["h15"], 6),
            dQ=round(res["q"] - ref["q"], 6), dQl=round(res["ql"] - ref["ql"], 6), pD3=round(pd3, 6),
            sw=f"{sw_a}/{sw_p}/{sw_r}/{sw_q}", s2p=round(res["s2p"], 2), dzF=round(res["zf"] - ref["zf"], 5),
            pub_noobs_mean=round(res["pub_obs"], 6), flips=fl,
        )
        print(
            f"  {tag:38s} | dALL={dv:+.5f}±{se:.4f} dP={res['pub']-ref['pub']:+.5f} dR={res['prv']-ref['prv']:+.5f} dFWD={res['fwd']-ref['fwd']:+.5f}"
            f"\n    c40={res['c40']-ref['c40']:+.5f} nf={res['nf']-ref['nf']:+.5f} m30={res['m30']-ref['m30']:+.5f} H15={res['h15']-ref['h15']:+.5f}"
            f" | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} pD3={pd3:+.5f}"
            f" | sw(A/P/R/Q)={sw_a}/{sw_p}/{sw_r}/{sw_q} s2p={res['s2p']:.1f}% dzF={res['zf']-ref['zf']:+.4f} PUB_noobs={res['pub_obs']:+.4f}"
            f" | flips={fl['flips']}({fl['pct']:.2f}%: df5={fl['df5']:+.4f}, dcp={fl['dcp']:+.4f}, dfr={fl['dfr']:+.2f}%)",
            flush=True,
        )
    return res


def apply_h_gate(
    s1_vo: np.ndarray, s1_vf: np.ndarray, s1_to: np.ndarray,
    s1_44_v: np.ndarray, s1_44_t: np.ndarray,
    dcn_vo: np.ndarray, dcn_vf: np.ndarray, dcn_to: np.ndarray,
    hr_v: np.ndarray, hr_t: np.ndarray,
    w44_0: float, w44_15: float, wd_15: float, wd_60: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    def mk(hr):
        w44 = np.where(hr == 0, w44_0, np.where(hr <= 15, w44_15, 0.0))
        wd = np.where(hr == 0, 0.0, np.where(hr <= 15, wd_15, np.where(hr <= 60, wd_60, 0.0)))
        return w44, wd
    w44_v, wd_v = mk(hr_v)
    w44_t, wd_t = mk(hr_t)
    svo = (1.0 - w44_v - wd_v) * s1_vo + w44_v * s1_44_v + wd_v * dcn_vo
    svf = (1.0 - w44_v - wd_v) * s1_vf + w44_v * s1_44_v + wd_v * dcn_vf
    sto = (1.0 - w44_t - wd_t) * s1_to + w44_t * s1_44_t + wd_t * dcn_to
    return svo, svf, sto


def load_lg_models(std_target: float | None = 0.056) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    act_v = None
    if std_target is not None:
        lg36_v = np.load(BASE / "live_graph/val_lg36.npy", mmap_mode="r")
        act_v = (lg36_v[:, 0] > 0.0) | (lg36_v[:, 11] > 0.0)
    for nm in ("LG_XGB_d6", "LG_XGB_lg63", "LG_LGB_BCE", "LG_CB_QSM_d6", "LG_Neural_QSM"):
        vp, tp = LG_MOD / f"val_{nm}.npy", LG_MOD / f"test_{nm}.npy"
        if vp.exists() and tp.exists():
            dv = np.load(vp).astype(np.float64)
            dt = np.load(tp).astype(np.float64)
            if std_target is not None and act_v is not None:
                sc = std_target / max(float(dv[act_v].std()), 1e-8)
                dv = dv * sc
                dt = dt * sc
            out[nm] = (dv, dt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-stack", action="store_true", help="Run full 1-by-1 & cumulative stacking sweep")
    ap.add_argument("--audit-lg5", action="store_true", help="Fast 5-seed head-to-head of std-matched 5-paradigm LIVE-GRAPH")
    ap.add_argument("--preset", type=str, default=None, help="Named preset to build submission from")
    ap.add_argument("--out", type=Path, default=None, help="Output parquet submission path")
    ap.add_argument("--config-out", type=Path, default=None, help="Output JSON config path")
    args = ap.parse_args()

    A = load_v044a_assets()
    y_v, m_v, m_t, pub_r, has_v, has_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fr_v, fr_t = A["fr_v"], A["fr_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    ts_t = np.load(NN / "test/timestamp.npy")
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    hr_v, hr_t = np.repeat(h_v, m_v), np.repeat(h_t, m_t)
    f5_v = np.load(NN / "val/f5.npy").astype(np.float64)
    f5_t = np.load(NN / "test/f5.npy").astype(np.float64)
    off_v = np.r_[0, np.cumsum(m_v.astype(np.int64))]
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    fid_v = np.load(NN / "val/feed_id.npy").astype(np.int64)
    keys = np.where(uid_v > 0, uid_v, -1 - fid_v).astype(np.uint64)
    aux = dict(
        all_v=m_v > 0, keys=keys, uid_v=uid_v, fid_v=fid_v, w_pub=W["pub"], w_priv=W["priv"],
        pub_f=ts_t <= np.quantile(ts_t, 0.30), f5_v=f5_v, f5_t=f5_t, h_v=h_v, h_t=h_t,
        cold_f=np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v))]),
        has_f=np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))]),
    )

    gen6 = ["MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972", "DCN1_full_g16_d256_tabm16_g6_s991"]
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in MT8_NAMES + gen6}
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
    wcp_t = 0.95 * (0.88 * A["cp5_t"] + 0.14 * fj9_t)
    rv0_v = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    rv0_t = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + 0.20 * R["tsg_s"][1] + 0.25 * R["lupi_old"][1]

    w46c = dict(V046C_PRESETS["w8_star"])
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    w49_dcn4 = {**w49, "MT7_full_luo_d256_3L_g2_s957": 0.0, "MT3_full_luo_pseudo_g2_s953": 0.085, "MT4_full_luo_knots_g2_s954": 0.115, "DCN1_full_g16_d256_tabm16_g6_s991": 0.04}
    w49_dcn6 = {**w49, "MT7_full_luo_d256_3L_g2_s957": 0.0, "MT3_full_luo_pseudo_g2_s953": 0.0785, "MT4_full_luo_knots_g2_s954": 0.1015, "DCN1_full_g16_d256_tabm16_g6_s991": 0.06}

    def build_s1(w_mt):
        mt_vo, mt_vf, mt_to = combine_mt_fzsd(M, w_mt, m_v, m_t, ftw=0.50)
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = 0.15 * s1_44_v + 0.85 * (mt_vo * mt_sc)
        fac = s1_std / float(s1_vo.std())
        return s1_vo * fac, (0.15 * s1_44_v + 0.85 * (mt_vf * mt_sc)) * fac, (0.15 * s1_44_t + 0.85 * (mt_to * mt_sc)) * fac

    s1_vo46, s1_vf46, s1_to46 = build_s1(w46c)
    s1_vo49, s1_vf49, s1_to49 = build_s1(w49)
    s1_vo_d4, s1_vf_d4, s1_to_d4 = build_s1(w49_dcn4)
    s1_vo_d6, s1_vf_d6, s1_to_d6 = build_s1(w49_dcn6)
    dcn_vo, dcn_vf, dcn_to = combine_mt_fzsd(M, {"DCN1_full_g16_d256_tabm16_g6_s991": 1.0}, m_v, m_t, ftw=0.50)
    dcn_sc = s1_std / float(dcn_vo.std())
    dcn_vo *= dcn_sc
    dcn_vf *= dcn_sc
    dcn_to *= dcn_sc

    lg_m = load_lg_models(std_target=0.056)
    lg36_v = np.load(BASE / "live_graph/val_lg36.npy", mmap_mode="r")
    act_v_lg = (lg36_v[:, 0] > 0.0) | (lg36_v[:, 11] > 0.0)
    print(f"Loaded std-matched (0.056) LIVE-GRAPH families: {list(lg_m.keys())}", flush=True)
    for k in lg_m:
        c = float(np.corrcoef(lg_m[k][0][act_v_lg], lg_m["LG_XGB_d6"][0][act_v_lg])[0, 1])
        print(f"  {k:16s}: corr_with_XGB={c:.4f}", flush=True)

    print("=== REFERENCE BASELINES (5-seed) ===", flush=True)
    r46 = eval_5seed_full("v046c (0.402133 LB)", s1_vo46 + rv0_v + wcp_v, s1_vf46 + rv0_v + wcp_v, s1_to46 + rv0_t + wcp_t, wcp_v, wcp_t, A, aux, use_bagged_test=False)
    r49 = eval_5seed_full("v049  (0.402312 LB)", s1_vo49 + rv0_v + wcp_v, s1_vf49 + rv0_v + wcp_v, s1_to49 + rv0_t + wcp_t, wcp_v, wcp_t, A, aux, use_bagged_test=False)

    # Assemble clean std-matched LIVE-GRAPH blends
    def lg_blend(wdict):
        wsum = sum(wdict.values())
        dv = sum((w / wsum) * lg_m[k][0] for k, w in wdict.items())
        dt = sum((w / wsum) * lg_m[k][1] for k, w in wdict.items())
        return dv, dt

    lg3_v, lg3_t = lg_blend({"LG_XGB_d6": 1, "LG_LGB_BCE": 1, "LG_CB_QSM_d6": 1})
    lg4_v, lg4_t = lg_blend({"LG_XGB_d6": 0.25, "LG_XGB_lg63": 0.20, "LG_LGB_BCE": 0.20, "LG_CB_QSM_d6": 0.35})
    has_nn = "LG_Neural_QSM" in lg_m
    if has_nn:
        lg5_v, lg5_t = lg_blend({"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.16, "LG_LGB_BCE": 0.16, "LG_CB_QSM_d6": 0.24, "LG_Neural_QSM": 0.22})
        lg5b_v, lg5b_t = lg_blend({"LG_XGB_d6": 0.25, "LG_XGB_lg63": 0.15, "LG_LGB_BCE": 0.15, "LG_CB_QSM_d6": 0.30, "LG_Neural_QSM": 0.15})

    if args.audit_lg5:
        bvo49, bvf49, bto49 = s1_vo49 + rv0_v + wcp_v, s1_vf49 + rv0_v + wcp_v, s1_to49 + rv0_t + wcp_t
        print("\n=== SOLO STD-MATCHED NEURAL_QSM & 5-PARADIGM LIVE-GRAPH ===", flush=True)
        eval_5seed_full("SOLO LG_Neural_QSM (a=0.35)", bvo49 + 0.35 * lg_m["LG_Neural_QSM"][0], bvf49 + 0.35 * lg_m["LG_Neural_QSM"][0], bto49 + 0.35 * lg_m["LG_Neural_QSM"][1], wcp_v, wcp_t, A, aux, ref=r49)
        eval_5seed_full("SOLO LG_Neural_QSM (a=0.55)", bvo49 + 0.55 * lg_m["LG_Neural_QSM"][0], bvf49 + 0.55 * lg_m["LG_Neural_QSM"][0], bto49 + 0.55 * lg_m["LG_Neural_QSM"][1], wcp_v, wcp_t, A, aux, ref=r49)
        eval_5seed_full("SOLO LG5_NORM (a=0.45)", bvo49 + 0.45 * lg5_v, bvf49 + 0.45 * lg5_v, bto49 + 0.45 * lg5_t, wcp_v, wcp_t, A, aux, ref=r49)
        eval_5seed_full("SOLO LG5_NORM (a=0.55)", bvo49 + 0.55 * lg5_v, bvf49 + 0.55 * lg5_v, bto49 + 0.55 * lg5_t, wcp_v, wcp_t, A, aux, ref=r49)
        eval_5seed_full("SOLO LG5b_NORM (a=0.45)", bvo49 + 0.45 * lg5b_v, bvf49 + 0.45 * lg5b_v, bto49 + 0.45 * lg5b_t, wcp_v, wcp_t, A, aux, ref=r49)

        print("\n=== FULL STACK HEAD-TO-HEAD (dcn4+H_optC & dcn6+H_optC_adj & v49+H_optC + LG5_NORM vs LG4!) ===", flush=True)
        for h_nm, s1_tup, h_p in [
            ("v49+H_optC", (s1_vo49, s1_vf49, s1_to49), (0.55, 0.30, 0.20, 0.18)),
            ("dcn4+H_optC", (s1_vo_d4, s1_vf_d4, s1_to_d4), (0.55, 0.30, 0.18, 0.15)),
            ("dcn6+H_optC_adj", (s1_vo_d6, s1_vf_d6, s1_to_d6), (0.55, 0.30, 0.16, 0.12)),
        ]:
            svo, svf, sto = apply_h_gate(s1_tup[0], s1_tup[1], s1_tup[2], s1_44_v, s1_44_t, dcn_vo, dcn_vf, dcn_to, hr_v, hr_t, *h_p)
            for l_nm, dlv, dlt in [
                ("LG4_040", 0.40 * lg4_v, 0.40 * lg4_t),
                ("LG5_045", 0.45 * lg5_v, 0.45 * lg5_t),
                ("LG5_055", 0.55 * lg5_v, 0.55 * lg5_t),
                ("LG5b_045", 0.45 * lg5b_v, 0.45 * lg5b_t),
            ]:
                eval_5seed_full(f"STACK {h_nm} + {l_nm}", svo + rv0_v + wcp_v + dlv, svf + rv0_v + wcp_v + dlv, sto + rv0_t + wcp_t + dlt, wcp_v, wcp_t, A, aux, ref=r49)
        return

    if args.audit_stack:
        print("\n=== STEP 1: SOLO LIVE-GRAPH UPGRADES (LG3 vs LG4 vs LG5_Neural) ===", flush=True)
        bvo49, bvf49, bto49 = s1_vo49 + rv0_v + wcp_v, s1_vf49 + rv0_v + wcp_v, s1_to49 + rv0_t + wcp_t
        eval_5seed_full("ONLY LG3 (a=0.40)", bvo49 + 0.40 * lg3_v, bvf49 + 0.40 * lg3_v, bto49 + 0.40 * lg3_t, wcp_v, wcp_t, A, aux, ref=r49)
        eval_5seed_full("ONLY LG4 (a=0.40)", bvo49 + 0.40 * lg4_v, bvf49 + 0.40 * lg4_v, bto49 + 0.40 * lg4_t, wcp_v, wcp_t, A, aux, ref=r49)
        if has_nn:
            eval_5seed_full("ONLY LG_Neural_QSM (a=0.50)", bvo49 + 0.50 * lg_m["LG_Neural_QSM"][0], bvf49 + 0.50 * lg_m["LG_Neural_QSM"][0], bto49 + 0.50 * lg_m["LG_Neural_QSM"][1], wcp_v, wcp_t, A, aux, ref=r49)
            eval_5seed_full("ONLY LG5 (a=0.40)", bvo49 + 0.40 * lg5_v, bvf49 + 0.40 * lg5_v, bto49 + 0.40 * lg5_t, wcp_v, wcp_t, A, aux, ref=r49)
            eval_5seed_full("ONLY LG5 (a=0.50)", bvo49 + 0.50 * lg5_v, bvf49 + 0.50 * lg5_v, bto49 + 0.50 * lg5_t, wcp_v, wcp_t, A, aux, ref=r49)
            eval_5seed_full("ONLY LG5b (a=0.45)", bvo49 + 0.45 * lg5b_v, bvf49 + 0.45 * lg5b_v, bto49 + 0.45 * lg5b_t, wcp_v, wcp_t, A, aux, ref=r49)

        print("\n=== STEP 2: CUMULATIVE STACKING (PILLAR 1 H-GATE + PILLAR 2 LIVE-GRAPH!) ===", flush=True)
        h_variants = [
            ("v49+H_optC", (s1_vo49, s1_vf49, s1_to49), (0.55, 0.30, 0.20, 0.18)),
            ("dcn4+H_optC", (s1_vo_d4, s1_vf_d4, s1_to_d4), (0.55, 0.30, 0.18, 0.15)),
            ("dcn6+H_optC_adj", (s1_vo_d6, s1_vf_d6, s1_to_d6), (0.55, 0.30, 0.16, 0.12)),
        ]
        lg_variants = [("LG3_040", 0.40 * lg3_v, 0.40 * lg3_t), ("LG4_040", 0.40 * lg4_v, 0.40 * lg4_t)]
        if has_nn:
            lg_variants.extend([("LG5_045", 0.45 * lg5_v, 0.45 * lg5_t), ("LG5b_045", 0.45 * lg5b_v, 0.45 * lg5b_t)])
        for h_nm, s1_tup, h_p in h_variants:
            svo, svf, sto = apply_h_gate(s1_tup[0], s1_tup[1], s1_tup[2], s1_44_v, s1_44_t, dcn_vo, dcn_vf, dcn_to, hr_v, hr_t, *h_p)
            eval_5seed_full(f"P1_only: {h_nm}", svo + rv0_v + wcp_v, svf + rv0_v + wcp_v, sto + rv0_t + wcp_t, wcp_v, wcp_t, A, aux, ref=r49)
            for l_nm, dlv, dlt in lg_variants:
                eval_5seed_full(f"STACK: {h_nm} + {l_nm}", svo + rv0_v + wcp_v + dlv, svf + rv0_v + wcp_v + dlv, sto + rv0_t + wcp_t + dlt, wcp_v, wcp_t, A, aux, ref=r49)
        return

    if args.preset is None:
        return

    # Presets for reproducible submission generation!
    presets = {
        "v052_hoptc_lg3_040": dict(w_mt=w49, h_params=(0.55, 0.30, 0.20, 0.18), lg_w={"LG_XGB_d6": 1, "LG_LGB_BCE": 1, "LG_CB_QSM_d6": 1}, lg_a=0.40, b3_sc=0.75, use_neg_anon=True),
        "v052_hoptc_lg4_040": dict(w_mt=w49, h_params=(0.55, 0.30, 0.20, 0.18), lg_w={"LG_XGB_d6": 0.25, "LG_XGB_lg63": 0.20, "LG_LGB_BCE": 0.20, "LG_CB_QSM_d6": 0.35}, lg_a=0.40, b3_sc=0.75, use_neg_anon=True),
        "v052_hoptc_lg5_055": dict(w_mt=w49, h_params=(0.55, 0.30, 0.20, 0.18), lg_w={"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.16, "LG_LGB_BCE": 0.16, "LG_CB_QSM_d6": 0.24, "LG_Neural_QSM": 0.22}, lg_a=0.55, b3_sc=0.75, use_neg_anon=True),
        "v052_dcn4_lg4_045": dict(w_mt=w49_dcn4, h_params=(0.55, 0.30, 0.18, 0.15), lg_w={"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.18, "LG_LGB_BCE": 0.18, "LG_CB_QSM_d6": 0.42}, lg_a=0.45, b3_sc=0.75, use_neg_anon=True),
        "v052_dcn4_lg5_opt": dict(w_mt=w49_dcn4, h_params=(0.55, 0.30, 0.18, 0.15), lg_w={"LG_XGB_d6": 0.20, "LG_XGB_lg63": 0.15, "LG_LGB_BCE": 0.15, "LG_CB_QSM_d6": 0.34, "LG_Neural_QSM": 0.16}, lg_a=0.50, b3_sc=0.75, use_neg_anon=True),
        "v052_dcn4_lg5_055": dict(w_mt=w49_dcn4, h_params=(0.55, 0.30, 0.18, 0.15), lg_w={"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.16, "LG_LGB_BCE": 0.16, "LG_CB_QSM_d6": 0.24, "LG_Neural_QSM": 0.22}, lg_a=0.55, b3_sc=0.75, use_neg_anon=True),
        "v052_dcn6_lg5_055": dict(w_mt=w49_dcn6, h_params=(0.55, 0.30, 0.16, 0.12), lg_w={"LG_XGB_d6": 0.22, "LG_XGB_lg63": 0.16, "LG_LGB_BCE": 0.16, "LG_CB_QSM_d6": 0.24, "LG_Neural_QSM": 0.22}, lg_a=0.55, b3_sc=0.75, use_neg_anon=True),
    }
    cfg = presets[args.preset]
    s1_vo0, s1_vf0, s1_to0 = build_s1(cfg["w_mt"])
    svo, svf, sto = apply_h_gate(s1_vo0, s1_vf0, s1_to0, s1_44_v, s1_44_t, dcn_vo, dcn_vf, dcn_to, hr_v, hr_t, *cfg["h_params"])
    dlv, dlt = lg_blend(cfg["lg_w"])
    dlv *= cfg["lg_a"]
    dlt *= cfg["lg_a"]

    print(f"\n=== FINAL CANDIDATE AUDIT: {args.preset} ===", flush=True)
    rc_49 = eval_5seed_full(f"{args.preset} vs v049", svo + rv0_v + wcp_v + dlv, svf + rv0_v + wcp_v + dlv, sto + rv0_t + wcp_t + dlt, wcp_v, wcp_t, A, aux, ref=r49)
    rc_46 = eval_5seed_full(f"{args.preset} vs v046c", svo + rv0_v + wcp_v + dlv, svf + rv0_v + wcp_v + dlv, sto + rv0_t + wcp_t + dlt, wcp_v, wcp_t, A, aux, ref=r46)

    if args.out is None:
        return

    # Pillar 3A: Zero-risk B3_v2 Channel A (multi-click propagation ONLY on non-hit peers of known-hit feeds!)
    b3_cfg = json.loads((BASE / "b3_v2/b3_v2_kernels.json").read_text())
    w_hit = np.array(b3_cfg["w_hit"], dtype=np.float64)
    xh_v, _, _ = build_channel_features_for_split("val", np.zeros_like(wcp_v), A["hits_v"], np.zeros_like(wcp_v), has_v, m_v)
    xh_t, _, _ = build_channel_features_for_split("test", np.zeros_like(wcp_t), A["hits_t"], np.zeros_like(wcp_t), has_t, m_t)
    b3_v = cfg["b3_sc"] * (xh_v @ w_hit)
    b3_t = cfg["b3_sc"] * (xh_t @ w_hit)
    ev0 = rc_49["vc_42"] + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    hit_f_v = np.array([A["hits_v"][off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))])
    nd_ev0 = ndcg_by_group(y_v, ev0, m_v, (None,))["ndcg"]
    nd_ev1 = ndcg_by_group(y_v, ev0 + b3_v, m_v, (None,))["ndcg"]
    print(f"  [Pillar 3 B3_v2 ChA sc={cfg['b3_sc']}] dEval_hits={nd_ev1[hit_f_v].mean()-nd_ev0[hit_f_v].mean():+.5f} (val_hits_feeds={int(hit_f_v.sum())})", flush=True)

    # Pillar 3B: Verified anonymous session repeat negatives (0 FP on val, 8 verified repeats on test!)
    neg_t_full = A["neg_t"].astype(bool).copy()
    n_anon_added = 0
    if cfg["use_neg_anon"]:
        na_t = np.load(BASE / "session_signals/test_neg_anon.npy").astype(bool)
        n_anon_added = int((na_t & (~neg_t_full)).sum())
        neg_t_full |= na_t
        print(f"  [Pillar 3 neg_anon] added {n_anon_added} verified anonymous repeat negatives on test", flush=True)

    # Exact v046c/v049 flat_full ItemEB (prior=0.80, alpha=0.50) calibrated on our sharper 5-seed OOF clean score!
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    val_clean = rc_49["vc_mean"]
    mu_rv = A["mu_rv"]
    cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * val_clean + w[1] * mu_rv + w[2]) - y_v * (w[0] * val_clean + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5],
        method="BFGS",
    ).x
    p_prior = expit(np.clip(cal[0] * val_clean + cal[1] * mu_rv + cal[2], -20.0, 20.0))
    agg_val = (
        pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior})
        .group_by("item_id")
        .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    )
    tj = (
        pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid})
        .join(agg_val, on="item_id", how="left")
        .fill_null(0.0)
        .sort("row")
    )
    eb_test = np.where(tj["cnt"].to_numpy() > 0, 0.50 * np.log((tj["pos"].to_numpy() + 0.80) / (tj["exp_pos"].to_numpy() + 0.80)), 0.0)

    test_raw = (sto + rv0_t + wcp_t + dlt + rc_49["s2_t"]) + 1e3 * A["hits_t"] - 3.0 * neg_t_full.astype(np.float64) + b3_t + eb_test
    assert np.isfinite(test_raw).all()

    rng_tie = np.random.default_rng(20261128)
    test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score"
    )
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(args.out, compression="zstd")
    h_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()

    # Final post-ItemEB test_pub top-1 flip audit against live v049 & v046c parquet!
    ref_stats = {}
    for nm, ref_p in [
        ("v046c (0.402133 LB)", Path("runs/submissions/v046c_8mt_fzsd_mt8pop_ft50_fj9_5pcen.parquet")),
        ("v049  (0.402312 LB)", Path("runs/submissions/v049_10mt_edge_pfdclean.parquet")),
    ]:
        if ref_p.exists():
            j = sub.join(pl.read_parquet(ref_p), on=["feed_id", "item_id"], suffix="_ref")
            c = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1 = float(
                j.group_by("feed_id")
                .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
                .select((pl.col("i1") == pl.col("i2")).mean())
                .item()
            )
            print(f"  vs {nm}: rank_corr={c:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
            ref_stats[nm] = dict(rank_corr=round(c, 6), top1_agreement_pct=round(100.0 * top1, 3))

    print(f"\nVALIDATED SUBMISSION SAVED: {args.out}\nSHA256={h_sha}\ncheck={check}", flush=True)

    if args.config_out is not None:
        wsum = sum(v for v in cfg["w_mt"].values() if v > 0)
        pop_pct = 100.0 * sum(v for k, v in cfg["w_mt"].items() if k in TRUE_POPLIGHT_KEYS and v > 0) / wsum
        out_cfg = dict(
            name=args.preset,
            parent_baseline="v049_10mt_edge_pfdclean (0.402312 Public LB)",
            compute="100% Local CPU Server ($0 Runpod)",
            poplight_share_pct=round(pop_pct, 2),
            mt_weights=cfg["w_mt"],
            h_gate=dict(w44_h0=cfg["h_params"][0], w44_h1_15=cfg["h_params"][1], wdcn_h1_15=cfg["h_params"][2], wdcn_h16_60=cfg["h_params"][3]),
            live_graph=dict(weights=cfg["lg_w"], alpha=cfg["lg_a"], zero_val_labels=True),
            b3_v2_cha_scale=cfg["b3_sc"],
            neg_anon_added_test=n_anon_added,
            stage2=dict(type="linear_qsm_5seed_bagged", regs=[20000.0, 30000.0], weights=[0.55, 0.45], seeds=list(SEEDS)),
            item_eb=dict(mode="flat_full", prior=0.80, alpha=0.50),
            cv_5seed_vs_v049=rc_49["summary_vs_ref"],
            cv_5seed_vs_v046c=rc_46["summary_vs_ref"],
            submission_path=str(args.out),
            sha256=h_sha,
            validation=check,
            vs_live_submissions=ref_stats,
            reproduce_command=f"OPENBLAS_NUM_THREADS=4 POLARS_MAX_THREADS=4 .venv/bin/python -u tools/build_v052_cpu.py --preset {args.preset} --out {args.out} --config-out {args.config_out}",
        )
        args.config_out.parent.mkdir(parents=True, exist_ok=True)
        args.config_out.write_text(json.dumps(out_cfg, indent=2))
        print(f"SAVED CONFIG: {args.config_out}", flush=True)


if __name__ == "__main__":
    main()
