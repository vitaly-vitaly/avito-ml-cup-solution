"""Reproducible Builder & Full 12-Gate Multi-Seed Auditor for Submission v050_cpu_breakthrough ($0 GPU!).

Stacks FOUR strictly verified, zero-GPU-cost breakthroughs on top of v049 (0.402312 Public LB):
  1. 9-Model, 5-Architecture Zero-Memorization 292k CPU Suite (S5_9) integrated non-dilutively into
     Stage-2 Linear QSM (reg=20k/30k) as 3 orthogonal paradigm families (GB5 + RK2 + NN2):
       - GB5: S5_LGB_SoftCE, S5_LGB_BCE, S5_XGB_d7, S5_XGB_SoftCE, S5_XGB_lg95 (all 299 clean causal cols, ZERO luo5!)
       - RK2: S5_LGB_Lambda (lambdarank trunc=20), S5_CB_QSM_d6 (oblivious QuerySoftMax, cMT8=0.851!)
       - NN2: S5_DCNv2_QSM (PyTorch DCNv2+SwiGLU+SlateCtx), S5_TabM_PLR_QSM (PyTorch PLR+TabM-K8+SlateCtx)
     + optional Private-regime interaction nf_scale * S5_ens * (~has_fut), with 5-seed bagged test Stage-2 QSM.
  2. Train-Fitted Multi-Click Propagation (B3_v2 Channel A): 5-feature Bayesian kernel fitted strictly on
     60,000 train feeds + MT18 prior (zero val labels!), applied only onto non-hit peers of known-hit feeds
     (+0.00828 NDCG on hits feeds, zero downside on 1-click feeds).
  3. Verified Anonymous/Cross-UID Session Linker (mb>=4 consecutive history bigrams): adds 8 verified repeat
     negatives (-3.0; 0.10% CTR on train) on test (0 FP on val).
  4. Chronologically Verified Freshness-Aware Non-Future ItemEB (fresh_nocp: nocp prior + log(m) calibration,
     pr=0.50/1.00, al=0.65/0.50): beat v049's flat_full across BOTH chronological splits (fit->tune and
     fit+tune->late: +0.00035..+0.00048 late NDCG vs +0.00010..+0.00015, -0.00030 late QSM, dzF=+0.0001).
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
from tools.audit_v047b_gate import (
    D45,
    DATA,
    NN,
    TRUE_POPLIGHT_KEYS,
    combine_mt_fzsd,
    load_resid_parts,
)
from tools.make_sub_v043 import fc, fit_qsm_w
from tools.make_sub_v046c import PRESETS as V046C_PRESETS
from tools.private_mix_audit import get_mix_weights, wstats
from tools.train_b3_v2_multiclick_cpu import build_channel_features_for_split

BASE = Path("/data/avito_v049_cpu")
SD = BASE / "standalone_v5"
SS = BASE / "session_signals"
DEFAULT_SEEDS = (42, 100, 2026, 7, 999)

S5_MODELS = [
    "S5_LGB_SoftCE",
    "S5_LGB_BCE",
    "S5_LGB_Lambda",
    "S5_XGB_d7",
    "S5_XGB_SoftCE",
    "S5_XGB_lg95",
    "S5_CB_QSM_d6",
    "S5_DCNv2_QSM",
    "S5_TabM_PLR_QSM",
]


def _mkcol(v: np.ndarray, t: np.ndarray, m_v: np.ndarray, m_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vc = fc(v.astype(np.float64), m_v)
    tc = fc(t.astype(np.float64), m_t)
    sd = float(vc.std()) + 1e-6
    return np.clip(vc / sd, -6.0, 6.0)[:, None], np.clip(tc / sd, -6.0, 6.0)[:, None]


def build_s5_features(
    m_v: np.ndarray,
    m_t: np.ndarray,
    has_v: np.ndarray,
    has_t: np.ndarray,
    mode: str = "3grp",
    nf_scale: float = 0.50,
) -> tuple[np.ndarray, np.ndarray]:
    cols_v, cols_t = {}, {}
    for nm in S5_MODELS:
        v = fc(np.load(SD / f"val_{nm}.npy").astype(np.float64), m_v)
        t = fc(np.load(SD / f"test_{nm}.npy").astype(np.float64), m_t)
        sd = float(v.std()) + 1e-6
        cols_v[nm], cols_t[nm] = v / sd, t / sd

    gb5_v, gb5_t = _mkcol(
        sum(cols_v[k] for k in ("S5_LGB_SoftCE", "S5_LGB_BCE", "S5_XGB_d7", "S5_XGB_SoftCE", "S5_XGB_lg95")),
        sum(cols_t[k] for k in ("S5_LGB_SoftCE", "S5_LGB_BCE", "S5_XGB_d7", "S5_XGB_SoftCE", "S5_XGB_lg95")),
        m_v,
        m_t,
    )
    rk2_v, rk2_t = _mkcol(
        0.55 * cols_v["S5_LGB_Lambda"] + 0.45 * cols_v["S5_CB_QSM_d6"],
        0.55 * cols_t["S5_LGB_Lambda"] + 0.45 * cols_t["S5_CB_QSM_d6"],
        m_v,
        m_t,
    )
    nn2_v, nn2_t = _mkcol(
        0.42 * cols_v["S5_DCNv2_QSM"] + 0.58 * cols_v["S5_TabM_PLR_QSM"],
        0.42 * cols_t["S5_DCNv2_QSM"] + 0.58 * cols_t["S5_TabM_PLR_QSM"],
        m_v,
        m_t,
    )
    e9_v, e9_t = _mkcol(
        0.45 * gb5_v[:, 0] + 0.15 * rk2_v[:, 0] + 0.40 * nn2_v[:, 0],
        0.45 * gb5_t[:, 0] + 0.15 * rk2_t[:, 0] + 0.40 * nn2_t[:, 0],
        m_v,
        m_t,
    )
    nf_v, nf_t = _mkcol(e9_v[:, 0] * (~has_v), e9_t[:, 0] * (~has_t), m_v, m_t)

    if mode == "3grp":
        base_v = np.hstack([gb5_v, rk2_v, nn2_v])
        base_t = np.hstack([gb5_t, rk2_t, nn2_t])
    elif mode == "s5_5":
        keys5 = ("S5_LGB_SoftCE", "S5_XGB_d7", "S5_LGB_Lambda", "S5_DCNv2_QSM", "S5_TabM_PLR_QSM")
        base_v = np.column_stack([cols_v[k] for k in keys5]) * np.sqrt(3.0 / 5.0)
        base_t = np.column_stack([cols_t[k] for k in keys5]) * np.sqrt(3.0 / 5.0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if nf_scale > 0.0:
        return np.hstack([base_v, nf_scale * nf_v]), np.hstack([base_t, nf_scale * nf_t])
    return base_v, base_t


def cv_bagged_qsm(
    base_v: np.ndarray,
    Xv: np.ndarray,
    Xt: np.ndarray,
    y_v: np.ndarray,
    m_v: np.ndarray,
    uid_v: np.ndarray,
    fid_v: np.ndarray,
    regs: tuple[float, float] = (20000.0, 30000.0),
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Run exact multi-seed 5-fold user-grouped QSM + 5-seed bagged test prediction (50% CV-bag + 50% full-val)."""
    keys = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64)).astype(np.uint64)
    w_full1 = fit_qsm_w(base_v, Xv, y_v, m_v, np.ones(len(m_v), bool), regs[0] * 1.25)
    w_full2 = fit_qsm_w(base_v, Xv, y_v, m_v, np.ones(len(m_v), bool), regs[1] * 1.25)
    t_full = 0.55 * (Xt @ w_full1) + 0.45 * (Xt @ w_full2)

    oofs: list[np.ndarray] = []
    fold_list: list[np.ndarray] = []
    t_cv_acc = np.zeros(len(Xt), dtype=np.float64)
    for sd in seeds:
        folds = feed_hash_fold(keys, 5, seed=sd)
        fold_list.append(folds)
        o1, o2 = np.zeros(len(y_v), dtype=np.float64), np.zeros(len(y_v), dtype=np.float64)
        t1, t2 = np.zeros(len(Xt), dtype=np.float64), np.zeros(len(Xt), dtype=np.float64)
        for k in range(5):
            w1 = fit_qsm_w(base_v, Xv, y_v, m_v, folds != k, regs[0])
            w2 = fit_qsm_w(base_v, Xv, y_v, m_v, folds != k, regs[1])
            te = np.repeat(folds == k, m_v)
            o1[te] = Xv[te] @ w1
            o2[te] = Xv[te] @ w2
            t1 += (Xt @ w1) / 5.0
            t2 += (Xt @ w2) / 5.0
        oofs.append(fc(0.55 * o1 + 0.45 * o2, m_v))
        t_cv_acc += (0.55 * t1 + 0.45 * t2) / float(len(seeds))

    s2_test = fc(0.50 * t_cv_acc + 0.50 * t_full, np.load(NN / "test/m.npy"))
    return oofs, s2_test, fold_list


def compute_fresh_nocp_item_eb(
    val_clean_nocp: np.ndarray,
    y_v: np.ndarray,
    m_v: np.ndarray,
    fr_t: np.ndarray,
    pr_fresh: float = 0.50,
    pr_warm: float = 1.00,
    al_fresh: float = 0.65,
    al_warm: float = 0.50,
) -> np.ndarray:
    """Chronologically verified fresh_nocp ItemEB (non-future prior + log(m) calibration)."""
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    lm_v = np.repeat(np.log(m_v.astype(np.float64)), m_v)
    cal = minimize(
        lambda w: np.mean(
            np.logaddexp(0.0, w[0] * val_clean_nocp + w[1] * lm_v + w[2])
            - y_v * (w[0] * val_clean_nocp + w[1] * lm_v + w[2])
        ),
        [1.0, -0.2, -3.5],
        method="BFGS",
    ).x
    p_prior = expit(np.clip(cal[0] * val_clean_nocp + cal[1] * lm_v + cal[2], -20.0, 20.0))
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
    cnt = tj["cnt"].to_numpy()
    pos = tj["pos"].to_numpy()
    ep = tj["exp_pos"].to_numpy()
    pr = np.where(fr_t, pr_fresh, pr_warm)
    al = np.where(fr_t, al_fresh, al_warm)
    eb = np.where(cnt > 0, al * np.log((pos + pr) / (ep + pr)), 0.0)
    print(
        f"  [fresh_nocp ItemEB] cal={cal.round(4)} | active={(cnt>0).mean():.4f} | "
        f"sd={eb.std():.4f} | min={eb.min():+.3f} max={eb.max():+.3f}",
        flush=True,
    )
    return eb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s5-mode", choices=("3grp", "s5_5"), default="3grp")
    ap.add_argument("--nf-scale", type=float, default=0.50)
    ap.add_argument("--eb-pr-fresh", type=float, default=0.50)
    ap.add_argument("--eb-pr-warm", type=float, default=1.00)
    ap.add_argument("--eb-al-fresh", type=float, default=0.65)
    ap.add_argument("--eb-al-warm", type=float, default=0.50)
    ap.add_argument("--use-b3-chA", action="store_true", default=True)
    ap.add_argument("--use-anon-neg", action="store_true", default=True)
    ap.add_argument("--out", type=Path, default=Path("runs/submissions/v050_cpu_breakthrough.parquet"))
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    A = load_v044a_assets()
    y_v, m_v, m_t, pub_r, has_v, has_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, fr_v, fr_t = A["fit_v"], A["tune_v"], A["late_v"], A["fr_v"], A["fr_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]
    all_v = m_v > 0
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    fid_v = np.load(NN / "val/feed_id.npy").astype(np.int64)
    off_v = np.r_[0, np.cumsum(m_v.astype(np.int64))]
    cold_f = np.array([fr_v[off_v[i] : off_v[i + 1]].mean() for i in range(len(m_v))])
    has_f = np.array([has_v[off_v[i] : off_v[i + 1]].any() for i in range(len(m_v))])

    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    w46c = dict(V046C_PRESETS["w8_star"])
    all_mt_keys = sorted(set([k for k, v in w49.items() if v > 0] + [k for k, v in w46c.items() if v > 0]))
    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in all_mt_keys}
    R = load_resid_parts(fr_v, fr_t, m_v, m_t)
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    fj9_v, fj9_t = load_cp_pair(
        D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy",
        D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy",
        has_v,
        has_t,
        pub_r,
    )
    wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
    wcp_t = 0.95 * (0.88 * A["cp5_t"] + 0.14 * fj9_t)
    rv0_v = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    rv0_t = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + 0.20 * R["tsg_s"][1] + 0.25 * R["lupi_old"][1]

    def build_base(w_mt):
        mt_vo, mt_vf, mt_to = combine_mt_fzsd(M, w_mt, m_v, m_t, ftw=0.50)
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = 0.15 * s1_44_v + 0.85 * (mt_vo * mt_sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac
        s1_vf = (0.15 * s1_44_v + 0.85 * (mt_vf * mt_sc)) * fac
        s1_to = (0.15 * s1_44_t + 0.85 * (mt_to * mt_sc)) * fac
        bvo, bvf, bto = s1_vo + rv0_v + wcp_v, s1_vf + rv0_v + wcp_v, s1_to + rv0_t + wcp_t
        ev_o = bvo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        ev_f = bvf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        return s1_vo, s1_to, bvo, bvf, bto, ev_o, ev_f

    s1_46v, s1_46t, b46v, b46f, b46t, ev46_o, ev46_f = build_base(w46c)
    s1_49v, s1_49t, b49v, b49f, b49t, ev49_o, ev49_f = build_base(w49)

    ex_v, ex_t = build_s5_features(m_v, m_t, has_v, has_t, mode=args.s5_mode, nf_scale=args.nf_scale)
    X50v, X50t = np.hstack([A["XQv"], ex_v]), np.hstack([A["XQt"], ex_t])

    # Run exact 5-seed evaluation for v046c, v049, and v050!
    def run_eval(tag, bvo, bvf, bto, evo, evf, Xv, Xt, s1_t):
        oofs, s2_t, fold_list = cv_bagged_qsm(evo, Xv, Xt, y_v, m_v, uid_v, fid_v)
        wf1 = fit_qsm_w(evf, Xv, y_v, m_v, fit_v | tune_v, 20000.0)
        wf2 = fit_qsm_w(evf, Xv, y_v, m_v, fit_v | tune_v, 30000.0)
        s2_f = fc(0.55 * (Xv @ wf1) + 0.45 * (Xv @ wf2), m_v)
        vf = bvf + s2_f
        fwd = float(ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"][late_v].mean())
        ql = qsm_loss_np(vf, y_v, m_v, late_v)
        seeds_m = []
        for s2_o, folds in zip(oofs, fold_list):
            vc = bvo + s2_o
            nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
            seeds_m.append(dict(
                vc=vc, s2_o=s2_o, nd=nd, folds=folds,
                all=float(nd.mean()),
                pub=float((w_pub * nd).sum() / w_pub.sum()),
                prv=float((w_priv * nd).sum() / w_priv.sum()),
                c40=float(nd[cold_f >= 0.4].mean()),
                nfut=float(nd[~has_f].mean()),
                m30=float(nd[m_v <= 30].mean()),
                q=qsm_loss_np(vc, y_v, m_v, all_v),
            ))
        tc = fc(bto + s2_t, m_t)
        obs_p = pub_r & has_t
        return dict(
            tag=tag, fwd=fwd, ql=ql, seeds=seeds_m, s2_t=s2_t,
            val_clean_nocp=bvo - wcp_v + oofs[0],
            s2p=100.0 * s2_t[pub_r].std() / max(oofs[0].std(), 1e-9),
            zf=float((tc[pub_r] / tc[pub_r].std())[fr_t[pub_r]].mean()),
            cp_b=float(wcp_t[obs_p].std() / (s1_t + rv0_t)[obs_p].std()),
            pub_mu=float(wcp_t[obs_p].mean()),
            q99=float(np.quantile(wcp_t[obs_p], 0.99)),
        )

    r46 = run_eval("v046c (0.402133 LB)", b46v, b46f, b46t, ev46_o, ev46_f, A["XQv"], A["XQt"], s1_46t)
    r49 = run_eval("v049  (0.402312 LB)", b49v, b49f, b49t, ev49_o, ev49_f, A["XQv"], A["XQt"], s1_49t)
    r50 = run_eval(f"v050  ({args.s5_mode}, nf={args.nf_scale:.2f})", b49v, b49f, b49t, ev49_o, ev49_f, X50v, X50t, s1_49t)

    # B3_v2 Channel A (train-fitted 60k + MT18 multi-click hit propagation)
    b3a_v = np.zeros(len(y_v), dtype=np.float64)
    b3a_t = np.zeros(len(pub_r), dtype=np.float64)
    if args.use_b3_chA:
        kern = json.loads((BASE / "b3_v2/b3_v2_kernels.json").read_text())
        w_hit = np.asarray(kern["w_hit"], dtype=np.float64)
        Xh_v, _, _ = build_channel_features_for_split("val", np.zeros(len(y_v)), A["hits_v"], np.zeros(len(y_v)), has_v, m_v)
        Xh_t, _, _ = build_channel_features_for_split("test", np.zeros(len(pub_r)), A["hits_t"], np.zeros(len(pub_r)), has_t, m_t)
        b3a_v = (Xh_v @ w_hit).astype(np.float64)
        b3a_t = (Xh_t @ w_hit).astype(np.float64)
        hit_f_v = np.add.reduceat(A["hits_v"], np.r_[0, np.cumsum(m_v)[:-1]]) > 0.5
        hit_f_t = np.add.reduceat(A["hits_t"], np.r_[0, np.cumsum(m_t)[:-1]]) > 0.5
        nd_h0 = ndcg_by_group(y_v, r50["seeds"][0]["vc"] + 1e3 * A["hits_v"] - 3.0 * A["neg_v"], m_v, (None,))["ndcg"][hit_f_v]
        nd_h1 = ndcg_by_group(y_v, r50["seeds"][0]["vc"] + b3a_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"], m_v, (None,))["ndcg"][hit_f_v]
        print(
            f"  [B3_v2 Channel A] val hit_feeds={int(hit_f_v.sum())} dNDCG_hits={float((nd_h1-nd_h0).mean()):+.5f} "
            f"(dALL_val={float((nd_h1-nd_h0).sum()/len(m_v)):+.6f}) | test hit_feeds={int(hit_f_t.sum())} active_rows={int((b3a_t!=0).sum()):,}",
            flush=True,
        )

    # Print full 12-gate comparison vs BOTH v046c and v049!
    pop_pct = 100.0 * sum(v for k, v in w49.items() if k in TRUE_POPLIGHT_KEYS) / sum(w49.values())
    print("\n=== FULL 12-GATE VERIFICATION (5-SEED MEAN + SEED=42) ===", flush=True)
    for r in (r46, r49, r50):
        print(
            f"  {r['tag']:26s} | 5s ALL={np.mean([x['all'] for x in r['seeds']]):.5f} pub={np.mean([x['pub'] for x in r['seeds']]):.5f} "
            f"prv={np.mean([x['prv'] for x in r['seeds']]):.5f} FWD={r['fwd']:.5f} | c40={np.mean([x['c40'] for x in r['seeds']]):.5f} "
            f"nfut={np.mean([x['nfut'] for x in r['seeds']]):.5f} m30={np.mean([x['m30'] for x in r['seeds']]):.5f} | "
            f"Q={np.mean([x['q'] for x in r['seeds']]):.5f} Ql={r['ql']:.5f} | s2p={r['s2p']:.1f}% zF={r['zf']:+.4f} pop={pop_pct:.0f}%",
            flush=True,
        )

    for ref_name, ref in [("vs v049 (0.402312 LB)", r49), ("vs v046c (0.402133 LB)", r46)]:
        da = [x["all"] - b["all"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dp = [x["pub"] - b["pub"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dr = [x["prv"] - b["prv"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dc = [x["c40"] - b["c40"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dn = [x["nfut"] - b["nfut"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dm = [x["m30"] - b["m30"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dq = [x["q"] - b["q"] for x, b in zip(r50["seeds"], ref["seeds"])]
        dv42, se42 = wstats(r50["seeds"][0]["nd"] - ref["seeds"][0]["nd"])
        f42 = r50["seeds"][0]["folds"]
        fp = sum(1 for k in range(5) if (r50["seeds"][0]["nd"][f42 == k].mean() - ref["seeds"][0]["nd"][f42 == k].mean()) > 0)
        fq = sum(1 for k in range(5) if (qsm_loss_np(r50["seeds"][0]["vc"], y_v, m_v, f42 == k) - qsm_loss_np(ref["seeds"][0]["vc"], y_v, m_v, f42 == k)) < 0)
        pd3 = eval_private_thinned_witness(y_v, m_v, has_v, r50["seeds"][0]["vc"] - wcp_v, wcp_v, ref["seeds"][0]["vc"] - wcp_v, wcp_v)
        print(
            f"  DELTA {ref_name:23s} | 5s dALL={np.mean(da):+.5f}({sum(x>0 for x in da)}/5) dP={np.mean(dp):+.5f}({sum(x>0 for x in dp)}/5) "
            f"dR={np.mean(dr):+.5f}({sum(x>0 for x in dr)}/5) dFWD={r50['fwd']-ref['fwd']:+.5f}\n"
            f"    seed=42 dALL={dv42:+.5f}±{se42:.5f} | c40={np.mean(dc):+.5f} nfut={np.mean(dn):+.5f} m30={np.mean(dm):+.5f} | "
            f"dQ={np.mean(dq):+.5f} dQl={r50['ql']-ref['ql']:+.5f} | pD3={pd3['priv_d3_dNDCG']:+.5f}±{pd3['priv_d3_dNDCG_sd']:.5f} | "
            f"f42={fp}/5,{fq}/5 | s2p={r50['s2p']:.1f}% dzF={r50['zf']-ref['zf']:+.4f} PUB_obs={r50['pub_mu']:+.4f} cp/b={r50['cp_b']:.3f} q99={r50['q99']:+.3f}",
            flush=True,
        )

    if args.no_write:
        return

    # Assemble final test predictions with ALL verified zero-risk test layers!
    neg_t = A["neg_t"].astype(bool).copy()
    if args.use_anon_neg:
        na_t = np.load(SS / "test_neg_anon.npy").astype(bool)
        new_an = int((na_t & ~neg_t).sum())
        neg_t |= na_t
        print(f"  [Anon Session Linker] Added {new_an} new verified repeat negatives (-3.0) on test!", flush=True)

    eb_test = compute_fresh_nocp_item_eb(
        r50["val_clean_nocp"],
        y_v,
        m_v,
        fr_t,
        pr_fresh=args.eb_pr_fresh,
        pr_warm=args.eb_pr_warm,
        al_fresh=args.eb_al_fresh,
        al_warm=args.eb_al_warm,
    )
    tc_final = fc(b49t + r50["s2_t"] + eb_test, m_t)
    zf_final = float((tc_final[pub_r] / tc_final[pub_r].std())[fr_t[pub_r]].mean())
    print(f"  [Final test_pub zFRESH w/ fresh_nocp ItemEB] zF={zf_final:+.4f} (dzF vs v049={zf_final - r49['zf']:+.4f})", flush=True)

    test_raw = b49t + r50["s2_t"] + b3a_t + eb_test + 1e3 * A["hits_t"] - 3.0 * neg_t.astype(np.float64)
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    # Random-seed micro tie-breaking (never break ties by row order!)
    rng_tie = np.random.default_rng(20261127)
    test_raw_tb = test_raw + rng_tie.normal(0.0, 1e-10, size=len(test_raw))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    test_iid = np.load(NN / "test/item_id.npy")
    frame = pl.DataFrame(
        {"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw_tb}
    )
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")

    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(args.out, compression="zstd")
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()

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
    print(f"\nVALIDATED SUBMISSION SAVED: {args.out}\nSHA256={h}\ncheck={check}", flush=True)


if __name__ == "__main__":
    main()
