"""Plateau audit, step 1: cache every component of v049 / v052a once (needs /data), verify v049 reproduction.

Writes runs/plateau_audit/cache/*.npy so that all later analyses run without /data and in seconds.
Reproduction check: rebuilds the v049 test score exactly like tools/audit_v047b_gate.py (--eb-mode flat) and
compares per-feed ranks with runs/submissions/v049_10mt_edge_pfdclean.parquet.

Usage:
  OPENBLAS_NUM_THREADS=8 POLARS_MAX_THREADS=8 .venv/bin/python -u -m tools.plateau_cache
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046c_waveA import load_cp_pair
from tools.audit_v047_gen3 import load_mt_with_swa
from tools.audit_v047b_gate import D45, NN, load_resid_parts
from tools.make_sub_v043 import cv_user_qsm, fc
from tools.make_sub_v046c import MT_NAMES as MT8_NAMES
from tools.private_mix_audit import get_mix_weights

OUT = Path("runs/plateau_audit/cache")
BASE = Path("/data/avito_v049_cpu")
GEN6 = ["MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972", "DCN1_full_g16_d256_tabm16_g6_s991"]


def save(name: str, arr) -> None:
    a = np.asarray(arr)
    if a.dtype == np.float64:
        a = a.astype(np.float32) if name not in ("y_v",) else a
    np.save(OUT / f"{name}.npy", a)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    A = load_v044a_assets()
    for k, v in A.items():
        if isinstance(v, np.ndarray):
            np.save(OUT / f"A_{k}.npy", v if k in ("XQv", "XQt") or v.dtype != np.float64 else v)
    y_v, m_v, m_t, pub_r, has_v, has_t = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    for k, v in W.items():
        np.save(OUT / f"W_{k}.npy", v)

    # MuonTabR / DCN members: train-only (tr), 5-fold val FT (ft), chronological fwd FT (fw), test FT (ft_t)
    names = MT8_NAMES + GEN6
    for k in names:
        d = load_mt_with_swa(k, m_v, m_t, swa_w=0.0)
        for kk in ("tr_v", "ft_v", "fw_v", "tr_t", "ft_t"):
            np.save(OUT / f"M_{k}__{kk}.npy", d[kk])
    (OUT / "mt_names.json").write_text(json.dumps(names))

    R = load_resid_parts(A["fr_v"], A["fr_t"], m_v, m_t)
    for k in ("r1_cb", "r1_xg", "tsg_s", "lupi_old"):
        np.save(OUT / f"R_{k}__v.npy", R[k][0])
        np.save(OUT / f"R_{k}__t.npy", R[k][1])
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    np.save(OUT / "fj9_v.npy", fj9_v)
    np.save(OUT / "fj9_t.npy", fj9_t)

    # v052a extras: LIVE-GRAPH members, history length, B3 channel A, anonymous repeat negatives
    for nm in ("LG_XGB_d6", "LG_XGB_lg63", "LG_LGB_BCE", "LG_CB_QSM_d6", "LG_Neural_QSM"):
        for sp in ("val", "test"):
            p = BASE / "live_graph/models" / f"{sp}_{nm}.npy"
            if p.exists():
                np.save(OUT / f"LG_{nm}__{sp}.npy", np.load(p).astype(np.float64))
    lg36_v = np.load(BASE / "live_graph/val_lg36.npy", mmap_mode="r")
    np.save(OUT / "lg_act_v.npy", (lg36_v[:, 0] > 0.0) | (lg36_v[:, 11] > 0.0))
    for sp in ("val", "test"):
        np.save(OUT / f"h_{sp}.npy", np.load(NN / sp / "h.npy").astype(np.int32))
        for c in ("user_id", "feed_id", "timestamp", "item_id", "category_id"):
            np.save(OUT / f"{c}_{sp}.npy", np.load(NN / sp / f"{c}.npy"))
        np.save(OUT / f"f5_{sp}.npy", np.load(NN / sp / "f5.npy").astype(np.float32))
    try:
        from tools.train_b3_v2_multiclick_cpu import build_channel_features_for_split

        w_hit = np.array(json.loads((BASE / "b3_v2/b3_v2_kernels.json").read_text())["w_hit"], dtype=np.float64)
        z_v, z_t = np.zeros(len(y_v)), np.zeros(len(pub_r))
        xh_v, _, _ = build_channel_features_for_split("val", z_v, A["hits_v"], z_v, has_v, m_v)
        xh_t, _, _ = build_channel_features_for_split("test", z_t, A["hits_t"], z_t, has_t, m_t)
        np.save(OUT / "b3_v.npy", xh_v @ w_hit)
        np.save(OUT / "b3_t.npy", xh_t @ w_hit)
    except Exception as e:  # noqa: BLE001
        print("B3 skipped:", e)
    p = BASE / "session_signals/test_neg_anon.npy"
    if p.exists():
        np.save(OUT / "neg_anon_t.npy", np.load(p).astype(bool))

    # ---- Reproduce v049 test scores exactly (audit_v047b_gate eval_candidate + flat ItemEB) ----
    from tools.audit_v047b_gate import combine_mt_fzsd

    Mv = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in names}
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    mt_vo, mt_vf, mt_to = combine_mt_fzsd(Mv, w49, m_v, m_t, 0.50)
    sc = s1_std / float(mt_vo.std())
    s1_vo = 0.15 * s1_44_v + 0.85 * mt_vo * sc
    s1_to = 0.15 * s1_44_t + 0.85 * mt_to * sc
    fac = s1_std / float(s1_vo.std())
    s1_vo, s1_to = s1_vo * fac, s1_to * fac
    rv = 0.25 * R["r1_cb"][0] + 0.35 * R["r1_xg"][0] + 0.20 * R["tsg_s"][0] + 0.25 * R["lupi_old"][0]
    rt = 0.25 * R["r1_cb"][1] + 0.35 * R["r1_xg"][1] + 0.20 * R["tsg_s"][1] + 0.25 * R["lupi_old"][1]
    wcp_v = 0.95 * (0.88 * A["cp5_v"] + 0.14 * fj9_v)
    wcp_t = 0.95 * (0.88 * A["cp5_t"] + 0.14 * fj9_t)
    ev_vo = s1_vo + rv + wcp_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    ev_to = s1_to + rt + wcp_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
    o1, t1 = cv_user_qsm(ev_vo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, t2 = cv_user_qsm(ev_vo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    s2_o, s2_t = fc(0.55 * o1 + 0.45 * o2, m_v), fc(0.55 * t1 + 0.45 * t2, m_t)
    vc = s1_vo + rv + wcp_v + s2_o
    mu_rv = A["mu_rv"]
    cal = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0] * vc + w[1] * mu_rv + w[2]) - y_v * (w[0] * vc + w[1] * mu_rv + w[2])), [1.0, 0.5, -3.5], method="BFGS").x
    p_prior = expit(np.clip(cal[0] * vc + cal[1] * mu_rv + cal[2], -20, 20))
    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    agg = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_prior}).group_by("item_id").agg(
        [pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_t = np.where(tj["cnt"].to_numpy() > 0, 0.5 * np.log((tj["pos"].to_numpy() + 0.8) / (tj["exp_pos"].to_numpy() + 0.8)), 0.0)
    np.save(OUT / "v049_s1_vo.npy", s1_vo)
    np.save(OUT / "v049_s1_to.npy", s1_to)
    np.save(OUT / "v049_s2_o.npy", s2_o)
    np.save(OUT / "v049_s2_t.npy", s2_t)
    np.save(OUT / "v049_eb_t.npy", eb_t)
    np.save(OUT / "wcp_v.npy", wcp_v)
    np.save(OUT / "wcp_t.npy", wcp_t)
    np.save(OUT / "rv_v.npy", rv)
    np.save(OUT / "rv_t.npy", rt)
    test_raw = ev_to + s2_t + eb_t
    np.save(OUT / "v049_test_raw.npy", test_raw)

    sub = pl.read_parquet("runs/submissions/v049_10mt_edge_pfdclean.parquet")
    fid_t = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    mine = pl.DataFrame({"feed_id": fid_t.astype(np.int32), "item_id": test_iid.astype(np.int32), "raw": test_raw}).group_by(
        ["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    j = mine.join(sub, on=["feed_id", "item_id"])
    j = j.with_columns(r1=pl.col("raw").rank("ordinal").over("feed_id"), r2=pl.col("score").rank("ordinal").over("feed_id"))
    agree = float((j["r1"] == j["r2"]).mean())
    sp = float(np.corrcoef(j["r1"].to_numpy(), j["r2"].to_numpy())[0, 1])
    top1 = float(j.group_by("feed_id").agg([pl.col("item_id").sort_by("raw").last().alias("a"), pl.col("item_id").sort_by("score").last().alias("b")]).select((pl.col("a") == pl.col("b")).mean()).item())
    print(f"v049 reproduction: exact-rank agreement={agree:.6f} rank-corr={sp:.8f} top1 agreement={top1:.6f} rows={len(j)}", flush=True)
    (OUT / "v049_repro.json").write_text(json.dumps(dict(rank_agree=agree, rank_corr=sp, top1=top1)))


if __name__ == "__main__":
    main()
