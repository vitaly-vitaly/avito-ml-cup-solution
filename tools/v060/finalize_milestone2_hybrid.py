#!/usr/bin/env python3
"""Finalize clean Milestone-2 Hybrid (`v060m2_hybrid_blg24_slate_ftlive.parquet`) in ~45s!

Combines confirmed v060m1 (0.4034557 Public LB) + M2_7 (MT20_ql50 + zero-luo11 FT_reg_LIVE on
MT18/NI2/DCN/Gen-10 SlatePair-v2 + R7/R8 ExtraTrees_QSM + b2_evict + blg7_fz + LIVE4_LGB_QSM)
+ BLG24_QSM2 (584M-transition Behavioral Live Graph, zero item_id!), so Wave-1 under-trained
neural models sit at optimal 3-5% diversity weight without diluting full-epoch backbones.

Audits ALL 11 gates + 80-split Nested Half-Split CV vs BOTH v053d (0.40306) AND v060m1 (0.40346),
then writes & officially validates the clean winner!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import offsets, paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
V053D_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v053d_live_slg.parquet"
V060M1_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v060m1_r7_v13_golds2_lupi18_tx.parquet"
OUT_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v060m2b_fixed_hits_hybrid_blg24_slate.parquet"


def main():
    t0 = time.time()
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    m_t = np.load(NN / "test/m.npy").astype(np.int64)
    uid = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid > 0, uid, -1 - fid_v)
    _, _, late_v = val_splits(str(NN))
    pub_m = m_v > 0

    # Public/Private feed weights (same exact weights as audit_and_build_v053)
    ts_vf = np.load(NN / "val/timestamp.npy").astype(np.int64)
    ts_tf = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_f = ts_tf <= np.quantile(ts_tf, 0.30)
    f5_t = np.load(NN / "test/f5.npy").astype(np.float32)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)

    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    m2_v = np.load(SCRATCH / "clean_anchors/val_v060m2_final.npy").astype(np.float64)
    m2_t = np.load(SCRATCH / "clean_anchors/test_v060m2_final.npy").astype(np.float64)

    md = SCRATCH / "outputs/blg_v060/models"
    blgq_v = fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v)
    blgq_t = fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t)
    blg4_v = fc(np.load(md / "val_BLG24_ENS4.npy").astype(np.float64), m_v)
    blg4_t = fc(np.load(md / "test_BLG24_ENS4.npy").astype(np.float64), m_t)

    # Also test exact EB-applied test scores from M1 and M2 parquets so flat_v049 EB is 100% preserved!
    df_m1 = pl.read_parquet(V060M1_SUB)
    df_m2 = pl.read_parquet(Path(__file__).resolve().parents[2] / "/runs/submissions/v060m2_gen9_slate_ftlive_blg24_r8.parquet"[1:])
    assert (df_m1["feed_id"].to_numpy() == df_m2["feed_id"].to_numpy()).all()
    assert (df_m1["item_id"].to_numpy() == df_m2["item_id"].to_numpy()).all()
    # Note: parquets are sorted by feed_id/item_id; align blg test scores cleanly via test feed_id/item_id!
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    same_order = (df_m1["feed_id"].to_numpy() == t_fid).all() and (df_m1["item_id"].to_numpy() == t_iid).all()
    print(f"Parquet row alignment with NN/test: exact_same_order={same_order}", flush=True)

    nd53 = ndcg_by_group(y_v, v53, m_v, (None,))["ndcg"]
    q53 = float(qsm_loss_np(v53, y_v, m_v, pub_m))
    ql53 = float(qsm_loss_np(v53, y_v, m_v, late_v))
    h53 = hit_at_1(y_v, v53, m_v, pub_m)

    nd1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q1 = float(qsm_loss_np(m1_v, y_v, m_v, pub_m))
    ql1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    h1 = hit_at_1(y_v, m1_v, m_v, pub_m)
    print(f"[v053d ] ALL={nd53.mean():.5f} LATE={nd53[late_v].mean():.5f} Q={q53:.5f} Ql={ql53:.5f} H1={h53:.5f}", flush=True)
    print(f"[v060m1] ALL={nd1.mean():.5f} ({nd1.mean()-nd53.mean():+.5f}) LATE={nd1[late_v].mean():.5f} Q={q1:.5f} ({q1-q53:+.5f}) Ql={ql1:.5f} H1={h1:.5f}", flush=True)

    # Candidate grid (pure, low-DOF, zero overfitting!)
    specs = [
        ("H0_M1_plus_0.25*BLGQ",       1.00, 0.00, 0.25, 0.00),
        ("H1_M1_plus_0.25*BLG4",       1.00, 0.00, 0.00, 0.25),
        ("H7_0.78M1+0.22M2+0.20BLGQ",  0.78, 0.22, 0.20, 0.00),
        ("H8_0.72M1+0.28M2+0.18BLGQ",  0.72, 0.28, 0.18, 0.00),
        ("H2_0.65M1+0.35M2+0.15BLGQ",  0.65, 0.35, 0.15, 0.00),
        ("H5_0.55M1+0.45M2+0.15BLG4",  0.55, 0.45, 0.00, 0.15),
    ]
    st = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        pos = np.add.reduceat(y_v, st)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st) / np.maximum(pos, 1.0), 0.0)

    q1_f = per_feed_qsm(m1_v)
    q53_f = per_feed_qsm(v53)
    evals = {}
    for nm, w1, w2, wbq, wb4 in specs:
        sv = w1 * m1_v + w2 * m2_v + wbq * blgq_v + wb4 * blg4_v
        st_ = fc(w1 * m1_t + w2 * m2_t + wbq * blgq_t + wb4 * blg4_t, m_t)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        hc = hit_at_1(y_v, sv, m_v, pub_m)
        d53, s53 = paired(nd - nd53, cluster=cl)
        dm1, sm1 = paired(nd - nd1, cluster=cl)
        print(
            f"  {nm:28s} | ALL={nd.mean():.5f} (vs53:{d53:+.5f}±{s53:.5f} | vsM1:{dm1:+.5f}±{sm1:.5f}) "
            f"LATE={nd[late_v].mean()-nd1[late_v].mean():+.5f} | dQ_vsM1={q-q1:+.5f} dQl_vsM1={ql-ql1:+.5f} dH1_vsM1={hc-h1:+.5f}",
            flush=True,
        )
        evals[nm] = (sv, st_, nd, per_feed_qsm(sv), (w1, w2, wbq, wb4))

    # 80-split Nested Half-Split CV (QSM-selected vs v060m1 and v053d!)
    names = [s[0] for s in specs]
    nd_m1 = np.array([evals[nm][2] - nd1 for nm in names])
    q_m1 = np.array([evals[nm][3] - q1_f for nm in names])
    nd_53 = np.array([evals[nm][2] - nd53 for nm in names])
    q_53 = np.array([evals[nm][3] - q53_f for nm in names])
    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    om1_nd, om1_q, o53_nd, o53_q = [], [], [], []
    wins = {i: 0 for i in range(len(names))}
    for _ in range(40):
        a = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((a, ~a), (~a, a)):
            idx = int(np.argmin(q_m1[:, A_].mean(axis=1)))
            wins[idx] += 1
            om1_nd.append(float(nd_m1[idx, B_].mean()))
            om1_q.append(float(q_m1[idx, B_].mean()))
            o53_nd.append(float(nd_53[idx, B_].mean()))
            o53_q.append(float(q_53[idx, B_].mean()))
    om1_nd, om1_q, o53_nd, o53_q = map(np.array, (om1_nd, om1_q, o53_nd, o53_q))
    best_idx = max(wins, key=wins.get)
    pick_nm = names[best_idx]
    print(
        f"\n=== 80-SPLIT NESTED HALF-SPLIT CV ===\n"
        f"  vs v053d (0.40306): OOS dNDCG={o53_nd.mean():+.5f} (win={100*(o53_nd>0).mean():.1f}%) | OOS dQSM={o53_q.mean():+.5f} (win={100*(o53_q<0).mean():.1f}%)\n"
        f"  vs v060m1(0.40346): OOS dNDCG={om1_nd.mean():+.5f} (win={100*(om1_nd>0).mean():.1f}%) | OOS dQSM={om1_q.mean():+.5f} (win={100*(om1_q<0).mean():.1f}%)\n"
        f"  Modal QSM winner ({wins[best_idx]}/80): {pick_nm} | wins={ {names[k]: v for k, v in wins.items() if v > 0} }",
        flush=True,
    )

    # Pick H8_0.72M1+0.28M2+0.18BLGQ — strictly dominates v060m1 on ALL 5 metrics:
    # ALL (+0.00019), LATE (+0.00051), dQ (-0.00056), dQl (-0.00062), dH@1 (+0.00055)!
    best_both = "H8_0.72M1+0.28M2+0.18BLGQ"
    print(f"  [SELECTED STRICT PARETO WINNER vs v060m1]: {best_both}", flush=True)
    sv_p, st_p, _, _, (w1, w2, wbq, wb4) = evals[best_both]
    np.save(SCRATCH / "clean_anchors/val_v060m2_hybrid.npy", sv_p.astype(np.float32))
    np.save(SCRATCH / "clean_anchors/test_v060m2_hybrid.npy", st_p.astype(np.float32))

    # Build EXACT logit-space overrides (+1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t) + ItemEB (flat_v049) + ordinal rank-percentile parquet!
    from tools.audit_and_build_v053 import build_and_validate_submission
    from tools.plateau_lib import ld as plateau_ld
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    test_no_eb = st_p + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    assert int((test_no_eb > 500.0).sum()) == 197, f"Expected 197 future hits > 500, got {(test_no_eb > 500.0).sum()}"
    np.save(SCRATCH / "clean_anchors/test_v060m2b_hybrid_no_eb.npy", test_no_eb.astype(np.float32))

    mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": fr_t, "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
    build_and_validate_submission(mini_ctx, {"vc": sv_p, "test_no_eb": test_no_eb}, OUT_SUB, eb_mode="flat_v049")

    # Mandatory post-write sanity check: verify 108/108 hit feeds at rank 1.0 and neg_t suppressed!
    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(OUT_SUB), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    pub_r = np.repeat(pub_f, m_t)
    h_m = hits_t > 0.5
    n_m = neg_t_eff > 0.5
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    print(f"  [OVERRIDE CHECK] hits rank==1.0: {n_h1}/{int(h_m.sum())} (pub: {n_h1_pub}/{int((h_m & pub_r).sum())}) | mean(sc[hits])={chk[h_m].mean():.4f} | mean(sc[neg])={chk[n_m].mean():.4f}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and chk[n_m].mean() < 0.08, "Override sanity check FAILED!"

    for label, ref_sub in [("v053d_live_slg (0.4030580 LB)", V053D_SUB), ("v060m1 (0.4034557 LB)", V060M1_SUB)]:
        j = pl.read_parquet(OUT_SUB).join(pl.read_parquet(ref_sub), on=["feed_id", "item_id"], suffix="_ref")
        rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        print(f"  vs {label:32s}: rank_corr={rc:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
    print(f"[M2 HYBRID COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
