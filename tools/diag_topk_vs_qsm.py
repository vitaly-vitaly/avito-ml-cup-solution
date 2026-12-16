"""Solve the EXACT mystery: why did R292 & TSG give massive dQSM_late = -0.00191 yet dNDCG_late = -0.00102 on top of v042a?!
Checks NDCG@1, @3, @5, @10, @30, @full + Top-5 vs Tail QSM + Fresh vs Warm precision across fit/tune/late/llong!
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits

NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1"); PULL = Path("runs/v042/pod_pull")
V7, R1, R2, TSG = PULL / "counter_v7", PULL / "rankers_292k_graph", PULL / "rankers_292k_v2", PULL / "topset_graft"


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    st_ic_v = np.load(NN / "val/st_ic.npy"); fresh_v = st_ic_v == 0
    fit_v, tune_v, late_v = splits(); llong_v = late_v & (m_v > 150)

    # Exact v042a
    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0 = v023_zv + 0.075 * (M_zv - L_zv); mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_c = np.column_stack([bz0 * sd_rv, mu_rv, np.ones(len(y_v))])
    rc = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - y_v * (Xv_c @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz0, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    s1_0 = (0.25 * tg + 0.75 * (rc[0] * sd_rv)) * bz0
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1 = np.load("runs/mega-counter-v2/val_b1.npy"); b1 = np.where(has_v, b1 - b1[~has_v].mean(), 0.0)
    v6 = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"); v6 = np.where(has_v, v6 - v6[~has_v].mean(), 0.0)
    d6 = np.where(has_v, np.load(V7 / "val_V7_XGB_d6_pure.npy").astype(np.float64), 0.0)
    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]]).astype(np.float32)
    b42a_e = s1_0 + 0.95 * (0.40 * b1 + 0.25 * v6 + 0.35 * d6) + 1e3 * hits_v - 3.0 * neg_v
    X1a = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v])
    X2a = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]])
    o1a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X1a, X1a[:1], y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X2a, X2a[:1], y_v, m_v, reg=1000.0)
    s42a = b42a_e + 0.60 * o1a + 0.40 * o2a

    r1_cb = 0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy")
    r1_xg = 0.42 * np.load(R1 / "val_R292_XGB_BCE_d6.npy") + 0.58 * np.load(R1 / "val_R292_XGB_LG63.npy")
    tsg_s = 0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy")

    cutoffs = (1, 3, 5, 10, 30, None)
    r0 = ndcg_by_group(y_v, s42a, m_v, cutoffs)
    print("=== [1] TOP-K NDCG BREAKDOWN ON LATE SPLIT (v042a BASE vs +R292 vs +TSG) ===", flush=True)
    for tag, sc in [
        ("v042a + 0.50*R292v1_CB", s42a + 0.50 * r1_cb),
        ("v042a + 0.50*R292v1_XGB", s42a + 0.50 * r1_xg),
        ("v042a + 0.35*TSG_self3", s42a + 0.35 * tsg_s),
        ("v042a + 0.25*R292v1_CB", s42a + 0.25 * r1_cb),
        ("v042a + 0.25*R292v1_XGB", s42a + 0.25 * r1_xg),
    ]:
        r = ndcg_by_group(y_v, sc, m_v, cutoffs)
        cols = " ".join(f"@{c if c else 'all'}={r[f'ndcg_at_{c}' if c else 'ndcg'][late_v].mean()-r0[f'ndcg_at_{c}' if c else 'ndcg'][late_v].mean():+.5f}" for c in cutoffs)
        print(f"  {tag:24s} [LATE]: {cols}", flush=True)
        cols_f = " ".join(f"@{c if c else 'all'}={r[f'ndcg_at_{c}' if c else 'ndcg'][fit_v].mean()-r0[f'ndcg_at_{c}' if c else 'ndcg'][fit_v].mean():+.5f}" for c in cutoffs)
        print(f"  {tag:24s} [FIT ]: {cols_f}", flush=True)

    # Check if R292_XGB & TSG systematically demote/promote fresh (st_ic==0) items at Top-5 of late feeds!
    print("\n=== [2] TOP-5 FRESH ITEM SHARE & PRECISION ON LATE ===", flush=True)
    co = np.r_[0, np.cumsum(m_v)]
    for tag, sc in [("v042a", s42a), ("+0.50*R292_CB", s42a + 0.50 * r1_cb), ("+0.50*R292_XGB", s42a + 0.50 * r1_xg), ("+0.35*TSG_self3", s42a + 0.35 * tsg_s)]:
        fr_top1, fr_top5, hit_top1, hit_top1_fr, hit_top1_wm = [], [], [], [], []
        for f in np.flatnonzero(late_v):
            sl = slice(co[f], co[f + 1])
            ord_i = np.argsort(-sc[sl])
            top5 = ord_i[:5]
            fr = fresh_v[sl]; yy = y_v[sl]
            fr_top1.append(fr[top5[0]])
            fr_top5.append(fr[top5].mean())
            hit_top1.append(yy[top5[0]])
            if fr[top5[0]]: hit_top1_fr.append(yy[top5[0]])
            else: hit_top1_wm.append(yy[top5[0]])
        print(f"  {tag:16s} | top1_fresh={np.mean(fr_top1):.4f} top5_fresh={np.mean(fr_top5):.4f} | P@1={np.mean(hit_top1):.5f} (fresh={np.mean(hit_top1_fr):.5f}, warm={np.mean(hit_top1_wm):.5f})", flush=True)

    # Check if removing R292's fresh-vs-warm mean shift (or gating R292 on warm vs fresh!) fixes late!
    print("\n=== [3] FRESH-CENTERED R292_XGB (remove st_ic==0 level shift!) ON LATE ===", flush=True)
    for tag, r in [("R292_XGB", r1_xg), ("R292_CB", r1_cb), ("TSG_self3", tsg_s)]:
        # Center within fresh and within warm separately!
        r_fix = r.copy()
        r_fix[fresh_v] -= r[fresh_v].mean()
        r_fix[~fresh_v] -= r[~fresh_v].mean()
        for nm, rr in [("raw", r), ("fresh_centered", r_fix), ("warm_only", np.where(fresh_v, 0.0, r - r[~fresh_v].mean()))]:
            nd = ndcg_by_group(y_v, s42a + 0.40 * rr, m_v, (None,))["ndcg"]
            print(f"  {tag:10s} [{nm:14s}] | all={nd.mean()-r0['ndcg'].mean():+.5f} fit={nd[fit_v].mean()-r0['ndcg'][fit_v].mean():+.5f} tune={nd[tune_v].mean()-r0['ndcg'][tune_v].mean():+.5f} late={nd[late_v].mean()-r0['ndcg'][late_v].mean():+.5f} ll={nd[llong_v].mean()-r0['ndcg'][llong_v].mean():+.5f}", flush=True)


if __name__ == "__main__":
    main()
