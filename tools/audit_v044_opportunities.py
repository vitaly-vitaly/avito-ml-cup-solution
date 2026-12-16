"""Comprehensive 30-second Diagnostic Audit for v044 Breakthrough Planning:
  Q1: Fresh-vs-Warm lag bias in v042a vs v043 (exact recovery from removing warm-over-fresh bias in R292/TSG!)
  Q2: Existing unused signals check on v042a (semantic_sequence, ftv_6M, M-L reweight)
  Q3: Multi-click within-feed intent clustering & f5 Counter-Physics cross-candidate propagation (ALL & LATE!)
  Q4: Error taxonomy on LATE split (wrong-cat vs same-cat wrong-item vs fresh-item miss vs M>150)
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init, raw_column
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.make_sub_v043 import fc, qsm_loss
from tools.score_global_choices import splits

NN = Path("artifacts/nn"); DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1"); PULL = Path("runs/v042/pod_pull")
V7, V8, FJ, R1, R2, TSG, FT533, LUPI = [
    PULL / x for x in ("counter_v7", "counter_v8_533k", "f5_traj_nn", "rankers_292k_graph", "rankers_292k_v2", "topset_graft", "ft533_random", "lupi_v043")
]


def main():
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    cat_v = np.load(NN / "val/category_id.npy")
    st_v = np.load(NN / "val/st_ic.npy"); fresh_v = st_v == 0
    eidx_v = np.load(NN / "val/item_id__embedding_idx.npy")
    meta = json.loads((DATA / "val/item_embeddings/data.meta").read_text())
    emb_v = np.memmap(DATA / "val/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
    f1_v, f2_v, f5_v = [raw_column("val", c).astype(np.float32) for c in ("f1", "f2", "f5")]

    fit_v, tune_v, late_v = splits(); llong_v = late_v & (m_v > 150)
    r_fit, r_late = np.repeat(fit_v, m_v), np.repeat(late_v, m_v)

    # Build exact v042a
    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz0 = v023_zv + 0.075 * (M_zv - L_zv); mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_c = np.column_stack([bz0 * sd_rv, mu_rv, np.ones(len(y_v))])
    rc = minimize(lambda w: np.mean(np.logaddexp(0, Xv_c @ w) - y_v * (Xv_c @ w)), [1, 1, 0], method="BFGS").x
    tg, _ = fit_init(bz0, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    s1_0 = (0.25 * tg + 0.75 * (rc[0] * sd_rv)) * bz0
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    oof_cb6 = np.load(V7 / "oof_V7_CB6_pure.npy"); oof_b1 = np.load("runs/mega-counter-v2/oof_b1.npy")
    cb_bias = float(oof_cb6[has_tr].mean() - (oof_b1[has_tr].mean() - oof_b1[~has_tr].mean()))
    def lcp(p, center=False, bias=0.0):
        a = np.load(p).astype(np.float64)
        return np.where(has_v, a - (a[~has_v].mean() if center else bias), 0.0)
    b1 = lcp("runs/mega-counter-v2/val_b1.npy", True)
    v6 = lcp("runs/v042/counter_v6/val_V6_LGB31_3s.npy", True)
    d6 = lcp(V7 / "val_V7_XGB_d6_pure.npy")
    lg = lcp(V7 / "val_V7_XGB_lg47_pure.npy")
    cb6 = lcp(V7 / "val_V7_CB6_pure.npy", False, cb_bias)
    nn = lcp(FJ / "val_traj_nn.npy")
    v8d = lcp(V8 / "val_V8_533k_XGB_d6.npy")
    v8l = lcp(V8 / "val_V8_533k_XGB_lg63.npy")
    v8c = lcp(V8 / "val_V8_533k_CB7.npy", False, cb_bias)
    cp42a = 0.40 * b1 + 0.25 * v6 + 0.35 * d6
    cp5 = 0.14*b1 + 0.14*v6 + 0.14*d6 + 0.12*lg + 0.06*cb6 + 0.06*nn + 0.16*v8d + 0.11*v8l + 0.07*v8c

    hits_v, _, _ = fixed_hits("val"); neg_v = same_user_repeat_neg_mask("val")
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in ["ev_rat_t3","ev_rat_t7","ev_log_s2","ev_rat_s2","ev_log_s3","ev_rat_s3","ev_log_s9","ev_rat_s9","ev_log_s12","ev_rat_s12"]]).astype(np.float32)

    b42a_c = s1_0 + 0.95 * cp42a; b42a_e = b42a_c + 1e3 * hits_v - 3.0 * neg_v
    X1a = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v])
    X2a = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]])
    o1a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X1a, X1a[:1], y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(b42a_e, np.zeros(1), X2a, X2a[:1], y_v, m_v, reg=1000.0)
    s42a_c = b42a_c + 0.60 * o1a + 0.40 * o2a
    s42a_e = b42a_e + 0.60 * o1a + 0.40 * o2a
    nd42 = ndcg_by_group(y_v, s42a_e, m_v, (None,))["ndcg"]

    print("=== [Q1] FRESH vs WARM POSITIVE RATE & CALIBRATION (FIT vs LATE) ===", flush=True)
    for nm, rm in [("FIT ", r_fit), ("LATE", r_late)]:
        print(f"  {nm}: y_fresh={y_v[rm & fresh_v].mean():.5f} y_warm={y_v[rm & ~fresh_v].mean():.5f} (ratio={y_v[rm & fresh_v].mean()/y_v[rm & ~fresh_v].mean():.3f}) | s42a_fr={s42a_c[rm & fresh_v].mean():.4f} wm={s42a_c[rm & ~fresh_v].mean():.4f} (gap={s42a_c[rm & ~fresh_v].mean()-s42a_c[rm & fresh_v].mean():+.4f})", flush=True)

    # Check adding clean ZERO-WARM-BIAS components to v042a!
    lupi_dz = np.mean([zscore(np.load(LUPI / n / "val_scores.npy").astype(np.float64), m_v) - zscore(np.load(f"{o}/val_scores.npy").astype(np.float64), m_v) for n, o in [("LUPI_L2", "runs/seq/pod_sync2/L2"), ("LUPI_L3", "runs/seq/pod_sync2/L3"), ("LUPI_M4", "runs/takeover/2026-11-17/remote4090/M4")]], axis=0)
    ft_l3 = zscore(np.load(FT533 / "FT533_L3/val_scores.npy").astype(np.float64), m_v) - zscore(np.load("runs/seq/pod_sync2/L3/val_scores.npy").astype(np.float64), m_v)
    r1_cb = 0.50 * np.load(R1 / "val_R292_CB_QSM_d6.npy") + 0.50 * np.load(R1 / "val_R292_CB_QSM_d7.npy")
    tsg_s = 0.37 * np.load(TSG / "TSG1_L1_self/val_delta.npy") + 0.30 * np.load(TSG / "TSG2_M4_self/val_delta.npy") + 0.33 * np.load(TSG / "TSG5_L3_self/val_delta.npy")
    for nm, arr in [("R292_CB", r1_cb), ("TSG_self3", tsg_s), ("LUPI_3ens", lupi_dz), ("FT533_L3", ft_l3)]:
        print(f"  {nm:10s} warm-fresh mean gap: FIT={arr[r_fit&~fresh_v].mean()-arr[r_fit&fresh_v].mean():+.4f}  LATE={arr[r_late&~fresh_v].mean()-arr[r_late&fresh_v].mean():+.4f}", flush=True)

    print("\n=== [Q2] EXISTING SIGNALS ON TOP OF v042a (sem_seq, ftv_6M, M-L, clean blend) ===", flush=True)
    def show(tag, sc_c, sc_e):
        nd = ndcg_by_group(y_v, sc_e, m_v, (None,))["ndcg"]
        d = [nd[mk].mean() - nd42[mk].mean() for mk in (m_v > 0, fit_v, tune_v, late_v, llong_v)]
        dq = [qsm_loss(sc_c, y_v, m_v, mk) - qsm_loss(s42a_c, y_v, m_v, mk) for mk in (m_v > 0, late_v, llong_v)]
        print(f"  {tag:34s} | all={d[0]:+.5f} fit={d[1]:+.5f} tune={d[2]:+.5f} late={d[3]:+.5f} ll={d[4]:+.5f} | dQSM: all={dq[0]:+.5f} late={dq[1]:+.5f} ll={dq[2]:+.5f}", flush=True)

    ss = 0.50*zscore(np.load("runs/semantic-sequence-v1/val_position.npy"), m_v) + 0.25*zscore(np.load("runs/semantic-sequence-v1/val_uniform.npy"), m_v) + 0.25*zscore(np.load("runs/semantic-sequence-v1/val_full_list.npy"), m_v)
    for w in (-0.06, -0.04, +0.04):
        show(f"v042a + {w:+.2f}*sem_seq", s42a_c + w*ss, s42a_e + w*ss)
    if Path("runs/ftv-M-v1/ftv_M4/val_scores.npy").exists():
        ftvM_z, _ = ms_blend("val", [(1.0, f"runs/ftv-M-v1/ftv_M{i}") for i in range(4, 10)])
        for w in (0.06, 0.12):
            show(f"v042a + {w:+.2f}*(ftvM-M)", s42a_c + w*(ftvM_z - M_zv), s42a_e + w*(ftvM_z - M_zv))
    for w in (0.08, 0.16):
        show(f"v042a + {w:+.2f}*(M-L)", s42a_c + w*(M_zv - L_zv), s42a_e + w*(M_zv - L_zv))
    # Clean combo without warm-bias culprits: v042a + 5P_CEN + FT533_L3 + LUPI_3ens + 0.20*R292_CB_frcen!
    r1_cb_fc = r1_cb.copy(); r1_cb_fc[fresh_v] -= r1_cb[fresh_v].mean(); r1_cb_fc[~fresh_v] -= r1_cb[~fresh_v].mean()
    tsg_fc = tsg_s.copy(); tsg_fc[fresh_v] -= tsg_s[fresh_v].mean(); tsg_fc[~fresh_v] -= tsg_s[~fresh_v].mean()
    c_clean = s42a_c + (0.90*cp5 - 0.95*cp42a) + 0.08*(0.25*tg+0.75*(rc[0]*sd_rv))*ft_l3 + 0.25*lupi_dz
    show("CLEAN: v042a+5P+FTL3+LUPI", c_clean, c_clean + 1e3*hits_v - 3.0*neg_v)
    show("CLEAN + 0.25*R292CB_fc + 0.15*TSG", c_clean + 0.25*r1_cb_fc + 0.15*tsg_fc, c_clean + 0.25*r1_cb_fc + 0.15*tsg_fc + 1e3*hits_v - 3.0*neg_v)

    print("\n=== [Q3] MULTI-CLICK WITHIN-FEED INTENT CLUSTERING & f5 CROSS-CANDIDATE PROPAGATION ===", flush=True)
    # Check on val feeds with K>=2: how similar are pairs of positives vs (pos, neg)?
    co = np.r_[0, np.cumsum(m_v)]
    st = co[:-1]
    # Calibrated prior vs posterior p from cp5!
    p_prior = expit(np.clip(s1_0 + mu_rv - 3.5, -15, 15))
    p_post  = expit(np.clip(s1_0 + mu_rv - 3.5 + 0.90 * cp5, -15, 15))
    dp_obs = np.where(has_v, p_post - p_prior, 0.0)
    # Propagate dp_obs to OTHER candidates in same feed by (same_cat, same_f2, cos_sim^2)!
    prop_cat = np.zeros(len(y_v), np.float64)
    prop_f2  = np.zeros(len(y_v), np.float64)
    prop_cos = np.zeros(len(y_v), np.float64)
    prop_any = np.zeros(len(y_v), np.float64)
    pos_same_cat, neg_same_cat, pos_cos, neg_cos, pos_same_f2, neg_same_f2 = [], [], [], [], [], []
    for f in range(len(m_v)):
        a, b = co[f], co[f + 1]
        dp = dp_obs[a:b]
        if np.any(dp != 0.0):
            tot_dp = dp.sum()
            prop_any[a:b] = tot_dp - dp  # explaining-away: did ANOTHER candidate jump?!
            cc = cat_v[a:b]; ff2 = f2_v[a:b]
            # Same-cat sum of dp excluding self
            for c_u in np.unique(cc):
                mk = cc == c_u
                s_c = dp[mk].sum()
                prop_cat[a:b][mk] = s_c - dp[mk]
            # Same-f2 sum of dp excluding self
            nz2 = np.abs(ff2) > 1e-6
            if nz2.any():
                for v2 in np.unique(ff2[nz2]):
                    mk = ff2 == v2
                    s_2 = dp[mk].sum()
                    prop_f2[a:b][mk] = s_2 - dp[mk]
            # Embedding similarity weighted dp excluding self (only where dp != 0 -> super fast!)
            nz_i = np.flatnonzero(np.abs(dp) > 0.005)
            if len(nz_i) > 0:
                ei = eidx_v[a:b]
                E = np.where(ei[:, None] >= 0, np.asarray(emb_v[np.maximum(ei, 0)], np.float32), 0.0)
                E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-6)
                S = np.clip(E @ E[nz_i].T, 0.0, 1.0) ** 3
                for ki, idx_j in enumerate(nz_i):
                    S[idx_j, ki] = 0.0
                prop_cos[a:b] = S @ dp[nz_i]
        # Measure K>=2 clustering
        yy = y_v[a:b]
        if yy.sum() >= 2:
            pi = np.flatnonzero(yy > 0); ni = np.flatnonzero(yy == 0)
            p0 = pi[0]
            pos_same_cat.append((cat_v[a + pi[1:]] == cat_v[a + p0]).mean())
            neg_same_cat.append((cat_v[a + ni] == cat_v[a + p0]).mean())
            if abs(f2_v[a + p0]) > 1e-6:
                pos_same_f2.append((f2_v[a + pi[1:]] == f2_v[a + p0]).mean())
                neg_same_f2.append((f2_v[a + ni] == f2_v[a + p0]).mean())
            if eidx_v[a + p0] >= 0:
                e0 = np.asarray(emb_v[eidx_v[a + p0]], np.float32); e0 /= max(np.linalg.norm(e0), 1e-6)
                ep = np.asarray(emb_v[np.maximum(eidx_v[a + pi[1:]], 0)], np.float32); ep /= np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-6)
                en = np.asarray(emb_v[np.maximum(eidx_v[a + ni], 0)], np.float32); en /= np.maximum(np.linalg.norm(en, axis=1, keepdims=True), 1e-6)
                pos_cos.append(float((ep @ e0).mean())); neg_cos.append(float((en @ e0).mean()))

    print(f"  K>=2 feeds ({len(pos_same_cat):,}/{len(m_v):,}): same_cat pos={np.mean(pos_same_cat):.4f} vs neg={np.mean(neg_same_cat):.4f} | same_f2 pos={np.mean(pos_same_f2):.4f} vs neg={np.mean(neg_same_f2):.4f} | cos pos={np.mean(pos_cos):.4f} vs neg={np.mean(neg_cos):.4f}", flush=True)
    # Residualized listwise t-stat on v042a!
    ex = np.exp(np.clip(s42a_c - np.repeat(np.maximum.reduceat(s42a_c, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky
    for nm, arr in [("prop_cat (same-cat f5 jump)", prop_cat), ("prop_f2  (same-f2  f5 jump)", prop_f2), ("prop_cos (emb^3    f5 jump)", prop_cos), ("prop_cos [UNOBS ONLY]      ", np.where(~has_v, prop_cos, 0.0)), ("prop_cat [UNOBS ONLY]      ", np.where(~has_v, prop_cat, 0.0))]:
        fz = zscore(arr, m_v)
        ta = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        tl = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        print(f"  {nm}: t_ALL={ta:+.2f}σ  t_LATE={tl:+.2f}σ  nz={(np.abs(arr)>1e-5).mean():.3f}", flush=True)

    print("\n=== [Q4] LATE SPLIT RANK-1 ERROR TAXONOMY (v042a) ===", flush=True)
    hit1 = cat_ok = fresh_pos = long_miss = n_la = 0
    nd_fresh_pos, nd_warm_pos, nd_short, nd_med, nd_long = [], [], [], [], []
    for f in np.flatnonzero(late_v):
        n_la += 1
        a, b = co[f], co[f + 1]
        yy = y_v[a:b]; cc = cat_v[a:b]; fr = fresh_v[a:b]; sc = s42a_e[a:b]
        top1 = int(np.argmax(sc))
        pos_cats = set(cc[yy > 0].tolist())
        if yy[top1] > 0: hit1 += 1
        if cc[top1] in pos_cats: cat_ok += 1
        if fr[yy > 0].any():
            fresh_pos += 1; nd_fresh_pos.append(nd42[f])
        else:
            nd_warm_pos.append(nd42[f])
        if m_v[f] <= 60: nd_short.append(nd42[f])
        elif m_v[f] <= 150: nd_med.append(nd42[f])
        else: nd_long.append(nd42[f])
    print(f"  LATE ({n_la} feeds): P@1={hit1/n_la:.4f}, Top1_in_PosCat={cat_ok/n_la:.4f} (same-cat-miss={(cat_ok-hit1)/n_la:.4f}, wrong-cat={1-cat_ok/n_la:.4f})", flush=True)
    print(f"  LATE NDCG: has_fresh_pos ({fresh_pos})={np.mean(nd_fresh_pos):.5f} vs all_warm_pos ({n_la-fresh_pos})={np.mean(nd_warm_pos):.5f} | M<=60:{np.mean(nd_short):.5f} 61..150:{np.mean(nd_med):.5f} >150:{np.mean(nd_long):.5f}", flush=True)


if __name__ == "__main__":
    main()
