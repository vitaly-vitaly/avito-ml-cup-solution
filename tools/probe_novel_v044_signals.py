"""Fast 20-second Residualized Probe of Genuinely Novel Signals on top of v043 (STRICTLY checking BOTH ALL & LATE!):
  H1: Orthogonalized user intent cos(ce, u - proj_h(u)), ||u||_2, cos(u, h_dec), exact-item norm residual
  H2: Exact float32 f1/f2/f3 clique LOO aggregates (mean/max s_base & hmax1 in exact f2, (cat,f2), f1, f3 groups!)
  H3: Fine-grained last-k history transitions (exact last-1/last-3/last-5 cat match, last-1/3/5 cos, last-tx cos, last-s2 cos!)
  H4: Candidate semantic isolation vs top-3 same-cat competitors (ce dot top1_same_cat_score_weighted_emb!)
"""
import json
from pathlib import Path
import numpy as np

from avito.megaranker_v2 import val_splits
from tools.f5_future import raw_column
from tools.make_sub3 import blend as ms_blend, zscore

NN = Path("artifacts/nn"); DATA = Path("data/competition")


def main():
    m_v = np.load(NN / "val/m.npy")
    h_v = np.load(NN / "val/h.npy")
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    cat_v = np.load(NN / "val/category_id.npy")
    st_v = np.load(NN / "val/st_ic.npy")
    eidx_v = np.load(NN / "val/item_id__embedding_idx.npy")
    ue_v = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    heidx_v = np.load(NN / "val/history__item_id__embedding_idx.npy")
    hcat_v = np.load(NN / "val/history__category_id.npy")
    htype_v = np.load(NN / "val/history__event_type.npy")
    hsrc_v = np.load(NN / "val/history__event_source.npy")

    meta = json.loads((DATA / "val/item_embeddings/data.meta").read_text())
    emb_v = np.memmap(DATA / "val/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
    f1, f2, f3, f4, f5 = [raw_column("val", c).astype(np.float32) for c in ("f1", "f2", "f3", "f4", "f5")]

    fit_v, tune_v, late_v = val_splits()
    r_late = np.repeat(late_v, m_v)
    fresh_v = st_v == 0

    # Use strong calibrated 6L+6M base + Counter B1 residual as reference!
    sL = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s0 = 0.55 * sL + 0.45 * sM
    co = np.r_[0, np.cumsum(m_v)]
    ho = np.r_[0, np.cumsum(h_v)]
    st = co[:-1]

    # Listwise softmax residual on s0!
    ex = np.exp(np.clip(s0 - np.repeat(np.maximum.reduceat(s0, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky

    def test_feat(name, arr):
        arr = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        fz = zscore(arr, m_v)
        ta = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        tl = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        tf = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print(f"  {name:36s} | t_ALL={ta:+6.2f}σ  t_LATE={tl:+6.2f}σ  t_FRESH={tf:+6.2f}σ", flush=True)

    N = len(y_v)
    cos_u_orth = np.zeros(N, np.float32)
    cos_last1 = np.zeros(N, np.float32)
    cos_last3 = np.zeros(N, np.float32)
    cos_last_tx = np.zeros(N, np.float32)
    cos_last_s2 = np.zeros(N, np.float32)
    cat_last1 = np.zeros(N, np.float32)
    cat_last3 = np.zeros(N, np.float32)
    cat_last10_rec = np.zeros(N, np.float32)
    hmax1_all = np.zeros(N, np.float32)
    # Clique LOO aggregates
    f2_loo_s = np.zeros(N, np.float32)
    f2_loo_smax = np.zeros(N, np.float32)
    f2_loo_hmax = np.zeros(N, np.float32)
    f2_cnt = np.zeros(N, np.float32)
    cf2_loo_s = np.zeros(N, np.float32)
    f1_loo_s = np.zeros(N, np.float32)
    f1_cnt = np.zeros(N, np.float32)
    cat_loo_s = np.zeros(N, np.float32)
    cat_s_gap = np.zeros(N, np.float32)
    cos_top1_slate = np.zeros(N, np.float32)
    cos_pweight_slate = np.zeros(N, np.float32)

    for f in range(len(m_v)):
        a, b = co[f], co[f + 1]
        ha, hb = ho[f], ho[f + 1]
        M = b - a; H = hb - ha
        ei = eidx_v[a:b]
        C = np.where(ei[:, None] >= 0, np.asarray(emb_v[np.maximum(ei, 0)], np.float32), 0.0)
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-6)
        u = ue_v[f].copy(); u /= max(np.linalg.norm(u), 1e-6)

        if H > 0:
            hei = heidx_v[ha:hb]
            He = np.where(hei[:, None] >= 0, np.asarray(emb_v[np.maximum(hei, 0)], np.float32), 0.0)
            He /= np.maximum(np.linalg.norm(He, axis=1, keepdims=True), 1e-6)
            hc = hcat_v[ha:hb]; ht = htype_v[ha:hb]; hs = hsrc_v[ha:hb]
            w90 = (0.90 ** np.arange(H, dtype=np.float32)) * (hei >= 0)
            h90 = (He * w90[:, None]).sum(0); hn = np.linalg.norm(h90)
            if hn > 1e-6:
                h90 /= hn
                u_orth = u - float(u @ h90) * h90
                un = np.linalg.norm(u_orth)
                if un > 1e-6:
                    cos_u_orth[a:b] = C @ (u_orth / un)
            S = C @ He.T
            S[:, hei < 0] = -1.0
            hmax1_all[a:b] = S.max(axis=1)
            if hei[0] >= 0:
                cos_last1[a:b] = S[:, 0]
            cos_last3[a:b] = S[:, :min(3, H)].max(axis=1)
            tx_i = np.flatnonzero((ht > 1) & (hei >= 0))
            if len(tx_i):
                cos_last_tx[a:b] = S[:, tx_i[0]]
            s2_i = np.flatnonzero((hs == 2) & (hei >= 0))
            if len(s2_i):
                cos_last_s2[a:b] = S[:, s2_i[0]]
            cc = cat_v[a:b]
            cat_last1[a:b] = (cc == hc[0]) & (cc > 0)
            cat_last3[a:b] = np.isin(cc, hc[:min(3, H)]) & (cc > 0)
            w10 = 0.75 ** np.arange(min(10, H), dtype=np.float32)
            for idx_j in range(min(10, H)):
                if hc[idx_j] > 0:
                    cat_last10_rec[a:b] += w10[idx_j] * (cc == hc[idx_j])

        # Exact float32 f2 / (cat, f2) / f1 / cat LOO cliques
        sc = s0[a:b]; hm = hmax1_all[a:b]; cc = cat_v[a:b]
        ff2 = f2[a:b]; ff1 = f1[a:b]
        # f2 cliques (excluding f2 == 0)
        nz2 = ff2 > 0
        if nz2.any():
            u2, inv2, cnt2 = np.unique(ff2[nz2], return_inverse=True, return_counts=True)
            s_sum = np.bincount(inv2, weights=sc[nz2])
            h_sum = np.bincount(inv2, weights=hm[nz2])
            c_all = cnt2[inv2]
            f2_cnt[a:b][nz2] = np.log1p(c_all)
            has_oth = c_all > 1
            if has_oth.any():
                idx_nz = np.flatnonzero(nz2)[has_oth]
                f2_loo_s[a + idx_nz] = (s_sum[inv2[has_oth]] - sc[idx_nz]) / (c_all[has_oth] - 1)
                f2_loo_hmax[a + idx_nz] = (h_sum[inv2[has_oth]] - hm[idx_nz]) / (c_all[has_oth] - 1)
        # (cat, f2) cliques
        if nz2.any():
            key_cf2 = cc[nz2].astype(np.int64) * 100000 + np.round(ff2[nz2] * 64000).astype(np.int64)
            _, invc, cntc = np.unique(key_cf2, return_inverse=True, return_counts=True)
            s_sum = np.bincount(invc, weights=sc[nz2])
            c_all = cntc[invc]
            has_oth = c_all > 1
            if has_oth.any():
                idx_nz = np.flatnonzero(nz2)[has_oth]
                cf2_loo_s[a + idx_nz] = (s_sum[invc[has_oth]] - sc[idx_nz]) / (c_all[has_oth] - 1)
        # f1 cliques
        _, inv1, cnt1 = np.unique(ff1, return_inverse=True, return_counts=True)
        s_sum = np.bincount(inv1, weights=sc)
        c_all = cnt1[inv1]
        f1_cnt[a:b] = np.log1p(c_all)
        has_oth = c_all > 1
        if has_oth.any():
            f1_loo_s[a:b][has_oth] = (s_sum[inv1[has_oth]] - sc[has_oth]) / (c_all[has_oth] - 1)
        # cat cliques
        _, invc, cntc = np.unique(cc, return_inverse=True, return_counts=True)
        s_sum = np.bincount(invc, weights=sc)
        c_all = cntc[invc]
        has_oth = c_all > 1
        if has_oth.any():
            cat_loo_s[a:b][has_oth] = (s_sum[invc[has_oth]] - sc[has_oth]) / (c_all[has_oth] - 1)
        # Slate probability-weighted semantic centroid similarity (LOO)
        p_f = pr[a:b].astype(np.float32)
        c_top = int(np.argmax(sc))
        cos_top1_slate[a:b] = C @ C[c_top]
        cos_top1_slate[a + c_top] = 0.0
        p_cent = (C * p_f[:, None]).sum(0)
        sim_all = C @ p_cent - p_f * (C * C).sum(1)
        cos_pweight_slate[a:b] = sim_all

    print("=== NOVEL SIGNAL RESIDUAL AUDIT (RESIDUALIZED ON 6L+6M LISTWISE SOFTMAX!) ===", flush=True)
    for nm, arr in [
        ("H1: cos(ce, u_orth_to_h90)", cos_u_orth),
        ("H3: cos_last1_event", cos_last1),
        ("H3: cos_last3_events", cos_last3),
        ("H3: cos_most_recent_TX", cos_last_tx),
        ("H3: cos_most_recent_S2", cos_last_s2),
        ("H3: exact_last1_cat_match", cat_last1),
        ("H3: exact_last3_cat_match", cat_last3),
        ("H3: recency_last10_cat_score", cat_last10_rec),
        ("H2: exact_f2_clique_LOO_score", f2_loo_s),
        ("H2: exact_f2_clique_LOO_hmax", f2_loo_hmax),
        ("H2: exact_f2_clique_size", f2_cnt),
        ("H2: exact_(cat,f2)_LOO_score", cf2_loo_s),
        ("H2: exact_f1_clique_LOO_score", f1_loo_s),
        ("H2: exact_f1_clique_size", f1_cnt),
        ("H2: exact_cat_LOO_score", cat_loo_s),
        ("H4: cos_to_top1_cand_in_slate", cos_top1_slate),
        ("H4: cos_to_p_weighted_slate_LOO", cos_pweight_slate),
    ]:
        test_feat(nm, arr)


if __name__ == "__main__":
    main()
