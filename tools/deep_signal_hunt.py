"""First-principles signal hunt & forensic decomposition on val (and val-vs-test parity).

Checks 6 major questions in ~60s:
  1. Decompose rv0 (r1_cb, r1_xg, tsg_s, lupi_old, r2, tsg_e) & check P1.4 (~feed_has_hit in Stage-2 QSM).
  2. Forensic audit of Gen-6 (MT20, MT19, MT22, DCN1) vs v049: val/day22/day24/QSM AND val-vs-test distribution shift!
  3. Probe A (NEW SIGNAL): Causal item_embedding drift (emb_val vs emb_train) & L2 norms vs v049 residual!
  4. Probe B (NEW SIGNAL): Exact f2 equivalence classes across feeds -> history f2-class match vs v049 residual!
  5. Probe C (NEW SIGNAL): f5-jump x other-user history explaining-away + B3_v2 Channel B (dp_cp -> ~has_fut)!
  6. Probe D (NEW SIGNAL): Within-feed top-K crowding / co-click IDCG correlation + sem24 / slate_hist_sim / X299 scan!
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.megaranker_v2 import qsm_loss_np
from avito.seqrank import feed_hash_fold
from tools.audit_v047b_gate import combine_mt_fzsd
from tools.make_sub_v043 import fit_qsm_w
from tools.plateau_lib import base, fc, fz, ld, load_mt, mt_names, ndcg_feed, offsets, paired, segments

D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
DATA = Path("data/competition")
NN = Path("artifacts/nn")
F32 = Path("/data/avito_v042/f32")


def softmax_by_feed(s: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = offsets(m)[:-1]
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    sm = np.repeat(np.add.reduceat(ex, st), m)
    return ex / sm


def eval_feature_orth(name: str, x: np.ndarray, base_s: np.ndarray, B: dict, seg: dict, mask_row: np.ndarray | None = None):
    """Test 1-param linear addition of feature x on top of base_s via QSM loss & NDCG (plus day22/day24)."""
    m_v, y, cl = B["m_v"], B["y_v"], B["cl"]
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if mask_row is not None:
        x = np.where(mask_row, x, 0.0)
    xc = fc(x, m_v)
    sd = xc.std()
    if sd < 1e-9:
        print(f"  {name:36s}: ZERO variance")
        return
    xn = xc / sd
    # Compute exact score-test z-stat of gradient wrt alpha at alpha=0 (QSM gradient!)
    p = softmax_by_feed(base_s, m_v)
    st = offsets(m_v)[:-1]
    k = np.add.reduceat(y.astype(np.float64), st)
    yp = y / np.repeat(np.maximum(k, 1.0), m_v)
    # Per-feed gradient g_f = sum_{i in f} (yp_i - p_i) * xn_i  (positive => feature helps!)
    gf = np.add.reduceat((yp - p) * xn, st)
    mu_g, se_g = paired(gf, cluster=cl)
    z_qsm = mu_g / max(se_g, 1e-12)
    # 1-param optimal QSM step
    q0 = qsm_loss_np(base_s, y, m_v, m_v > 0)
    r = minimize(lambda a: qsm_loss_np(base_s + a[0] * xn, y, m_v, m_v > 0), [0.01 * np.sign(z_qsm)], method="Nelder-Mead")
    a_opt = float(r.x[0])
    dq = float(r.fun) - q0
    # Split z_qsm on day22 & day24!
    d22, d24 = seg["day 22"], seg["day 24"]
    g22, s22 = paired(gf[d22], cluster=cl[d22])
    g24, s24 = paired(gf[d24], cluster=cl[d24])
    nd0 = ndcg_feed(y, base_s, m_v)
    nd1 = ndcg_feed(y, base_s + a_opt * xn, m_v)
    mu_n, se_n = paired(nd1 - nd0, cluster=cl)
    print(
        f"  {name:36s} | zQSM={z_qsm:+5.2f} (d22={g22/max(s22,1e-9):+4.1f}, d24={g24/max(s24,1e-9):+4.1f}) "
        f"| a*={a_opt:+.4f} dQ={dq:+.5f} dNDCG={mu_n:+.5f}±{se_n:.5f}",
        flush=True,
    )


def main():
    B = base()
    seg = segments(B)
    m_v, m_t, y, cl = B["m_v"], B["m_t"], B["y_v"], B["cl"]
    d22, d24 = seg["day 22"], seg["day 24"]

    s1_49 = ld("v049_s1_vo").astype(np.float64)
    rv_49 = ld("rv_v").astype(np.float64)
    cp_49 = ld("wcp_v").astype(np.float64)
    s2_49 = ld("v049_s2_o").astype(np.float64)
    v49 = s1_49 + rv_49 + cp_49 + s2_49
    nd49 = ndcg_feed(y, v49, m_v)
    q49 = qsm_loss_np(v49, y, m_v, m_v > 0)

    print("=== 1. DECOMPOSE rv0 (WHAT GAVE +0.00157?) & CHECK P1.4 (~feed_has_hit IN STAGE-2) ===")
    rv_parts = {k: ld(f"R_{k}__v").astype(np.float64) for k in ("r1_cb", "r1_xg", "tsg_s", "lupi_old")}
    rv_wts = dict(r1_cb=0.25, r1_xg=0.35, tsg_s=0.20, lupi_old=0.25)
    base_no_rv = s1_49 + cp_49 + s2_49
    nd_norv = ndcg_feed(y, base_no_rv, m_v)
    q_norv = qsm_loss_np(base_no_rv, y, m_v, m_v > 0)
    print(f"  v049 without rv0: NDCG={nd_norv.mean():.5f} Q={q_norv:.5f} (full rv0 adds {nd49.mean()-nd_norv.mean():+.5f}, dQ={q49-q_norv:+.5f})")
    for k, w in rv_wts.items():
        # Leave-one-out from v049
        s_loo = v49 - w * rv_parts[k]
        mu, se = paired(nd49 - ndcg_feed(y, s_loo, m_v), cluster=cl)
        m22, _ = paired((nd49 - ndcg_feed(y, s_loo, m_v))[d22], cluster=cl[d22])
        m24, _ = paired((nd49 - ndcg_feed(y, s_loo, m_v))[d24], cluster=cl[d24])
        dq = q49 - qsm_loss_np(s_loo, y, m_v, m_v > 0)
        # Also test adding standalone onto base_no_rv
        s_add = base_no_rv + w * rv_parts[k]
        dq_add = qsm_loss_np(s_add, y, m_v, m_v > 0) - q_norv
        print(f"  LOO value of {k:10s} (w={w:.2f}): dALL={mu:+.5f}±{se:.5f} dQ={dq:+.5f} (d22={m22:+.5f}, d24={m24:+.5f}) | solo_dQ={dq_add:+.5f}")
    # Also check r2_v and tsg_e_v (cached in A_r2_v, A_tsg_e_v!)
    for extra_k in ("A_r2_v", "A_tsg_e_v"):
        eval_feature_orth(f"extra {extra_k}", ld(extra_k), v49, B, seg)

    # Check P1.4: excluding hit-containing feeds in fit_qsm_w!
    XQv = ld("A_XQv").astype(np.float64)
    uid, fid = ld("user_id_val").astype(np.int64), ld("feed_id_val").astype(np.int64)
    folds = feed_hash_fold(np.where(uid > 0, uid, -1 - fid).astype(np.uint64), 5, seed=42)
    off_v = B["off_v"]
    hit_f = np.maximum.reduceat((B["hits_v"] > 0.5).astype(np.int8), off_v[:-1]).astype(bool)
    b49 = s1_49 + rv_49 + cp_49
    ev_hits = b49 + 1e3 * B["hits_v"] - 3.0 * B["neg_v"]
    ev_nohits = b49 - 3.0 * B["neg_v"]
    for tag, ev_use, mask_extra in [
        ("S2 v049 (+1e3 hits bug)", ev_hits, np.ones(len(m_v), bool)),
        ("S2 P1.4 fix (~hit_f)", ev_nohits, ~hit_f),
        ("S2 P1.4 fix (clamp +5 hits)", b49 + 5.0 * B["hits_v"] - 3.0 * B["neg_v"], np.ones(len(m_v), bool)),
    ]:
        o = np.zeros(len(y))
        for k in range(5):
            tr = (folds != k) & mask_extra
            w1 = fit_qsm_w(ev_use, XQv, y, m_v, tr, 20000.0)
            w2 = fit_qsm_w(ev_use, XQv, y, m_v, tr, 30000.0)
            te = np.repeat(folds == k, m_v)
            o[te] = 0.55 * (XQv[te] @ w1) + 0.45 * (XQv[te] @ w2)
        sc = b49 + fc(o, m_v)
        mu, se = paired(ndcg_feed(y, sc, m_v) - nd49, cluster=cl)
        dq = qsm_loss_np(sc, y, m_v, m_v > 0) - q49
        print(f"  {tag:32s}: dALL={mu:+.5f}±{se:.5f} dQ={dq:+.5f}", flush=True)

    print("\n=== 2. FORENSIC AUDIT OF GEN-6 (MT20, MT19, MT22, DCN1) & BEST/QSM CHECKPOINTS ===")
    # Load MT19, MT20, MT22, DCN1 + MT5, MT8 to check val vs test_pub vs test_priv distributions & correlations!
    f5_v = np.load(F32 / "val_f5.npy").astype(np.float64)
    f5_t = np.load(F32 / "test_f5.npy").astype(np.float64)
    f4_v = np.load(F32 / "val_f4.npy").astype(np.float64)
    f4_t = np.load(F32 / "test_f4.npy").astype(np.float64)
    pub_r, fr_v, fr_t = B["pub_r"], B["fr_v"], B["fr_t"]
    for nm in [
        "MT5_full_g16_knots_g2_s955",
        "MT8_poplight_pseudo_g2_s958",
        "MT17_edge_luo_g16_clean_s971",
        "MT18_edge_g16_pfdclean_s972",
        "MT19_poplight_v2_d256_3L_g6_s981",
        "MT20_full_g16_v2_d256_3L_g6_s982",
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984",
        "DCN1_full_g16_d256_tabm16_g6_s991",
    ]:
        tv = fc(np.load(D45 / nm / "val_scores.npy").astype(np.float64), m_v)
        tt = fc(np.load(D45 / nm / "test_scores.npy").astype(np.float64), m_t)
        fv = fc(np.load(D45 / f"FT_{nm}" / "val_ft_scores.npy").astype(np.float64), m_v)
        ft = fc(np.load(D45 / f"FT_{nm}" / "test_ft_scores.npy").astype(np.float64), m_t)
        # Check parity across val -> pub -> priv, correlation with f5/f4 on val vs pub, fresh mean z!
        zv, zp, zr = tv / tv.std(), tt[pub_r] / tt[pub_r].std(), tt[~pub_r] / tt[~pub_r].std()
        rf5_v = np.corrcoef(zv, f5_v)[0, 1]
        rf5_p = np.corrcoef(zp, f5_t[pub_r])[0, 1]
        rf4_v = np.corrcoef(zv, f4_v)[0, 1]
        rf4_p = np.corrcoef(zp, f4_t[pub_r])[0, 1]
        zfr_v, zfr_p, zfr_r = zv[fr_v].mean(), zp[fr_t[pub_r]].mean(), zr[fr_t[~pub_r]].mean()
        par_pub = 100 * tt[pub_r].std() / tv.std()
        par_prv = 100 * tt[~pub_r].std() / tv.std()
        par_ft_pub = 100 * ft[pub_r].std() / fv.std()
        # Check _qsm and _best if present!
        extra_s = ""
        for suf in ("best", "qsm"):
            p_s = D45 / nm / f"val_scores_{suf}.npy"
            if p_s.exists():
                sv = fc(np.load(p_s).astype(np.float64), m_v)
                extra_s += f" | {suf}:{ndcg_feed(y, sv, m_v).mean():.5f}(Q={qsm_loss_np(sv, y, m_v, m_v>0):.4f})"
        print(
            f"  {nm[:28]:28s} | par={par_pub:.1f}%/{par_prv:.1f}% ft={par_ft_pub:.1f}% | rf5={rf5_v:+.3f}/{rf5_p:+.3f} rf4={rf4_v:+.3f}/{rf4_p:+.3f}"
            f" | zFR={zfr_v:+.3f}/{zfr_p:+.3f}/{zfr_r:+.3f}{extra_s}",
            flush=True,
        )

    print("\n=== 3. PROBE A: CAUSAL ITEM EMBEDDING DRIFT (val vs train!) & EMBEDDING NORMS ===")
    # Build train item_id -> last emb_idx lookup ONLY for val candidate items (fast!)
    val_iid = ld("item_id_val")
    val_eidx = np.load(NN / "val/item_id__embedding_idx.npy")
    u_val = np.load(NN / "val/user_embedding.npy").astype(np.float32)  # [F, 128]
    u_val_r = np.repeat(u_val, m_v, axis=0)
    u_norm = np.linalg.norm(u_val_r, axis=1)

    meta_v = json.loads((DATA / "val/item_embeddings/data.meta").read_text())
    emb_v_tab = np.memmap(DATA / "val/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta_v["shape"]))
    ok_v = val_eidx >= 0
    E_v = np.zeros((len(val_iid), 128), dtype=np.float32)
    E_v[ok_v] = emb_v_tab[val_eidx[ok_v]].astype(np.float32)
    c_norm_v = np.linalg.norm(E_v, axis=1)
    dot_uv = np.sum(u_val_r * E_v, axis=1)
    cos_uv = dot_uv / np.maximum(u_norm * c_norm_v, 1e-6)
    eval_feature_orth("cand_emb_L2_norm", c_norm_v, v49, B, seg)
    eval_feature_orth("cand_emb_norm * cos_uv (dot/||u||)", dot_uv / np.maximum(u_norm, 1e-6), v49, B, seg)
    eval_feature_orth("cand_emb_missing", (~ok_v).astype(np.float64), v49, B, seg)

    # Now look up train embeddings for items present in val!
    uniq_val_iid = np.unique(val_iid)
    max_id = int(uniq_val_iid.max()) + 1
    in_val = np.zeros(max_id, dtype=bool)
    in_val[uniq_val_iid] = True
    tr_eidx_for_id = np.full(max_id, -1, dtype=np.int32)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_eidx = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    # Scan train in chunks (keep LAST occurrence -> closest in time to val!)
    for s in range(0, len(tr_iid), 20_000_000):
        ii = np.asarray(tr_iid[s : s + 20_000_000])
        ei = np.asarray(tr_eidx[s : s + 20_000_000])
        m_ok = (ii < max_id) & (ei >= 0)
        if m_ok.any():
            ii_m = ii[m_ok]
            m2 = in_val[ii_m]
            if m2.any():
                tr_eidx_for_id[ii_m[m2]] = ei[m_ok][m2]
    matched_tr_ei = tr_eidx_for_id[val_iid]
    both_ok = ok_v & (matched_tr_ei >= 0)
    meta_tr = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
    emb_tr_tab = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta_tr["shape"]))
    E_tr = np.zeros((len(val_iid), 128), dtype=np.float32)
    E_tr[both_ok] = emb_tr_tab[matched_tr_ei[both_ok]].astype(np.float32)
    c_norm_tr = np.linalg.norm(E_tr, axis=1)
    cos_drift = np.where(both_ok, np.sum(E_v * E_tr, axis=1) / np.maximum(c_norm_v * c_norm_tr, 1e-6), 1.0)
    drifted = both_ok & (cos_drift < 0.999)
    print(f"  [Emb Drift train->val] both_ok={both_ok.mean():.4f} drifted(cos<0.999)={drifted.mean():.4f} (among both_ok: {drifted.sum()/max(both_ok.sum(),1):.4f})")
    if drifted.any():
        print(f"    CTR: drifted={y[drifted].mean():.5f} vs unchanged={y[both_ok & ~drifted].mean():.5f} vs new={y[~both_ok].mean():.5f}")
        print(f"    cos_drift quantiles on drifted: {np.quantile(cos_drift[drifted], [0.05, 0.25, 0.5, 0.75, 0.95]).round(4)}")
    cos_u_tr = np.where(both_ok, np.sum(u_val_r * E_tr, axis=1) / np.maximum(u_norm * c_norm_tr, 1e-6), cos_uv)
    eval_feature_orth("emb_drift (1 - cos(Ev, Etr))", 1.0 - cos_drift, v49, B, seg, mask_row=both_ok)
    eval_feature_orth("emb_drifted_flag", drifted.astype(np.float64), v49, B, seg)
    eval_feature_orth("emb_norm_delta (||Ev||-||Etr||)", c_norm_v - c_norm_tr, v49, B, seg, mask_row=both_ok)
    eval_feature_orth("emb_drift_toward_user (dcos_u)", cos_uv - cos_u_tr, v49, B, seg, mask_row=both_ok)

    print("\n=== 4. PROBE B: EXACT f2 EQUIVALENCE CLASSES & WITHIN-FEED f1/f2/f3/f4/f5 STRUCTURE ===")
    f1_v = np.load(F32 / "val_f1.npy").astype(np.float64)
    f2_v = np.load(F32 / "val_f2.npy").astype(np.float64)
    f3_v = np.load(F32 / "val_f3.npy").astype(np.float64)
    cat_v = ld("category_id_val")
    # Within-feed: f2-group size, f1-group size, candidate's v49 rank inside f2-group & cat-group,
    # cosine to feed's top-1 and top-5 predicted items (crowding / cannibalization!)
    top1_cos = np.zeros(len(y), dtype=np.float64)
    top5_max_cos = np.zeros(len(y), dtype=np.float64)
    higher_max_cos = np.zeros(len(y), dtype=np.float64)
    same_f2_top1 = np.zeros(len(y), dtype=np.float64)
    same_cat_top1 = np.zeros(len(y), dtype=np.float64)
    cat_p_sum = np.zeros(len(y), dtype=np.float64)
    f2_cnt_frac = np.zeros(len(y), dtype=np.float64)
    p49 = softmax_by_feed(v49, m_v)
    E_u = E_v / np.maximum(c_norm_v[:, None], 1e-6)
    for fi in range(len(m_v)):
        a, b = int(off_v[fi]), int(off_v[fi + 1])
        M = b - a
        sf = v49[a:b]
        pf = p49[a:b]
        cf = cat_v[a:b]
        f2f = f2_v[a:b]
        ord_s = np.argsort(-sf)
        t1 = ord_s[0]
        t5 = ord_s[: min(5, M)]
        Ef = E_u[a:b]
        C = Ef @ Ef.T
        np.fill_diagonal(C, -1.0)
        top1_cos[a:b] = C[:, t1]
        top1_cos[a + t1] = np.max(C[t1, :]) if M > 1 else 0.0
        top5_max_cos[a:b] = np.max(C[:, t5], axis=1)
        # Max cosine to any STRICTLY higher-scored candidate (MMR crowding!)
        C_ord = C[np.ix_(ord_s, ord_s)]
        hmc = np.zeros(M)
        for r_i in range(1, M):
            hmc[ord_s[r_i]] = float(np.max(C_ord[r_i, :r_i]))
        higher_max_cos[a:b] = hmc
        same_f2_top1[a:b] = (np.abs(f2f - f2f[t1]) < 1e-5).astype(np.float64)
        same_cat_top1[a:b] = (cf == cf[t1]).astype(np.float64)
        for c in np.unique(cf):
            cm = cf == c
            cat_p_sum[a:b][cm] = pf[cm].sum() - pf[cm]
        # f2 group fraction
        _, inv2, cnt2 = np.unique(np.round(f2f, 5), return_inverse=True, return_counts=True)
        f2_cnt_frac[a:b] = cnt2[inv2] / float(M)

    eval_feature_orth("cos_to_feed_top1", top1_cos, v49, B, seg)
    eval_feature_orth("max_cos_to_top5", top5_max_cos, v49, B, seg)
    eval_feature_orth("max_cos_to_higher_ranked (MMR)", higher_max_cos, v49, B, seg)
    eval_feature_orth("near_dup_higher (cos>0.90)", (higher_max_cos > 0.90).astype(np.float64), v49, B, seg)
    eval_feature_orth("same_cat_as_top1", same_cat_top1, v49, B, seg)
    eval_feature_orth("same_f2_as_top1", same_f2_top1, v49, B, seg)
    eval_feature_orth("cat_other_prob_mass (IDCG proxy)", cat_p_sum, v49, B, seg)
    eval_feature_orth("f2_group_frac", f2_cnt_frac, v49, B, seg)
    for fn, fv in [("raw_f1", f1_v), ("raw_f2", f2_v), ("raw_f3", f3_v), ("raw_f4", f4_v), ("raw_f5", f5_v)]:
        eval_feature_orth(fn, fv, v49, B, seg)

    print("\n=== 5. PROBE C: f5-JUMP x HISTORY EXPLAINING-AWAY & B3_v2 CHANNEL B (dp_cp -> ~has_fut) ===")
    lg36_v = np.load(D49 / "live_graph/val_lg36.npy", mmap_mode="r")
    has_v = B["has_v"]
    lg_h_fut = np.asarray(lg36_v[:, 13], dtype=np.float64)   # lg_h_fut_rate
    lg_h_k04 = np.asarray(lg36_v[:, 14], dtype=np.float64)   # lg_h_fut_k04_rate
    lg_imp = np.asarray(lg36_v[:, 0], dtype=np.float64)      # lg_imp_rate
    lg_cov_fut = np.asarray(lg36_v[:, 26], dtype=np.float64) # lg_cov_fut_rate
    cp_pos = np.maximum(cp_49, 0.0)
    cp_neg = np.minimum(cp_49, 0.0)
    eval_feature_orth("cp_pos * log1p(lg_h_fut) [explain]", cp_pos * np.log1p(lg_h_fut), v49, B, seg, mask_row=has_v)
    eval_feature_orth("cp_pos * log1p(lg_h_k04) [explain]", cp_pos * np.log1p(lg_h_k04), v49, B, seg, mask_row=has_v)
    eval_feature_orth("cp_pos * log1p(lg_imp) [explain]", cp_pos * np.log1p(lg_imp), v49, B, seg, mask_row=has_v)
    eval_feature_orth("cp_neg * log1p(lg_h_fut)", cp_neg * np.log1p(lg_h_fut), v49, B, seg, mask_row=has_v)
    eval_feature_orth("lg_cov_fut_rate (raw)", np.log1p(lg_cov_fut), v49, B, seg)
    eval_feature_orth("lg_h_fut_rate (raw)", np.log1p(lg_h_fut), v49, B, seg)
    eval_feature_orth("lg_h_fut_k04_rate (raw)", np.log1p(lg_h_k04), v49, B, seg)

    # B3_v2 Channel B: propagate dp_cp = p_post - p_pri onto ~has_fut peers!
    p_pri = softmax_by_feed(s1_49 + rv_49 + s2_49, m_v)
    p_post = softmax_by_feed(v49, m_v)
    dp_cp = np.where(has_v, p_post - p_pri, 0.0)
    b3_cat = np.zeros(len(y), dtype=np.float64)
    b3_cos = np.zeros(len(y), dtype=np.float64)
    b3_f2 = np.zeros(len(y), dtype=np.float64)
    for fi in range(len(m_v)):
        a, b = int(off_v[fi]), int(off_v[fi + 1])
        dp = dp_cp[a:b]
        if not np.any(dp != 0.0):
            continue
        cf = cat_v[a:b]
        f2f = f2_v[a:b]
        Ef = E_u[a:b]
        C = Ef @ Ef.T
        np.fill_diagonal(C, 0.0)
        w65 = (np.maximum(C - 0.65, 0.0) ** 2) * 8.0
        sc_m = (cf[:, None] == cf[None, :]).astype(np.float64); np.fill_diagonal(sc_m, 0.0)
        f2_m = (np.abs(f2f[:, None] - f2f[None, :]) < 1e-5).astype(np.float64); np.fill_diagonal(f2_m, 0.0)
        b3_cat[a:b] = sc_m @ dp
        b3_cos[a:b] = w65 @ dp
        b3_f2[a:b] = (sc_m * f2_m) @ dp
    eval_feature_orth("B3_ChB same_cat @ dp_cp (~has_v)", b3_cat, v49, B, seg, mask_row=~has_v)
    eval_feature_orth("B3_ChB cos65^2 @ dp_cp (~has_v)", b3_cos, v49, B, seg, mask_row=~has_v)
    eval_feature_orth("B3_ChB cat*f2 @ dp_cp (~has_v)", b3_f2, v49, B, seg, mask_row=~has_v)

    print("\n=== 6. PROBE D: SCAN ALL SEMANTIC-LIVE (24) & SLATE-HIST-SIM (28) & LIVE-GRAPH (36) ON v049 ===")
    for tag, path in [
        ("sem24", D49 / "semantic_live/val_sem24.npy"),
        ("lg36", D49 / "live_graph/val_lg36.npy"),
        ("slate_sim", D49 / "slate_hist_sim/val_slate_hist_sim.npy"),
    ]:
        if not path.exists():
            continue
        X = np.load(path, mmap_mode="r")
        p = softmax_by_feed(v49, m_v)
        st = offsets(m_v)[:-1]
        k = np.add.reduceat(y.astype(np.float64), st)
        yp = y / np.repeat(np.maximum(k, 1.0), m_v)
        zs = []
        for j in range(X.shape[1]):
            col = fc(np.nan_to_num(np.asarray(X[:, j], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), m_v)
            sd = col.std()
            if sd < 1e-9:
                continue
            gf = np.add.reduceat((yp - p) * (col / sd), st)
            mg, sg = paired(gf, cluster=cl)
            g22, s22 = paired(gf[d22], cluster=cl[d22])
            g24, s24 = paired(gf[d24], cluster=cl[d24])
            zs.append((abs(mg / max(sg, 1e-9)), j, mg / max(sg, 1e-9), g22 / max(s22, 1e-9), g24 / max(s24, 1e-9)))
        zs.sort(reverse=True)
        print(f"  [{tag}] shape={X.shape} top-5 cols by |zQSM| on v049:")
        for _, j, zall, z22, z24 in zs[:5]:
            print(f"    col {j:2d}: zQSM={zall:+5.2f} (d22={z22:+5.2f}, d24={z24:+5.2f})")


if __name__ == "__main__":
    main()
