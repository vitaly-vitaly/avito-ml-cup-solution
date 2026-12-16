"""Round-2 Deep Probe:
  1. Cross-feed exact f2 equivalence graph (Union-Find) -> history f2-class match signal!
  2. Full 24-col SEMANTIC-LIVE (sem24) parity (val vs test_pub vs test_priv) & zQSM audit (d22, d24, cold, no_fut)!
  3. Gen-6 Stage-1 (MT20, MT19, MT22, DCN1, FT5B_MT20, qsm ckpts) + raw-vs-fzsd pooling + V12_CAVITY_BP + R5/rv0 audit!
  4. XQv Stage-2 block-by-block audit (Day 22 vs Day 24, checking P1.5 non-LUO leakage in v123/v4!).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.seqrank import feed_hash_fold
from tools.audit_v047b_gate import combine_mt_fzsd
from tools.deep_signal_hunt import eval_feature_orth, softmax_by_feed
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub_v043 import fit_qsm_w
from tools.plateau_lib import base, fc, fz, ld, ndcg_feed, offsets, paired, segments

D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
NN = Path("artifacts/nn")
F32 = Path("/data/avito_v042/f32")

SEM24_NAMES = [
    "sem_h_max_cos", "sem_h_fut_max_cos", "sem_h_fut_cnt80_rate", "sem_h_fut_cnt85_rate",
    "sem_h_past_cnt80_rate", "sem_h_surge80", "sem_h_fut_es1_80_rate", "sem_h_fut_tx_80_rate",
    "sem_c_max_cos", "sem_c_cnt80_rate", "sem_c_cnt85_rate", "sem_c_ctr80_proxy",
    "sem_c_s1_tw_mean", "sem_c_s1_diff", "sem_c_f5up_80_rate", "sem_c_f5d_tw_mean",
    "sl_max_cos_any", "sl_max_cos_hi", "sl_s1_minus_twin_max", "sl_mean_cos_top5",
    "sl_h16_max_cos", "sl_h16_samecat_max_cos", "sem_extra_22", "sem_extra_23",
]


def probe_f2_union_find(v49: np.ndarray, B: dict, seg: dict):
    print("\n=== 1. PROBE: CROSS-FEED f2 EQUIVALENCE GRAPH (UNION-FIND) -> HISTORY f2-CLASS MATCH ===")
    # First check on val alone + sample of train: are equal-f2 pairs transitive without giant-component collapse?
    m_v = B["m_v"]
    iid_v = ld("item_id_val").astype(np.int64)
    f2_v = np.load(F32 / "val_f2.npy").astype(np.float32)
    hi_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
    h_v = B["h_v"].astype(np.int64)
    ho_v = offsets(h_v)
    off_v = B["off_v"]

    # Check on val + test first, then include train_292k (27M rows) to map history items!
    # Step A: Check how many unique f2 values exist in a feed, and test consistency across feeds on val!
    # Map items appearing in val candidates OR val histories
    val_items_needed = np.unique(np.concatenate([iid_v, hi_v]))
    val_items_needed = val_items_needed[val_items_needed > 0]
    max_id = int(val_items_needed.max()) + 1
    print(f"  val unique items (cand+hist): {len(val_items_needed):,} (max_id={max_id:,})")

    # Build fast Union-Find ONLY over items seen in train_292k + val (using rounded f2 groups per feed!)
    # Wait: first check if f2 == 0 is a missing sentinel!
    z_frac = float((f2_v == 0.0).mean())
    q_f2 = np.quantile(f2_v, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    # Count exact repeated f2 values per feed
    n_uniq_per_feed = []
    for fi in range(0, len(m_v), 10):
        a, b = int(off_v[fi]), int(off_v[fi + 1])
        n_uniq_per_feed.append(len(np.unique(f2_v[a:b])))
    print(f"  val f2: zero_frac={z_frac:.4f} quantiles={np.round(q_f2, 4)} mean_uniq_per_feed={np.mean(n_uniq_per_feed):.1f}")

    # Test transitivity on val itself: pick pairs of items (i, j) that co-occur in >=2 val feeds;
    # how often is (f2_i == f2_j in feed 1) <=> (f2_i == f2_j in feed 2)?
    # And build Union-Find on val+test feeds first to check component sizes (if giant component > 50% of items, f2 collides!)
    iid_t = ld("item_id_test").astype(np.int64)
    f2_t = np.load(F32 / "test_f2.npy").astype(np.float32)
    m_t = B["m_t"]
    off_t = offsets(m_t)

    # Compact item index for val+test candidates
    all_c = np.unique(np.concatenate([iid_v, iid_t]))
    all_c = all_c[all_c > 0]
    n_c = len(all_c)
    parent = np.arange(n_c, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Union items with EXACT same non-zero f2 inside each val feed (skip f2 == 0 and f2 == 1/62 if sentinel)
    # Check most common exact f2 values first
    vals_u, cnts_u = np.unique(f2_v, return_counts=True)
    top_f2 = sorted(zip(cnts_u, vals_u), reverse=True)[:8]
    print(f"  most common f2 values in val: {[(round(float(v), 5), int(c)) for c, v in top_f2]}")

    # Map val item_ids -> compact idx
    idx_v = np.searchsorted(all_c, iid_v)
    n_unions = 0
    for fi in range(len(m_v)):
        a, b = int(off_v[fi]), int(off_v[fi + 1])
        fv = f2_v[a:b]
        iv = idx_v[a:b]
        # Group by exact float32 value (skip 0.0 and most-common sentinel if > 5%)
        ord_f = np.argsort(fv, kind="mergesort")
        fvs = fv[ord_f]
        ivs = iv[ord_f]
        i = 0
        L = len(fvs)
        while i < L:
            j = i + 1
            while j < L and fvs[j] == fvs[i]:
                j += 1
            if j - i >= 2 and fvs[i] > 1e-6:
                r0 = ivs[i]
                for k in range(i + 1, j):
                    union(int(r0), int(ivs[k]))
                    n_unions += 1
            i = j

    # Check component size distribution after val-only unions!
    roots = np.array([find(i) for i in range(n_c)], dtype=np.int32)
    _, rcnt = np.unique(roots, return_counts=True)
    top_comp = np.sort(rcnt)[::-1][:10]
    print(f"  [val-only UF] items={n_c:,} unions={n_unions:,} top-10 component sizes={top_comp.tolist()}")
    # Check if two items with DIFFERENT f2 inside the SAME feed ended up in the SAME component (collision test!)
    collisions, checked = 0, 0
    for fi in range(0, len(m_v), 5):
        a, b = int(off_v[fi]), int(off_v[fi + 1])
        fv = f2_v[a:b]
        rv = roots[idx_v[a:b]]
        ok = fv > 1e-6
        fv, rv = fv[ok], rv[ok]
        # Map root -> set of f2 values in this feed
        seen = {}
        for x_f, x_r in zip(fv, rv):
            if x_r in seen:
                checked += 1
                if seen[x_r] != x_f:
                    collisions += 1
            else:
                seen[x_r] = x_f
    print(f"  [val-only UF collision test] different-f2 same-component rate: {collisions}/{checked} = {collisions/max(checked,1):.4f}")


def probe_sem24(v49: np.ndarray, B: dict, seg: dict):
    print("\n=== 2. FULL 24-COL SEMANTIC-LIVE (sem24) AUDIT (zQSM, d22/d24, cold, no_fut, val-vs-test PARITY!) ===")
    Xv = np.load(D49 / "semantic_live/val_sem24.npy", mmap_mode="r")
    Xt = np.load(D49 / "semantic_live/test_sem24.npy", mmap_mode="r")
    m_v, m_t, y, cl = B["m_v"], B["m_t"], B["y_v"], B["cl"]
    pub_r, fr_v, has_v = B["pub_r"], B["fr_v"], B["has_v"]
    d22, d24 = seg["day 22"], seg["day 24"]
    st = offsets(m_v)[:-1]
    p = softmax_by_feed(v49, m_v)
    k = np.add.reduceat(y.astype(np.float64), st)
    yp = y / np.repeat(np.maximum(k, 1.0), m_v)
    for j in range(Xv.shape[1]):
        nm = SEM24_NAMES[j] if j < len(SEM24_NAMES) else f"sem_{j}"
        cv = np.nan_to_num(np.asarray(Xv[:, j], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        ct = np.nan_to_num(np.asarray(Xt[:, j], dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        cv_c = fc(cv, m_v)
        sd = cv_c.std()
        if sd < 1e-9:
            continue
        gf = np.add.reduceat((yp - p) * (cv_c / sd), st)
        mg, sg = paired(gf, cluster=cl)
        g22, s22 = paired(gf[d22], cluster=cl[d22])
        g24, s24 = paired(gf[d24], cluster=cl[d24])
        # Also zQSM on ~has_v (no_fut rows) and fr_v (cold rows)!
        gf_nf = np.add.reduceat(((yp - p) * (~has_v)) * (cv_c / sd), st)
        mnf, snf = paired(gf_nf, cluster=cl)
        gf_fr = np.add.reduceat(((yp - p) * fr_v) * (cv_c / sd), st)
        mfr, sfr = paired(gf_fr, cluster=cl)
        # Parity: nonzero rate & mean & std on val vs test_pub vs test_priv
        nz_v, nz_p, nz_r = (cv != 0).mean(), (ct[pub_r] != 0).mean(), (ct[~pub_r] != 0).mean()
        sd_p = fc(ct[pub_r], m_t[B["pub_f"]]).std() if False else ct[pub_r].std()
        sd_v = cv.std()
        sd_r = ct[~pub_r].std()
        if abs(mg / sg) >= 1.5 or j in (8, 12, 13, 14, 15):
            print(
                f"  [{j:2d}] {nm:24s} | zQSM={mg/sg:+5.2f} (d22={g22/s22:+4.1f} d24={g24/s24:+4.1f} nf={mnf/snf:+4.1f} fr={mfr/sfr:+4.1f})"
                f" | nz={nz_v:.2f}/{nz_p:.2f}/{nz_r:.2f} sd={sd_v:.3f}/{sd_p:.3f}/{sd_r:.3f}",
                flush=True,
            )


def probe_gen6_and_cp_and_pooling(v49: np.ndarray, B: dict, seg: dict):
    print("\n=== 3. GEN-6 STAGE-1 + POOLING (RAW vs FZSD) + V12_CAVITY_BP + R5 vs RV0 AUDIT ===")
    m_v, m_t, y, cl = B["m_v"], B["m_t"], B["y_v"], B["cl"]
    d22, d24, m100, c40, nf = seg["day 22"], seg["day 24"], seg["M>100"], seg["cold>=40%"], seg["no fut obs"]
    nd49 = ndcg_feed(y, v49, m_v)
    q49 = qsm_loss_np(v49, y, m_v, m_v > 0)
    ql49 = qsm_loss_np(v49, y, m_v, B["late_v"])

    all_mt = [
        "MT1_full_luo_s951", "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955", "MT6_poplight_g2_s956", "MT7_full_luo_d256_3L_g2_s957", "MT8_poplight_pseudo_g2_s958",
        "MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972",
        "MT19_poplight_v2_d256_3L_g6_s981", "MT20_full_g16_v2_d256_3L_g6_s982",
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", "DCN1_full_g16_d256_tabm16_g6_s991",
    ]
    M = {}
    for k in all_mt:
        tr_v = fc(np.load(D45 / k / "val_scores.npy").astype(np.float64), m_v)
        tr_t = fc(np.load(D45 / k / "test_scores.npy").astype(np.float64), m_t)
        ft_v = fc(np.load(D45 / f"FT_{k}" / "val_ft_scores.npy").astype(np.float64), m_v)
        ft_t = fc(np.load(D45 / f"FT_{k}" / "test_ft_scores.npy").astype(np.float64), m_t)
        fw_p = D45 / f"FT_{k}" / "val_fwd_scores.npy"
        fw_v = fc(np.load(fw_p).astype(np.float64), m_v) if fw_p.exists() else ft_v
        M[k] = dict(tr_v=tr_v, tr_t=tr_t, ft_v=ft_v, fw_v=fw_v, ft_t=ft_t)
    # Also check FT5B_MT20!
    ft5b_v = fc(np.load(D45 / "FT5B_MT20_full_g16_v2_d256_3L_g6_s982/val_ft_scores.npy").astype(np.float64), m_v)
    print(f"  [FT5B_MT20] solo NDCG={ndcg_feed(y, ft5b_v, m_v).mean():.5f} Q={qsm_loss_np(ft5b_v, y, m_v, m_v>0):.5f} vs FT_MT20 NDCG={ndcg_feed(y, M['MT20_full_g16_v2_d256_3L_g6_s982']['ft_v'], m_v).mean():.5f} Q={qsm_loss_np(M['MT20_full_g16_v2_d256_3L_g6_s982']['ft_v'], y, m_v, m_v>0):.5f}")

    s1_44_v = fc(ld("A_s1_44a_v").astype(np.float64), m_v)
    s1_std = float(s1_44_v.std())
    rv_49 = ld("rv_v").astype(np.float64)
    cp_49 = ld("wcp_v").astype(np.float64)
    s2_49 = ld("v049_s2_o").astype(np.float64)
    w49 = json.loads(Path("configs/v049_10mt_edge_pfdclean.json").read_text())["weights"]
    w51 = json.loads(Path("configs/v051_gen6_muontabrv2_dcn.json").read_text())["weights"]

    def combine_raw(w_dict, ftw=0.50):
        """P1.9 #11 fix: clean global-std normalized logit pooling (NO triple within-feed z-score confidence flattening!)."""
        wsum = sum(v for v in w_dict.values() if v > 0)
        wd = {k: v / wsum for k, v in w_dict.items() if v > 0}
        tr = sum(w * (M[k]["tr_v"] / M[k]["tr_v"].std()) for k, w in wd.items())
        ft = sum(w * (M[k]["ft_v"] / M[k]["ft_v"].std()) for k, w in wd.items())
        return fc((1.0 - ftw) * (tr / tr.std()) + ftw * (ft / ft.std()), m_v)

    def build_s1(w_dict, mode="fzsd", a_mt=0.85):
        if mode == "fzsd":
            vo, _, _ = combine_mt_fzsd(M, w_dict, m_v, m_t, ftw=0.50)
        else:
            vo = combine_raw(w_dict, ftw=0.50)
        s = (1.0 - a_mt) * s1_44_v + a_mt * vo * (s1_std / vo.std())
        return s * (s1_std / s.std())

    def show(tag, sc):
        nd = ndcg_feed(y, sc, m_v)
        q = qsm_loss_np(sc, y, m_v, m_v > 0)
        ql = qsm_loss_np(sc, y, m_v, B["late_v"])
        mu, se = paired(nd - nd49, cluster=cl)
        m22, _ = paired((nd - nd49)[d22], cluster=cl[d22])
        m24, _ = paired((nd - nd49)[d24], cluster=cl[d24])
        m1, _ = paired((nd - nd49)[m100], cluster=cl[m100])
        mc, _ = paired((nd - nd49)[c40], cluster=cl[c40])
        mn, _ = paired((nd - nd49)[nf], cluster=cl[nf])
        print(
            f"  {tag:40s} | dALL={mu:+.5f}±{se:.5f} dQ={q-q49:+.5f} dQl={ql-ql49:+.5f}"
            f" | d22={m22:+.5f} d24={m24:+.5f} | M>100={m1:+.5f} c40={mc:+.5f} nf={mn:+.5f}",
            flush=True,
        )

    # Compare pooling methods on v049 and v051!
    show("v049 (fzsd, ref)", build_s1(w49, "fzsd") + rv_49 + cp_49 + s2_49)
    show("v049 (RAW logit pooling - P1.9#11)", build_s1(w49, "raw") + rv_49 + cp_49 + s2_49)
    show("v051 Gen-6 (fzsd, S2 held)", build_s1(w51, "fzsd") + rv_49 + cp_49 + s2_49)
    show("v051 Gen-6 (RAW pooling, S2 held)", build_s1(w51, "raw") + rv_49 + cp_49 + s2_49)

    # Balanced Gen-6 (don't overweight single MT20 at 25%; give MT20=16%, MT5=18%, DCN1=10%, poplight=30%: MT8=12%+MT22=10%+MT19=5%+MT6=3%)
    w_bal = {
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.16,
        "MT5_full_g16_knots_g2_s955": 0.18,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.10,
        "MT18_edge_g16_pfdclean_s972": 0.08,
        "MT17_edge_luo_g16_clean_s971": 0.08,
        "MT4_full_luo_knots_g2_s954": 0.05,
        "MT3_full_luo_pseudo_g2_s953": 0.05,
        "MT8_poplight_pseudo_g2_s958": 0.12,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.10,
        "MT19_poplight_v2_d256_3L_g6_s981": 0.05,
        "MT6_poplight_g2_s956": 0.03,
    }
    show("Gen-6 Balanced (fzsd, S2 held)", build_s1(w_bal, "fzsd") + rv_49 + cp_49 + s2_49)
    show("Gen-6 Balanced (RAW, S2 held)", build_s1(w_bal, "raw") + rv_49 + cp_49 + s2_49)

    # Also test MT20/MT22 with _qsm checkpoint (for tr_v)!
    M_qsm = {k: dict(v) for k, v in M.items()}
    for k in ("MT20_full_g16_v2_d256_3L_g6_s982", "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", "MT19_poplight_v2_d256_3L_g6_s981"):
        M_qsm[k]["tr_v"] = fc(np.load(D45 / k / "val_scores_qsm.npy").astype(np.float64), m_v)
    def combine_raw_q(w_dict):
        wsum = sum(v for v in w_dict.values() if v > 0)
        wd = {k: v / wsum for k, v in w_dict.items() if v > 0}
        tr = sum(w * (M_qsm[k]["tr_v"] / M_qsm[k]["tr_v"].std()) for k, w in wd.items())
        ft = sum(w * (M_qsm[k]["ft_v"] / M_qsm[k]["ft_v"].std()) for k, w in wd.items())
        vo = fc(0.5 * (tr / tr.std()) + 0.5 * (ft / ft.std()), m_v)
        s = 0.15 * s1_44_v + 0.85 * vo * (s1_std / vo.std())
        return s * (s1_std / s.std())
    show("Gen-6 Balanced (RAW + _qsm tr ckpts)", combine_raw_q(w_bal) + rv_49 + cp_49 + s2_49)

    # Test CP blend: cp5+fj9 + V12_CAVITY_BP_ENS4 (and V12_CB_QSM_d7)!
    has_v = B["has_v"]
    v12_bp = np.load(D49 / "counter_v12_clean/val_V12_CAVITY_BP_ENS4.npy").astype(np.float64)
    v12_bp = np.where(has_v, v12_bp - v12_bp[has_v].mean(), 0.0)
    v12_bp *= cp_49[has_v].std() / v12_bp[has_v].std()
    v12_cb = np.load(D49 / "counter_v12_clean/val_V12_CB_QSM_d7.npy").astype(np.float64)
    v12_cb = np.where(has_v, v12_cb - v12_cb[has_v].mean(), 0.0)
    v12_cb *= cp_49[has_v].std() / v12_cb[has_v].std()
    for w12 in (0.35, 0.50, 0.65, 1.00):
        cp_mix = (1.0 - w12) * cp_49 + w12 * v12_bp
        cp_mix *= cp_49[has_v].std() / cp_mix[has_v].std()
        show(f"v049 + CP mix (w_V12_BP={w12:.2f})", ld("v049_s1_vo") + rv_49 + cp_mix + s2_49)
    cp_mix_cb = 0.45 * cp_49 + 0.35 * v12_bp + 0.20 * v12_cb
    cp_mix_cb *= cp_49[has_v].std() / cp_mix_cb[has_v].std()
    show("v049 + CP mix (45cp+35V12BP+20V12CB)", ld("v049_s1_vo") + rv_49 + cp_mix_cb + s2_49)

    # Test Gen-6 Balanced RAW + CP mix!
    show("Gen-6 Bal RAW + CP mix (50/50 V12BP)", build_s1(w_bal, "raw") + rv_49 + (0.5*cp_49 + 0.5*v12_bp)*(cp_49[has_v].std()/(0.5*cp_49+0.5*v12_bp)[has_v].std()) + s2_49)

    # Check R5 vs rv0 on base_no_rv!
    base_norv = ld("v049_s1_vo") + cp_49 + s2_49
    r5 = np.mean([fc(np.load(D49 / f"resid_v5_muon/val_{k}.npy").astype(np.float64), m_v) for k in ("R5_LGB_BCE", "R5_LGB_SoftCE", "R5_XGB_d6", "R5_XGB_lg63")], axis=0)
    q_nr = qsm_loss_np(base_norv, y, m_v, m_v > 0)
    print(f"  [rv0 vs R5 on base_norv]: base_norv Q={q_nr:.5f} | +rv0 dQ={q49-q_nr:+.5f} | +R5(w=1.0) dQ={qsm_loss_np(base_norv+r5, y, m_v, m_v>0)-q_nr:+.5f} | corr(rv0, R5)={np.corrcoef(rv_49, r5)[0,1]:.3f}")


def probe_xqv_blocks(B: dict, seg: dict):
    print("\n=== 4. STAGE-2 XQv BLOCK-BY-BLOCK AUDIT (DAY 22 vs DAY 24 — CHECKING LEAKY v4_h1 / vt3!) ===")
    m_v, y, cl = B["m_v"], B["y_v"], B["cl"]
    d22, d24 = seg["day 22"], seg["day 24"]
    b49 = ld("v049_s1_vo").astype(np.float64) + ld("rv_v") + ld("wcp_v")
    hit_f = np.maximum.reduceat((B["hits_v"] > 0.5).astype(np.int8), B["off_v"][:-1]).astype(bool)
    ev = b49 - 3.0 * B["neg_v"]  # clean P1.4 base (exclude hit_f in fit)
    uid, fid = ld("user_id_val").astype(np.int64), ld("feed_id_val").astype(np.int64)
    folds = feed_hash_fold(np.where(uid > 0, uid, -1 - fid).astype(np.uint64), 5, seed=42)

    XQv = ld("A_XQv").astype(np.float64)
    blocks = build_all_global_features()
    n_v123 = blocks["v123"][0].shape[1]
    n_v4 = blocks["v4"][0].shape[1]
    print(f"  XQv total cols={XQv.shape[1]} | v123=0:{n_v123}, v4={n_v123}:{n_v123+n_v4}, rest={n_v123+n_v4}:{XQv.shape[1]}")
    print(f"  v123 names ({n_v123}): {blocks['v123'][2]}")
    print(f"  v4 names ({n_v4}): {blocks['v4'][2]}")

    nd0 = ndcg_feed(y, b49, m_v)
    q0 = qsm_loss_np(b49, y, m_v, m_v > 0)
    q0_22 = qsm_loss_np(b49, y, m_v, d22)
    q0_24 = qsm_loss_np(b49, y, m_v, d24)

    def eval_cols(tag, cols_idx):
        X = XQv[:, cols_idx]
        o = np.zeros(len(y))
        for k in range(5):
            tr = (folds != k) & (~hit_f)
            w1 = fit_qsm_w(ev, X, y, m_v, tr, 20000.0)
            w2 = fit_qsm_w(ev, X, y, m_v, tr, 30000.0)
            te = np.repeat(folds == k, m_v)
            o[te] = 0.55 * (X[te] @ w1) + 0.45 * (X[te] @ w2)
        sc = b49 + fc(o, m_v)
        nd = ndcg_feed(y, sc, m_v)
        mu, se = paired(nd - nd0, cluster=cl)
        m22, s22 = paired((nd - nd0)[d22], cluster=cl[d22])
        m24, s24 = paired((nd - nd0)[d24], cluster=cl[d24])
        dq = qsm_loss_np(sc, y, m_v, m_v > 0) - q0
        dq22 = qsm_loss_np(sc, y, m_v, d22) - q0_22
        dq24 = qsm_loss_np(sc, y, m_v, d24) - q0_24
        print(f"  {tag:32s} ({len(cols_idx):2d}c) | dALL={mu:+.5f}±{se:.5f} dQ={dq:+.5f} | d22={m22:+.5f}(dQ={dq22:+.5f}) | d24={m24:+.5f}(dQ={dq24:+.5f})", flush=True)

    all_c = list(range(XQv.shape[1]))
    eval_cols("ALL XQv (clean ~hit_f)", all_c)
    eval_cols("ONLY v123", list(range(0, n_v123)))
    eval_cols("ONLY v4", list(range(n_v123, n_v123 + n_v4)))
    eval_cols("ONLY K4+ev+tw+c4+r7 (no v123/v4)", list(range(n_v123 + n_v4, XQv.shape[1])))
    # Drop specifically the non-LUO leaky cols (vt3_ht1_lcnt, vt3_htpos_lcnt, v4_h1_*)!
    v123_names = blocks["v123"][2]
    v4_names = blocks["v4"][2]
    leaky = [i for i, nm in enumerate(v123_names) if "lcnt" in nm or "later" in nm or "vt3" in nm]
    leaky += [n_v123 + i for i, nm in enumerate(v4_names) if nm.startswith("v4_h1_")]
    clean_c = [i for i in all_c if i not in set(leaky)]
    print(f"  Identified non-LUO/v4_h1 cols ({len(leaky)}): {[v123_names[i] if i < n_v123 else v4_names[i-n_v123] for i in leaky]}")
    eval_cols("XQv MINUS non-LUO/v4_h1", clean_c)


def main():
    B = base()
    seg = segments(B)
    v49 = ld("v049_s1_vo").astype(np.float64) + ld("rv_v") + ld("wcp_v") + ld("v049_s2_o")
    probe_f2_union_find(v49, B, seg)
    probe_sem24(v49, B, seg)
    probe_gen6_and_cp_and_pooling(v49, B, seg)
    probe_xqv_blocks(B, seg)


if __name__ == "__main__":
    main()
