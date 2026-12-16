"""Probe Untapped Breakthrough Signals STRICTLY ON TOP OF v046b (0.406695 val / 0.401990 LB)!

Tests 5 orthogonal hypotheses on val & checks test_pub / test_priv coverage & parity:
  P1: STRICTLY-FUTURE (t' > t) Other-User History Events (fut_luo_after: views/clicks/favs/contacts in (t, t+6h], (t, t+24h], (t, end])
      AND future-vs-past velocity ratio AND item survival/disappearance after t!
      (Strictly leave-user-out! Checks incremental logloss & NDCG ON TOP of v046b!)
  P2: Same-User Multi-Feed Future Intent (excluding exact fixed_hits & repeat_neg already in v046b!):
      - H2: cos(cand_emb, u(t2) - u(t1)) user embedding drift
      - H3: max_cos(cand_emb, new_hist(t2 \ t1)) non-exact future history similarity
      - H3c: cand_cat == mode/any(new_hist_cat(t2 \ t1))
  P3: Same-User Earlier-Val Non-Click / Click History (strictly fit Day 18 -> late Day 19 test!):
      - If user u saw item i in Day 18 with y=0 (non-click), and sees i again in Day 19 (or val -> test_pub!), what is CTR?!
      - If user u clicked item j in Day 18 (y=1), cos(cand_emb, clicked_emb) in Day 19!
  P4: Within-Feed Relative Counter-Physics Signal:
      - Does feed-centered / rank-relative cp5 (cand's future f5 jump relative to feed max/mean of other has_fut items!)
        add signal on top of pointwise cp5?!
  P5: Residual Error Analysis of v046b:
      - Where is v046b STILL losing NDCG? By feed size m, cold share, user_id==0 vs u>0, has_fut==0 vs 1, top-1 vs top-10!
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.make_sub_v043 import cv_user_qsm, fc
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")


def load_emb(sp: str):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def fit_delta_ll(base: np.ndarray, feat: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    b, f, yy = base[mask], feat[mask], y[mask].astype(np.float64)
    # Baseline calibrated logloss
    r0 = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0] * b + w[1]) - yy * (w[0] * b + w[1])), [1.0, -3.5], method="BFGS")
    r1 = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * b + w[1] * f + w[2]) - yy * (w[0] * b + w[1] * f + w[2])),
        [r0.x[0], 0.0, r0.x[1]],
        method="BFGS",
    )
    return float(r0.fun), float(r1.fun - r0.fun), float(r1.x[1])


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    # Reconstruct exact v046b val_clean & val_eval scores
    names = ["MT1_full_luo_s951", "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954", "MT5_full_g16_knots_g2_s955"]
    M = {k: load_mt(k, m_v, m_t) for k in names}
    w5 = {
        "MT1_full_luo_s951": 0.65 * 0.215,
        "MT2_poplight_s952": 0.65 * 0.280,
        "MT3_full_luo_pseudo_g2_s953": 0.65 * 0.245,
        "MT4_full_luo_knots_g2_s954": 0.65 * 0.260,
        "MT5_full_g16_knots_g2_s955": 0.35,
    }
    mt_v = fc(sum(w * (0.5 * (M[k]["tr_v"] / M[k]["tr_v"].std()) + 0.5 * (M[k]["ft_v"] / M[k]["ft_v"].std())) for k, w in w5.items()), m_v)
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_std = float(s1_44_v.std())
    s1_v = 0.15 * s1_44_v + 0.85 * (mt_v * (s1_std / float(mt_v.std())))
    s1_v *= s1_std / float(s1_v.std())
    fj9_v = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_v = np.where(has_v, fj9_v - fj9_v[has_v].mean(), 0.0)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    bc_v = s1_v + A["resid44a_v"] + 0.95 * cp_v
    be_v = bc_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    o1, _ = cv_user_qsm(be_v, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, _ = cv_user_qsm(be_v, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    s2_v = fc(0.55 * o1 + 0.45 * o2, m_v)
    v46b_c = bc_v + s2_v
    v46b_e = be_v + s2_v
    nd_ref = ndcg_by_group(y_v, v46b_e, m_v, (None,))["ndcg"]
    print(f"Base v046b eval: val={nd_ref.mean():.6f} pub_mix={np.average(nd_ref,weights=w_pub):.6f} priv_mix={np.average(nd_ref,weights=w_priv):.6f}", flush=True)

    # =========================================================================
    # P1: STRICTLY-FUTURE (t' > t) Other-User History Events & Survival inside val (and test coverage!)
    # =========================================================================
    print("\n=== [P1] STRICTLY-FUTURE (t' > t) OTHER-USER HISTORIES & ITEM SURVIVAL (ZERO-LEAK!) ===", flush=True)
    for sp, is_val in [("val", True), ("test", False)]:
        m = np.load(NN / f"{sp}/m.npy")
        h = np.load(NN / f"{sp}/h.npy")
        u = np.load(NN / f"{sp}/user_id.npy")
        ts = np.load(NN / f"{sp}/timestamp.npy")
        ci = np.load(NN / f"{sp}/item_id.npy")
        hi = np.load(NN / f"{sp}/history__item_id.npy")
        het = np.load(NN / f"{sp}/history__event_type.npy")
        ts_c = np.repeat(ts, m)
        u_c = np.repeat(u, m)
        ts_h = np.repeat(ts, h)
        u_h = np.repeat(u, h)
        # Filter history events to items that appear as candidates in this split!
        u_ci = np.unique(ci)
        max_i = int(u_ci.max()) + 1
        in_c = np.zeros(max_i, dtype=bool)
        in_c[u_ci] = True
        ok_h = (hi > 0) & (hi < max_i)
        ok_h[ok_h] &= in_c[hi[ok_h]]
        hi_s, ts_hs, u_hs, et_hs = hi[ok_h], ts_h[ok_h], u_h[ok_h], het[ok_h]

        # Sort history events by (item_id, timestamp) for exact binary-search strictly-after-t counts!
        ord_h = np.lexsort((ts_hs, hi_s))
        hi_s, ts_hs, u_hs, et_hs = hi_s[ord_h], ts_hs[ord_h], u_hs[ord_h], et_hs[ord_h]
        # Build per-item bounds
        itm_u, first_i, cnt_i = np.unique(hi_s, return_index=True, return_counts=True)
        h_start = np.full(max_i, -1, dtype=np.int64)
        h_end = np.zeros(max_i, dtype=np.int64)
        h_start[itm_u] = first_i
        h_end[itm_u] = first_i + cnt_i

        # Also candidate impressions sorted by (item_id, timestamp) for future impression count & survival!
        ord_c = np.lexsort((ts_c, ci))
        ci_s, ts_cs, u_cs = ci[ord_c], ts_c[ord_c], u_c[ord_c]
        itm_c, first_c, cnt_c = np.unique(ci_s, return_index=True, return_counts=True)
        c_start = np.full(max_i, -1, dtype=np.int64)
        c_end = np.zeros(max_i, dtype=np.int64)
        c_start[itm_c] = first_c
        c_end[itm_c] = first_c + cnt_c

        # Vectorized lookup via searchsorted on composite key (item_id * 2^32 + ts)!
        # Shift ts by min_ts so it fits cleanly in int32
        t0 = int(ts.min())
        SHIFT = 1 << 24  # ~16.7M seconds = 194 days!
        key_h = hi_s.astype(np.int64) * SHIFT + (ts_hs - t0).astype(np.int64)
        key_c_now = ci.astype(np.int64) * SHIFT + (ts_c - t0).astype(np.int64)
        # Strictly after t (t' > t), within +6h, +24h, +48h, and all after t!
        idx_now = np.searchsorted(key_h, key_c_now, side="right")
        idx_6h = np.searchsorted(key_h, key_c_now + 21600, side="right")
        idx_24h = np.searchsorted(key_h, key_c_now + 86400, side="right")
        idx_end = np.searchsorted(key_h, (ci.astype(np.int64) + 1) * SHIFT, side="left")
        idx_beg = np.searchsorted(key_h, ci.astype(np.int64) * SHIFT, side="left")

        fut_all = np.maximum(0, idx_end - idx_now)
        fut_6h = np.maximum(0, idx_6h - idx_now)
        fut_24h = np.maximum(0, idx_24h - idx_now)
        past_in_sp = np.maximum(0, idx_now - idx_beg)

        # Also strictly-after-t TX events (event_type > 1: click/fav/contact/chat!) via prefix sum!
        tx_pref = np.r_[0, np.cumsum((et_hs > 1).astype(np.int32))]
        et1_pref = np.r_[0, np.cumsum((et_hs == 1).astype(np.int32))]
        fut_tx = np.maximum(0, tx_pref[idx_end] - tx_pref[idx_now])
        fut_tx_24h = np.maximum(0, tx_pref[idx_24h] - tx_pref[idx_now])
        past_tx = np.maximum(0, tx_pref[idx_now] - tx_pref[idx_beg])

        # Strictly-after-t candidate impressions!
        key_cc = ci_s.astype(np.int64) * SHIFT + (ts_cs - t0).astype(np.int64)
        c_now = np.searchsorted(key_cc, key_c_now, side="right")
        c_24h = np.searchsorted(key_cc, key_c_now + 86400, side="right")
        c_end_i = np.searchsorted(key_cc, (ci.astype(np.int64) + 1) * SHIFT, side="left")
        c_beg_i = np.searchsorted(key_cc, ci.astype(np.int64) * SHIFT, side="left")
        fut_imp = np.maximum(0, c_end_i - c_now)
        fut_imp_24h = np.maximum(0, c_24h - c_now)
        past_imp = np.maximum(0, c_now - c_beg_i)
        # Future-to-past velocity & future engagement per future impression!
        # Exclude exact same-user hits (mask hits_v when checking val!)
        if is_val:
            mask_nohit = A["hits_v"] == 0
            # Check coverage on ALL, has_fut==0 (COLD TO cp5!!), and fresh!
            print(f"  [val] fut_all>0: all={100*(fut_all>0).mean():.1f}% | on ~has_fut (UNOBSERVED BY cp5!!): {100*(fut_all[~has_v]>0).mean():.1f}% | fut_24h>0: {100*(fut_24h>0).mean():.1f}% | fut_tx>0: {100*(fut_tx>0).mean():.1f}%", flush=True)
            feats = {
                "log_fut_all": np.log1p(fut_all.astype(np.float64)),
                "log_fut_24h": np.log1p(fut_24h.astype(np.float64)),
                "log_fut_6h": np.log1p(fut_6h.astype(np.float64)),
                "log_fut_tx": np.log1p(fut_tx.astype(np.float64)),
                "log_fut_tx_24h": np.log1p(fut_tx_24h.astype(np.float64)),
                "fut_m_past_log": np.log1p(fut_all.astype(np.float64)) - np.log1p(past_in_sp.astype(np.float64)),
                "fut_eng_rate": np.log((fut_all + 0.5) / (fut_imp + 2.0)),
                "fut_tx_rate": np.log((fut_tx + 0.3) / (fut_imp + 2.0)),
                "fut_24h_eng_rate": np.log((fut_24h + 0.5) / (fut_imp_24h + 2.0)),
                "fut_imp_m_past": np.log1p(fut_imp.astype(np.float64)) - np.log1p(past_imp.astype(np.float64)),
            }
            for fn, fv in feats.items():
                # Strictly exclude fixed_hits rows so zero contamination from own-user hits!
                ll0, dll, coef = fit_delta_ll(v46b_c, fv, y_v, mask_nohit)
                ll0_u, dll_u, coef_u = fit_delta_ll(v46b_c, fv, y_v, mask_nohit & (~has_v))
                # Quick NDCG check with tiny step alpha=coef (properly feed-centered!)
                nd_p = ndcg_by_group(y_v, v46b_e + coef * fc(fv, m_v), m_v, (None,))["ndcg"]
                dv, _ = wstats(nd_p - nd_ref)
                dp, _ = wstats(nd_p - nd_ref, w_pub)
                dr, _ = wstats(nd_p - nd_ref, w_priv)
                print(
                    f"    {fn:18s} | dLL_all={dll:+.6f} (c={coef:+.4f}) | dLL_~has_fut={dll_u:+.6f} | dNDCG: v={dv:+.5f} pub={dp:+.5f} priv={dr:+.5f}",
                    flush=True,
                )
        else:
            print(
                f"  [test_pub ] fut_all>0: {100*(fut_all[pub_r]>0).mean():.1f}% | ~has_fut: {100*(fut_all[pub_r & ~has_t]>0).mean():.1f}% | fut_24h>0: {100*(fut_24h[pub_r]>0).mean():.1f}% | fut_tx>0: {100*(fut_tx[pub_r]>0).mean():.1f}%",
                flush=True,
            )
            print(
                f"  [test_priv] fut_all>0: {100*(fut_all[~pub_r]>0).mean():.1f}% | ~has_fut: {100*(fut_all[(~pub_r) & ~has_t]>0).mean():.1f}% | fut_24h>0: {100*(fut_24h[~pub_r]>0).mean():.1f}% | fut_tx>0: {100*(fut_tx[~pub_r]>0).mean():.1f}%",
                flush=True,
            )

    # =========================================================================
    # P2: SAME-USER MULTI-FEED NON-EXACT FUTURE INTENT (H2 user_emb drift + H3 new_hist sim) ON TOP OF v046b!
    # =========================================================================
    print("\n=== [P2] SAME-USER MULTI-FEED NON-EXACT FUTURE INTENT ON TOP OF v046b ===", flush=True)
    uv = np.load(NN / "val/user_id.npy")
    hv = np.load(NN / "val/h.npy")
    cov = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hov = np.r_[0, np.cumsum(hv, dtype=np.int64)]
    ev = np.load(NN / "val/item_id__embedding_idx.npy")
    cv = np.load(NN / "val/category_id.npy")
    uev = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    hev = np.load(NN / "val/history__item_id__embedding_idx.npy")
    hcv = np.load(NN / "val/history__category_id.npy")
    emb_v = load_emb("val")

    df_u = pl.DataFrame({"f": np.arange(len(uv)), "u": uv, "ts": ts_v}).filter(pl.col("u") > 0).sort(["u", "ts"])
    f_arr, u_arr = df_u["f"].to_numpy(), df_u["u"].to_numpy()
    h2_drift = np.zeros(len(y_v), dtype=np.float64)
    h3_sim = np.zeros(len(y_v), dtype=np.float64)
    h3_cat = np.zeros(len(y_v), dtype=np.float64)
    has_next_u = np.zeros(len(y_v), dtype=bool)
    for idx in range(len(f_arr) - 1):
        if u_arr[idx] != u_arr[idx + 1]:
            continue
        f1, f2 = int(f_arr[idx]), int(f_arr[idx + 1])
        s1, e1 = int(cov[f1]), int(cov[f1 + 1])
        has_next_u[s1:e1] = True
        ci = ev[s1:e1]
        ce = emb_v[np.maximum(ci, 0)].astype(np.float32)
        ce /= np.linalg.norm(ce, axis=1, keepdims=True) + 1e-6
        ce[ci < 0] = 0.0
        du = uev[f2] - uev[f1]
        dn = float(np.linalg.norm(du))
        if dn > 1e-4:
            h2_drift[s1:e1] = ce @ (du / dn)
        h1_set = set(hev[hov[f1] : hov[f1 + 1]].tolist())
        h2_sl = hev[hov[f2] : hov[f2 + 1]]
        hc2_sl = hcv[hov[f2] : hov[f2 + 1]]
        new_mask = np.array([(x >= 0) and (x not in h1_set) for x in h2_sl.tolist()], dtype=bool)
        if new_mask.any():
            nh_e_idx = h2_sl[new_mask][:32]
            nh_cats = set(hc2_sl[new_mask][:32].tolist())
            nh_e = emb_v[nh_e_idx].astype(np.float32)
            nh_e /= np.linalg.norm(nh_e, axis=1, keepdims=True) + 1e-6
            sim_mat = ce @ nh_e.T
            # Strictly exclude exact embedding match (already in fixed_hits!)
            sim_mat[ci[:, None] == nh_e_idx[None, :]] = -1.0
            h3_sim[s1:e1] = np.maximum(0.0, sim_mat.max(axis=1))
            h3_cat[s1:e1] = np.array([1.0 if int(c) in nh_cats else 0.0 for c in cv[s1:e1]], dtype=np.float64)

    m_u = has_next_u & (A["hits_v"] == 0)
    print(f"  val rows with later same-user feed: {has_next_u.sum():,} ({100*has_next_u.mean():.2f}%)", flush=True)
    for fn, fv in [("h2_u_drift", h2_drift), ("h3_newh_sim", h3_sim), ("h3_newh_cat", h3_cat)]:
        _, dll, coef = fit_delta_ll(v46b_c, fv, y_v, m_u)
        nd_p = ndcg_by_group(y_v, v46b_e + np.where(has_next_u, coef * fv, 0.0), m_v, (None,))["ndcg"]
        dv, _ = wstats(nd_p - nd_ref)
        dp, _ = wstats(nd_p - nd_ref, w_pub)
        dr, _ = wstats(nd_p - nd_ref, w_priv)
        print(f"    {fn:14s} | dLL(on next_u)={dll:+.6f} (c={coef:+.4f}) | dNDCG: v={dv:+.5f} pub={dp:+.5f} priv={dr:+.5f}", flush=True)

    # =========================================================================
    # P3: FEED-RELATIVE COUNTER-PHYSICS + ERROR DECOMPOSITION OF v046b!
    # =========================================================================
    print("\n=== [P3] FEED-RELATIVE COUNTER-PHYSICS & v046b SLICE DECOMPOSITION ===", flush=True)
    # Check if centering cp_v WITHIN FEED among has_fut items helps!
    offs = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    cp_fmax = np.zeros_like(cp_v)
    cp_fstd = np.zeros_like(cp_v)
    for f in range(len(m_v)):
        a, b = int(offs[f]), int(offs[f + 1])
        mk = has_v[a:b]
        if mk.sum() >= 2:
            vals = cp_v[a:b][mk]
            cp_fmax[a:b] = np.where(mk, cp_v[a:b] - vals.max(), 0.0)
            cp_fstd[a:b] = np.where(mk, (cp_v[a:b] - vals.mean()) / (vals.std() + 0.1), 0.0)
    for fn, fv in [("cp_gap_to_fmax", cp_fmax), ("cp_feed_z", cp_fstd)]:
        _, dll, coef = fit_delta_ll(v46b_c, fv, y_v, has_v & (A["hits_v"] == 0))
        nd_p = ndcg_by_group(y_v, v46b_e + coef * fv, m_v, (None,))["ndcg"]
        dv, _ = wstats(nd_p - nd_ref)
        dp, _ = wstats(nd_p - nd_ref, w_pub)
        dr, _ = wstats(nd_p - nd_ref, w_priv)
        print(f"    {fn:16s} | dLL(has_fut)={dll:+.6f} (c={coef:+.4f}) | dNDCG: v={dv:+.5f} pub={dp:+.5f} priv={dr:+.5f}", flush=True)

    # Slice decomposition of v046b
    v_cs = W["v_cs"]
    f_has = np.add.reduceat(has_v.astype(np.float64), offs[:-1]) / m_v
    print("\n=== [P4] WHERE IS v046b STILL WEAK? (Per-Slice NDCG Breakdown) ===", flush=True)
    for tag, mk in [
        ("ALL             ", np.ones(len(m_v), bool)),
        ("m <= 30         ", m_v <= 30),
        ("30 < m <= 80    ", (m_v > 30) & (m_v <= 80)),
        ("m > 80          ", m_v > 80),
        ("cold < 0.15     ", v_cs < 0.15),
        ("0.15 <= cold<0.45", (v_cs >= 0.15) & (v_cs < 0.45)),
        ("cold >= 0.45    ", v_cs >= 0.45),
        ("user_id == 0    ", uv == 0),
        ("user_id > 0     ", uv > 0),
        ("has_fut_sh < 0.3", f_has < 0.3),
        ("has_fut_sh >=0.7", f_has >= 0.7),
    ]:
        print(f"  {tag:18s} | n={mk.sum():5d} ({100*mk.mean():5.1f}%) | NDCG={nd_ref[mk].mean():.5f}", flush=True)


if __name__ == "__main__":
    main()
