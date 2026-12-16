#!/usr/bin/env python3
"""Fast (<10s, <300MB RAM) exact 24h-gap laboratory test on VAL_EARLY (h00-24) -> 24h GAP -> VAL_LATE (h48-72)!
Mirrors VAL -> 24h GAP -> TEST_PUB with 100% chronological causality:
  1. Measures exact gain on `v060_FINAL` on `VAL_LATE` from `VAL_EARLY` real labeled ItemEB (how much does flat_v049 add?)
  2. Tests `VAL_EARLY` OTHER-USER HISTORY (`fav`, `sim`, `feed`, `search`, `contact`, `order`) on `VAL_LATE` items
     (especially FRESH `st_ic==0` items that appeared in `VAL_EARLY` history!) — strictly above `v060_FINAL`!
  3. Tests `VAL_EARLY -> VAL_LATE` `f5` & `f4` drift (`f5_late - f5_early`) strictly above `v060_FINAL`!
  4. Tests `VAL_EARLY` cross-feed impression count & mean `v060` score on `VAL_LATE` items!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group


def rao_z(x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> tuple[float, float]:
    """Exact within-feed softmax Rao score z-statistic strictly above baseline `sc` on `fmask` feeds!"""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    num = 0.0; den = 0.0
    for f in np.flatnonzero(fmask):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0: continue
        sf = sc[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        xf = x[s:e].astype(np.float64)
        mu = float((p * xf).sum())
        xc = xf - mu
        num += float(((yf / pf - p) * xc).sum())
        den += float((p * xc * xc).sum())
    z = num / max(np.sqrt(den), 1e-12)
    return float(z), float(num / max(den, 1e-12))


def main():
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    f4_v = np.load(F32 / "val_f4.npy").astype(np.float32)
    f5_v = np.load(F32 / "val_f5.npy").astype(np.float32)
    hiid_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)

    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp = np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64) - wcp

    t0 = int(ts_v.min())
    early_f = (ts_v - t0) < (36 * 3600)
    late_f = ~early_f
    print(f"VAL_EARLY={early_f.sum():,} feeds | VAL_LATE={late_f.sum():,} feeds | gap={(ts_v[late_f].min() - ts_v[early_f].max())/3600:.2f}h")

    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
    er = np.repeat(early_f, m_v)
    lr = np.repeat(late_f, m_v)
    ehr = np.repeat(early_f, h_v)

    # 1. Build VAL_EARLY item lookup tables (strictly BEFORE the 24h gap!)
    # 1a. Early impressions: count, clicks, mean f5, mean f4, mean v60
    e_iid = iid_v[er]
    e_y = y_v[er].astype(np.float64)
    e_f5 = f5_v[er].astype(np.float64)
    e_f4 = f4_v[er].astype(np.float64)
    e_sc = v60[er]
    # Calibrate early p_prior just like flat_v049
    cal = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0]*e_sc + w[1]) - e_y*(w[0]*e_sc + w[1])), [1.0, -3.5], method="BFGS").x
    e_p = expit(np.clip(cal[0] * e_sc + cal[1], -20.0, 20.0))

    ord_e = np.argsort(e_iid, kind="mergesort")
    e_iid_s = e_iid[ord_e]
    sp = np.flatnonzero(np.diff(e_iid_s)) + 1
    st = np.r_[0, sp]; en = np.r_[sp, len(e_iid_s)]
    u_e_iid = e_iid_s[st]
    u_e_cnt = (en - st).astype(np.float64)
    u_e_pos = np.add.reduceat(e_y[ord_e], st)
    u_e_exp = np.add.reduceat(e_p[ord_e], st)
    u_e_f5  = np.add.reduceat(e_f5[ord_e], st) / u_e_cnt
    u_e_f4  = np.add.reduceat(e_f4[ord_e], st) / u_e_cnt
    u_e_sc  = np.add.reduceat(e_sc[ord_e], st) / u_e_cnt

    # Map onto all val rows (only evaluated on late_f!)
    idx = np.searchsorted(u_e_iid, iid_v)
    hit_e = (idx < len(u_e_iid)) & (u_e_iid[np.minimum(idx, len(u_e_iid)-1)] == iid_v)
    idx_c = np.minimum(idx, len(u_e_iid)-1)
    eb_late = np.where(hit_e, 0.50 * np.log((u_e_pos[idx_c] + 0.80) / (u_e_exp[idx_c] + 0.80)), 0.0)
    ecnt_late = np.where(hit_e, np.log1p(u_e_cnt[idx_c]), 0.0)
    df5_24h = np.where(hit_e, f5_v - u_e_f5[idx_c], 0.0)
    df4_24h = np.where(hit_e, f4_v - u_e_f4[idx_c], 0.0)
    esc_diff = np.where(hit_e, u_e_sc[idx_c] - v60, 0.0)

    # 1b. Early OTHER-USER history counts (total, fav et==4, sim et==1&es==4, tx et>1, order et in 5,6,8,9)
    eh_iid = hiid_v[ehr]; eh_et = het_v[ehr]; eh_es = hes_v[ehr]
    ord_h = np.argsort(eh_iid, kind="mergesort")
    eh_s = eh_iid[ord_h]; et_s = eh_et[ord_h]; es_s = eh_es[ord_h]
    sph = np.flatnonzero(np.diff(eh_s)) + 1
    sth = np.r_[0, sph]; enh = np.r_[sph, len(eh_s)]
    uh_iid = eh_s[sth]
    uh_all = (enh - sth).astype(np.float64)
    uh_fav = np.add.reduceat((et_s == 4).astype(np.float64), sth)
    uh_sim = np.add.reduceat(((et_s == 1) & (es_s == 4)).astype(np.float64), sth)
    uh_tx  = np.add.reduceat((et_s > 1).astype(np.float64), sth)
    uh_ord = np.add.reduceat(np.isin(et_s, [5, 6, 8, 9]).astype(np.float64), sth)

    ih = np.searchsorted(uh_iid, iid_v)
    hit_h = (ih < len(uh_iid)) & (uh_iid[np.minimum(ih, len(uh_iid)-1)] == iid_v)
    ih_c = np.minimum(ih, len(uh_iid)-1)
    h_all_l = np.where(hit_h, np.log1p(uh_all[ih_c]), 0.0)
    h_fav_l = np.where(hit_h, np.log1p(uh_fav[ih_c]), 0.0)
    h_sim_l = np.where(hit_h, np.log1p(uh_sim[ih_c]), 0.0)
    h_tx_l  = np.where(hit_h, np.log1p(uh_tx[ih_c]), 0.0)
    h_ord_l = np.where(hit_h, np.log1p(uh_ord[ih_c]), 0.0)
    h_all_fresh = np.where(hit_h & fr_v, np.log1p(uh_all[ih_c]), 0.0)

    print(f"VAL_LATE overlap with VAL_EARLY: cand={100*hit_e[lr].mean():.2f}% | hist={100*hit_h[lr].mean():.2f}% | fresh_in_hist={100*(hit_h & fr_v)[lr].mean():.2f}%")

    print("\n=== RAO SCORE Z-TEST ON VAL_LATE (h48-72) STRICTLY ABOVE v060_FINAL & ABOVE v060_FINAL+ItemEB! ===")
    nd0 = ndcg_by_group(y_v, v60, m_v, (None,))["ndcg"][late_f].mean()
    q0 = qsm_loss_np(v60, y_v, m_v, late_f)
    v60_eb = v60 + eb_late
    nd_eb = ndcg_by_group(y_v, v60_eb, m_v, (None,))["ndcg"][late_f].mean()
    q_eb = qsm_loss_np(v60_eb, y_v, m_v, late_f)
    print(f"  [BASE v060_FINAL on VAL_LATE]        NDCG={nd0:.5f} Q={q0:.5f}")
    print(f"  [+VAL_EARLY flat_v049 ItemEB (1.0x)] NDCG={nd_eb:.5f} ({nd_eb-nd0:+.5f}) Q={q_eb:.5f} ({q_eb-q0:+.5f})")

    feats = [
        ("eb_late (real early labels!)", eb_late),
        ("ecnt_late (early imp cnt)",    ecnt_late),
        ("df5_24h (f5_late - f5_early)", df5_24h),
        ("df4_24h (f4_late - f4_early)", df4_24h),
        ("esc_diff (early_sc - cur_sc)", esc_diff),
        ("h_all_l (early other hist)",   h_all_l),
        ("h_fav_l (early other fav)",    h_fav_l),
        ("h_sim_l (early other sim)",    h_sim_l),
        ("h_tx_l  (early other tx)",     h_tx_l),
        ("h_ord_l (early other order)",  h_ord_l),
        ("h_all_fresh (fresh in hist!)", h_all_fresh),
    ]
    for nm, x in feats:
        z1, b1 = rao_z(x, v60, y_v, m_v, late_f)
        z2, b2 = rao_z(x, v60_eb, y_v, m_v, late_f)
        # Check exact NDCG/QSM with conservative 0.5*b2 step on top of v60_eb
        s_t = v60_eb + 0.5 * b2 * x
        dnd = ndcg_by_group(y_v, s_t, m_v, (None,))["ndcg"][late_f].mean() - nd_eb
        dq = qsm_loss_np(s_t, y_v, m_v, late_f) - q_eb
        print(f"  {nm:30s}: z@v60={z1:+6.2f}σ | z@v60+EB={z2:+6.2f}σ (beta={b2:+.3f}) | +0.5b: dND={dnd:+.5f} dQ={dq:+.5f}")


if __name__ == "__main__":
    main()
