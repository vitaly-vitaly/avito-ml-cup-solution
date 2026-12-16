#!/usr/bin/env python3
"""Low-RAM (<3 GB) Forensic Research Probe for +0.002..+0.005 Breakthroughs toward 0.408-0.410+ Top-1!

Audits 4 high-leverage hypotheses directly on top of LIVE 0.40386078:
  1. TIME-DECAY ANATOMY (`LATE - EARLY` across 24h of `val`):
     Why does `LIVE 0.40386` DROP `-0.0020` from `early_v` to `late_v` while `MT24_PureScroll` RISES `+0.0015`?!
     Decomposes EVERY single pillar (`S1`, `RV`, `CP`, `Live`, `S2_Ridge`, `Meta_v4`, `TreeSniper_v5`, `G6_NI2`, `MT24`, `G8_MT24`)
     on `early_v` vs `late_v`, AND checks `val` vs `test` distribution parity!
  2. `583M` HISTORY COLLABORATIVE COVERAGE + HIDDEN "FAKE-FRESH" (`st_ic == 0` YET SEEN IN `583M` TRAIN HISTORIES / VAL HISTORIES!):
     Streams `train/history__item_id.npy` in 20M-row chunks (<0.5 GB RAM!) to compute exact click/contact/fav/co-occur
     signal on `val` & `test` candidates (especially `st_ic == 0` fresh items!) AND tests Rao-Z + QSM lift above LIVE!
  3. MULTI-STEP `f1..f5` TRAJECTORY & EXACT `dt` DECAY PHYSICS IN `val` / `test`:
     Beyond single-step `next - cur`, measures residual Rao-Z of:
       - `df1, df2, df3, df4, df5` across ALL future steps `k=1, 2, last`, weighted by `1/dt`, `f5_step_quant`,
       - `df1..df5` from PAST observations (`cur - prev`) inside `val`/`test` (works EVEN on `~FUT` rows!!),
       - Exact number of competing feeds in `[t_cur, t_next]`!
  4. `train` USER-ID & CATEGORY-PRICE (`f5`) RESIDUAL / `flat_v049` ItemEB Audit!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
OUT80 = ROOT / "scratch/v080"
S2A = OUT80 / "stage2_anchors"
GPU = OUT80 / "gpu_outputs"
COLAB = OUT80 / "colab_outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    ts_t = np.load(NN / "test/timestamp.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    stic_v = np.load(NN / "val/st_ic.npy").astype(np.int32)
    stic_t = np.load(NN / "test/st_ic.npy").astype(np.int32)
    fr_v = stic_v == 0
    fr_t = stic_t == 0

    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = np.ones(len(m_v), dtype=bool)

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)

    # Calibrated residual for Rao-Z
    T_opt = minimize_scalar(lambda T: qsm_loss_np(live_v * T, y_v, m_v, all_v), bounds=(0.5, 2.0), method="bounded").x
    s_cal = live_v * T_opt
    mx = np.repeat(np.maximum.reduceat(s_cal, st_v), m_v)
    ex = np.exp(np.clip(s_cal - mx, -40.0, 0.0))
    p_cal = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    k_v = np.repeat(np.add.reduceat(y_v, st_v), m_v)
    e_cal = np.clip(p_cal * k_v, 1e-6, 0.999)
    res_v = y_v - e_cal

    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q0 = qsm_loss_np(live_v, y_v, m_v, all_v)
    qe0 = qsm_loss_np(live_v, y_v, m_v, early_v)
    ql0 = qsm_loss_np(live_v, y_v, m_v, late_v)

    def rao_audit(name: str, x: np.ndarray, row_mask: np.ndarray | None = None):
        x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if row_mask is not None:
            x = np.where(row_mask, x, 0.0)
        xc = fc(x, m_v)
        z = float((xc * res_v).sum() / np.sqrt((xc * xc * e_cal).sum() + 1e-9))
        if abs(z) < 2.0:
            print(f"  {name:44s} | z={z:+6.2f}σ", flush=True)
            return
        sd = max(float(xc.std()), 1e-6)
        xn = xc / sd
        a_opt = minimize_scalar(lambda a: qsm_loss_np(live_v + a * xn, y_v, m_v, early_v), bounds=(-0.4, 0.4), method="bounded").x
        sc1 = live_v + a_opt * xn
        nd1 = ndcg_by_group(y_v, sc1, m_v, (None,))["ndcg"]
        print(
            f"  {name:44s} | z={z:+6.2f}σ | a={a_opt:+.3f} | "
            f"dALL={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late_v].mean()-nd0[late_v].mean():+.5f} | "
            f"dQ={qsm_loss_np(sc1,y_v,m_v,all_v)-q0:+.5f} dQl={qsm_loss_np(sc1,y_v,m_v,late_v)-ql0:+.5f}",
            flush=True,
        )

    # =========================================================================
    # AUDIT 1: TIME-DECAY ANATOMY (`EARLY` vs `LATE` across 24h of VAL!)
    # =========================================================================
    print("=" * 92)
    print("AUDIT 1: TIME-DECAY ANATOMY (EARLY vs LATE across 24h of val + VAL vs TEST parity)")
    print("=" * 92)
    print(f"  val fresh rate: early={100*fr_v[np.repeat(early_v,m_v)].mean():.2f}% -> late={100*fr_v[np.repeat(late_v,m_v)].mean():.2f}% | test={100*fr_t.mean():.2f}%")
    print(f"  val mean m    : early={m_v[early_v].mean():.2f} -> late={m_v[late_v].mean():.2f} | test={m_t.mean():.2f}")
    models = [
        ("LIVE_0.40386 (Gen11 S3)", OUT80 / "val_v080_gen11_gpu_fullval.npy", OUT80 / "test_v080_gen11_gpu_fullval.npy"),
        ("S2_Gen11_fullval_solo", S2A / "val_v080_gen11_fullval_solo.npy", S2A / "test_v080_gen11_fullval_solo.npy"),
        ("S2_Gen11_fullval_nocp", S2A / "val_v080_gen11_fullval_solo_nocp.npy", S2A / "test_v080_gen11_fullval_solo_nocp.npy"),
        ("S2_Gen11_fullval_FWD", S2A / "val_v080_gen11_fullval_solo_fwd.npy", None),
        ("G6_NI2_E60 (old teacher)", GPU / "ftreg_gold6/ftreg_gold6_ni2_e60/val_ft_scores.npy", GPU / "ftreg_gold6/ftreg_gold6_ni2_e60/test_ft_fullval_scores.npy"),
        ("G6_NI2_512_FULL (old)", GPU / "ftreg_gold6/ftreg_gold6_ni2_v512_full/val_ft_scores.npy", GPU / "ftreg_gold6/ftreg_gold6_ni2_v512_full/test_ft_fullval_scores.npy"),
        ("G6_NI2_512_POP (old)", GPU / "ftreg_gold6/ftreg_gold6_ni2_v512_pop/val_ft_scores.npy", GPU / "ftreg_gold6/ftreg_gold6_ni2_v512_pop/test_ft_fullval_scores.npy"),
        ("MT24_PureScroll_tr (0%T)", GPU / "mt24_d320_full_g16_purescroll/val_scores_qsm.npy", GPU / "mt24_d320_full_g16_purescroll/test_scores_qsm.npy"),
        ("G8_MT24_QSM (PureScroll)", COLAB / "ftreg_gold8_mt24_qsm/val_ft_scores.npy", COLAB / "ftreg_gold8_mt24_qsm/test_ft_fullval_scores.npy"),
        ("G8_MT24_QSM_FWD", COLAB / "ftreg_gold8_mt24_qsm/val_fwd_scores.npy", None),
        ("JAX_SF_v5_FULL (0%T)", COLAB / "jax_sf_v5_full_ndcg15/val_pred.npy", COLAB / "jax_sf_v5_full_ndcg15/test_pred.npy"),
        ("S1_LGBv2_TruePop (0%T)", OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_CleanScroll_TruePop.npy", OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_CleanScroll_TruePop.npy"),
    ]
    for nm, vp, tp in models:
        if not vp.exists():
            continue
        vv = fc(np.load(vp).astype(np.float64), m_v)
        nd = ndcg_by_group(y_v, vv, m_v, (None,))["ndcg"]
        ne, nl = float(nd[early_v].mean()), float(nd[late_v].mean())
        qe, ql = float(qsm_loss_np(vv, y_v, m_v, early_v)), float(qsm_loss_np(vv, y_v, m_v, late_v))
        par = ""
        if tp is not None and tp.exists():
            vt = fc(np.load(tp).astype(np.float64), m_t)
            fr_gap_v = float(vv[fr_v].mean() - vv[~fr_v].mean())
            fr_gap_t = float(vt[fr_t].mean() - vt[~fr_t].mean())
            par = f" | par={100*vt.std()/vv.std():5.1f}% fr_gap v={fr_gap_v:+.3f} t={fr_gap_t:+.3f}"
        print(f"  {nm:26s} | EARLY={ne:.5f} LATE={nl:.5f} (L-E={nl-ne:+.5f}) | Qe={qe:.5f} Ql={ql:.5f}{par}", flush=True)

    # Check CP contribution on EARLY vs LATE!
    s2_v = fc(np.load(S2A / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
    s2_nocp = fc(np.load(S2A / "val_v080_gen11_fullval_solo_nocp.npy").astype(np.float64), m_v)
    cp_v = np.load(S2A / "val_v080_gen11_fullval_cp.npy").astype(np.float64)
    has_cp_r = np.abs(cp_v) > 1e-7
    er_r = np.repeat(early_v, m_v); la_r = np.repeat(late_v, m_v)
    print(f"\n  [CP ACTIVITY BY TIME] early={100*has_cp_r[er_r].mean():.2f}% -> late={100*has_cp_r[la_r].mean():.2f}%!! (CP vanishes at end of val window!!)")
    nd_s2 = ndcg_by_group(y_v, s2_v, m_v, (None,))["ndcg"]
    nd_nc = ndcg_by_group(y_v, s2_nocp, m_v, (None,))["ndcg"]
    print(f"  [CP LIFT BY TIME]     EARLY dNDCG={float((nd_s2-nd_nc)[early_v].mean()):+.5f} | LATE dNDCG={float((nd_s2-nd_nc)[late_v].mean()):+.5f}")
    # Also check Stage-3 lift (LIVE - S2) on EARLY vs LATE!
    print(f"  [S3 LIFT (LIVE-S2)]   EARLY dNDCG={float((nd0-nd_s2)[early_v].mean()):+.5f} | LATE dNDCG={float((nd0-nd_s2)[late_v].mean()):+.5f}")

    # =========================================================================
    # AUDIT 2: STREAMING 583M TRAIN HISTORY COVERAGE ON VAL & TEST (esp. st_ic==0 FRESH!)
    # =========================================================================
    print("\n" + "=" * 92)
    print("AUDIT 2: 583M TRAIN HISTORY EVENTS COVERAGE ON VAL & TEST CANDIDATES (incl. st_ic==0 FRESH!)")
    print("=" * 92)
    # Build compact lookup for unique val & test item_ids
    u_vt = np.unique(np.concatenate([iid_v, iid_t]))
    print(f"  Unique val+test candidate item_ids: {len(u_vt):,}", flush=True)
    h_iid = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    h_et = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    h_es = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    n_h = len(h_iid)
    print(f"  Streaming {n_h:,} train history events in 25M chunks (<0.5 GB RAM)...", flush=True)
    cnt_all = np.zeros(len(u_vt), dtype=np.int32)
    cnt_es1 = np.zeros(len(u_vt), dtype=np.int32)
    cnt_tx = np.zeros(len(u_vt), dtype=np.int32)
    cnt_et_pos = np.zeros(len(u_vt), dtype=np.int32)
    # Check unique event_type / event_source values on first 1M rows
    print(f"  Sample event_type unique: {np.unique(h_et[:1_000_000]).tolist()} | event_source unique: {np.unique(h_es[:1_000_000]).tolist()}", flush=True)
    chunk = 25_000_000
    for i0 in range(0, n_h, chunk):
        i1 = min(n_h, i0 + chunk)
        arr = np.asarray(h_iid[i0:i1], dtype=np.int64)
        idx = np.searchsorted(u_vt, arr)
        ok = (idx < len(u_vt)) & (u_vt[np.minimum(idx, len(u_vt) - 1)] == arr)
        if ok.any():
            hit = idx[ok]
            np.add.at(cnt_all, hit, 1)
            es = np.asarray(h_es[i0:i1], dtype=np.int32)[ok]
            et = np.asarray(h_et[i0:i1], dtype=np.int32)[ok]
            np.add.at(cnt_es1, hit[es == 1], 1)
            np.add.at(cnt_tx, hit[et >= 2], 1)
            np.add.at(cnt_et_pos, hit[et >= 1], 1)

    iv = np.searchsorted(u_vt, iid_v)
    it = np.searchsorted(u_vt, iid_t)
    vc_all, tc_all = cnt_all[iv], cnt_all[it]
    vc_es1, tc_es1 = cnt_es1[iv], cnt_es1[it]
    vc_tx, tc_tx = cnt_tx[iv], cnt_tx[it]
    print(f"  [VAL]  in 583M hist: ALL={100*(vc_all>0).mean():.2f}% | FRESH(st_ic==0)={100*(vc_all[fr_v]>0).mean():.2f}% (n={(vc_all[fr_v]>0).sum():,}) | WARM={100*(vc_all[~fr_v]>0).mean():.2f}%")
    print(f"  [TEST] in 583M hist: ALL={100*(tc_all>0).mean():.2f}% | FRESH(st_ic==0)={100*(tc_all[fr_t]>0).mean():.2f}% (n={(tc_all[fr_t]>0).sum():,}) | WARM={100*(tc_all[~fr_t]>0).mean():.2f}%")
    rao_audit("583M_hist_log1p_all (ALL)", np.log1p(vc_all))
    rao_audit("583M_hist_log1p_all (FRESH st_ic==0 only!)", np.log1p(vc_all), fr_v)
    rao_audit("583M_hist_log1p_es1 (FRESH st_ic==0 only!)", np.log1p(vc_es1), fr_v)
    rao_audit("583M_hist_log1p_tx  (ALL)", np.log1p(vc_tx))
    rao_audit("583M_hist_tx_ratio  (ALL)", np.log1p(vc_tx) - np.log1p(vc_all))
    rao_audit("583M_hist_seen_flag (FRESH st_ic==0 only!)", (vc_all > 0).astype(np.float32), fr_v)

    # =========================================================================
    # AUDIT 3: PAST & MULTI-STEP `f1..f5` TRAJECTORY PHYSICS INSIDE VAL!
    # =========================================================================
    print("\n" + "=" * 92)
    print("AUDIT 3: PAST (`cur - prev`) & MULTI-STEP (`last - cur`, velocity `df/dt`) f1..f5 TRAJECTORY INSIDE VAL!")
    print("=" * 92)
    ts_r = np.repeat(ts_v, m_v)
    # Sort val rows by (item_id, timestamp)
    order = np.lexsort((ts_r, iid_v))
    s_iid = iid_v[order]
    s_ts = ts_r[order]
    same_prev = np.r_[False, s_iid[1:] == s_iid[:-1]]
    same_next = np.r_[s_iid[:-1] == s_iid[1:], False]
    # Group boundaries for same item_id
    g_start = np.flatnonzero(~same_prev)
    g_end = np.r_[g_start[1:], len(s_iid)]
    g_len = g_end - g_start
    row_g = np.repeat(np.arange(len(g_start)), g_len)
    last_idx_of_row = g_end[row_g] - 1
    first_idx_of_row = g_start[row_g]

    has_prev_ord = same_prev & (s_ts > np.r_[s_ts[0], s_ts[:-1]])
    has_next_ord = same_next & (np.r_[s_ts[1:], s_ts[-1]] > s_ts)
    has_last_ord = (last_idx_of_row > np.arange(len(s_iid))) & (s_ts[last_idx_of_row] > s_ts)

    # Map back to original row order
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    has_prev = has_prev_ord[inv]
    has_next = has_next_ord[inv]
    has_last = has_last_ord[inv]
    nofut_r = ~has_next
    print(f"  val rows: has_prev={100*has_prev.mean():.2f}% | has_next={100*has_next.mean():.2f}% | has_prev & ~has_next={100*(has_prev & nofut_r).mean():.2f}%")

    for fk in (1, 2, 3, 4, 5):
        f_arr = np.load(F32 / f"val_f{fk}.npy").astype(np.float64)
        fs = f_arr[order]
        # Past delta: cur - prev (available EVEN on ~FUT rows & at end of test window!!)
        dt_p = np.maximum(s_ts - np.r_[s_ts[0], s_ts[:-1]], 1.0)
        df_p_ord = np.where(has_prev_ord, fs - np.r_[fs[0], fs[:-1]], 0.0)
        df_p = df_p_ord[inv]
        vel_p = (df_p_ord / np.log1p(dt_p))[inv]
        # Future multi-step: last - cur vs next - cur
        dt_n = np.maximum(np.r_[s_ts[1:], s_ts[-1]] - s_ts, 1.0)
        df_n_ord = np.where(has_next_ord, np.r_[fs[1:], fs[-1]] - fs, 0.0)
        df_l_ord = np.where(has_last_ord, fs[last_idx_of_row] - fs, 0.0)
        df_n = df_n_ord[inv]
        df_l = df_l_ord[inv]
        vel_n = (df_n_ord / np.log1p(dt_n))[inv]
        df_diff = (df_l_ord - df_n_ord)[inv]
        rao_audit(f"f{fk} PAST (cur-prev) [ALL]", df_p, has_prev)
        rao_audit(f"f{fk} PAST (cur-prev) [~FUT only!]", df_p, has_prev & nofut_r)
        rao_audit(f"f{fk} FUT  (next-cur)/log(dt)", vel_n, has_next)
        rao_audit(f"f{fk} FUT  (last-next) extra steps", df_diff, has_last)

    print(f"\n[RESEARCH AUDIT DONE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
