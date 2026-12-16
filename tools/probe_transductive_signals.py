"""Probe NEW Untapped In-Split Transductive & Temporal Signals (STRICTLY Residualized on top of v042a!):
  1. Full 14,423-feed val raw list-order check (confirm uniform random!)
  2. f4 temporal jump controlling for f4_self & dt (is df4 a real click/event signal?!)
  3. IN-SPLIT OTHER-USER HISTORIES BEFORE vs AFTER t_self (and LOO total!):
     Does item appearing in OTHER users' histories AFTER t_self (even when has_future_f5 == False!!) predict clicks?!
  4. IN-SPLIT OTHER-FEED CANDIDATE IMPRESSIONS (imp_cnt_before, imp_cnt_after, imp_cnt_total, mean_s1_other_feeds,
     std_s1_other_feeds, mean_f1..f5_other_feeds!) — especially on 46.2% COLD-START st_ic==0 items!!
  5. VAL -> TEST f5 CONTINUITY (for 12.7% overlap items on Day 1 Public LB: does f5_self - f5_prev_val predict clicks?!)
"""
from pathlib import Path
import numpy as np
import polars as pl
from scipy import stats
from scipy.special import expit
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v037 import raw_ens_stats
from tools.f5_future import fit_init
from tools.score_global_choices import splits

DATA = Path("data/competition"); NN = Path("artifacts/nn"); CACHE = Path("artifacts/future_counter/v1")


def main():
    # 1. Full 14,423-feed val raw list-order check
    df_all = pl.scan_parquet(str(DATA / "val/impressions/*.parquet")).select(["target"]).collect()
    t_lists = df_all["target"].to_list()
    pos_rel = np.concatenate([np.linspace(0.0, 1.0, len(t)) for t in t_lists])
    y_raw = np.concatenate([np.asarray(t, dtype=np.float32) for t in t_lists])
    print(f"[1] FULL VAL RAW ORDER (n={len(y_raw):,}): first-half={y_raw[pos_rel<0.5].mean():.5f} vs second-half={y_raw[pos_rel>=0.5].mean():.5f} | corr={np.corrcoef(pos_rel, y_raw)[0,1]:+.5f}", flush=True)

    # Load val arrays & strong baseline probability p0 (v037!)
    mv = np.load(NN / "val/m.npy"); yv = np.load(NN / "val/target.npy")
    hv = np.load(NN / "val/h.npy"); uv = np.load(NN / "val/user_id.npy")
    tsv = np.load(NN / "val/timestamp.npy"); iiv = np.load(NN / "val/item_id.npy")
    eidx_v = np.load(NN / "val/item_id__embedding_idx.npy")
    heidx_v = np.load(NN / "val/history__item_id__embedding_idx.npy")
    htype_v = np.load(NN / "val/history__event_type.npy")
    st_ic_v = np.load(NN / "val/st_ic.npy"); fresh_v = st_ic_v == 0
    has_f5_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    fit_v, tune_v, late_v = splits()

    v023_zv = np.load(CACHE / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz = v023_zv + 0.075 * (M_zv - L_zv); mu_rv, sd_rv = raw_ens_stats("val", mv)
    Xv = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(yv))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xv @ w) - yv * (Xv @ w)), [1, 1, 0], method="BFGS").x
    b1 = np.load("runs/mega-counter-v2/val_b1.npy"); b1 = np.where(has_f5_v, b1 - b1[~has_f5_v].mean(), 0.0)
    logit0 = Xv @ w_cal + 0.95 * b1
    p0 = expit(np.clip(logit0, -20, 20))
    resid = yv.astype(np.float64) - p0  # Exact orthogonal residual over v037!

    def test_signal(name, x, mask=None):
        mk = np.ones(len(yv), bool) if mask is None else mask
        xv = np.nan_to_num(x[mk].astype(np.float64))
        rv = resid[mk]
        if xv.std() < 1e-12:
            print(f"  {name:34s}: constant 0", flush=True); return
        # Residual correlation & t-stat (approximate OLS t-stat for y - p0 on x!)
        xc = xv - xv.mean()
        slope = (xc @ rv) / (xc @ xc)
        se = np.sqrt(np.sum((p0[mk] * (1.0 - p0[mk])) * (xc ** 2))) / (xc @ xc)
        t_st = slope / max(se, 1e-12)
        # Also split into fit+tune vs late!
        r_la = np.repeat(late_v, mv) & mk
        xcl = np.nan_to_num(x[r_la].astype(np.float64)); xcl -= xcl.mean()
        sl_l = (xcl @ resid[r_la]) / max(xcl @ xcl, 1e-12)
        se_l = np.sqrt(np.sum((p0[r_la] * (1.0 - p0[r_la])) * (xcl ** 2))) / max(xcl @ xcl, 1e-12)
        t_la = sl_l / max(se_l, 1e-12)
        print(f"  {name:34s} | cov={(xv!=0).mean():.3f} | t_ALL={t_st:+6.2f}σ  t_LATE={t_la:+6.2f}σ | slope={slope:+.4f}", flush=True)

    # 2. Check f4 jump controlling for f4_self and dt!
    print("\n[2] f4 TEMPORAL JUMP (CONTROLLING FOR f4_self & dt, RESIDUALIZED ON v037!)", flush=True)
    ts_r = np.repeat(tsv, mv)
    f4v = np.load(NN / "val/f4.npy").astype(np.float64)
    df_f4 = pl.DataFrame({"row": np.arange(len(yv), dtype=np.int32), "i": iiv, "ts": ts_r, "f4": f4v}).sort(["i", "ts"])
    df_f4 = df_f4.with_columns([
        (pl.col("i") == pl.col("i").shift(-1)).alias("same"),
        (pl.col("f4").shift(-1) - pl.col("f4")).alias("df4"),
        ((pl.col("ts").shift(-1) - pl.col("ts")) / 3600.0).alias("dt"),
    ]).filter(pl.col("same") & (pl.col("dt") > 0.5))
    rows_4 = df_f4["row"].to_numpy()
    df4_arr = df_f4["df4"].to_numpy(); dt_arr = df_f4["dt"].to_numpy(); f4_s = f4v[rows_4]
    # Regress df4 on [1, dt, log1p(dt), f4_s, f4_s*dt] to isolate PURE unexpected f4 jump!
    Xreg = np.column_stack([np.ones(len(rows_4)), dt_arr, np.log1p(dt_arr), f4_s, f4_s * dt_arr])
    coef, *_ = np.linalg.lstsq(Xreg, df4_arr, rcond=None)
    df4_resid_full = np.zeros(len(yv))
    df4_resid_full[rows_4] = df4_arr - Xreg @ coef
    mk4 = np.zeros(len(yv), bool); mk4[rows_4] = True
    test_signal("unexpected_df4_jump (df4|f4,dt)", df4_resid_full, mk4)
    df4_neg_full = np.zeros(len(yv)); df4_neg_full[rows_4] = (df4_arr < -1e-4).astype(np.float64)
    test_signal("f4_DECREASED (bumped/relisted!)", df4_neg_full, mk4)

    # 3. IN-SPLIT OTHER-USER HISTORIES (BEFORE t_self vs AFTER t_self, LOO!)
    print("\n[3] IN-SPLIT OTHER-USER HISTORIES (BEFORE vs AFTER t_self, LOO, RESIDUALIZED ON v037!)", flush=True)
    hu = np.repeat(uv, hv); hts = np.repeat(tsv, hv)
    ok_h = heidx_v >= 0
    # Compute per-item min_ts, max_ts, count in other users' histories, AND split before/after t_self via searchsorted!
    df_h = pl.DataFrame({"e": heidx_v[ok_h], "u": hu[ok_h], "ts": hts[ok_h], "t": htype_v[ok_h]}).sort(["e", "ts"])
    e_h = df_h["e"].to_numpy(); ts_h = df_h["ts"].to_numpy(); u_h = df_h["u"].to_numpy(); t_h = df_h["t"].to_numpy()
    ue, u_st, u_cnt = np.unique(e_h, return_index=True, return_counts=True)
    e_to_idx = dict(zip(ue.tolist(), range(len(ue))))

    cu = np.repeat(uv, mv)
    h_tot = np.zeros(len(yv), np.float32)
    h_bef = np.zeros(len(yv), np.float32)
    h_aft = np.zeros(len(yv), np.float32)
    h_aft_tx = np.zeros(len(yv), np.float32)
    for row in range(len(yv)):
        ei = int(eidx_v[row])
        k = e_to_idx.get(ei)
        if k is None:
            continue
        s, c = int(u_st[k]), int(u_cnt[k])
        uu = u_h[s : s + c]; tt = ts_h[s : s + c]; tp = t_h[s : s + c]
        oth = uu != cu[row]
        if not oth.any():
            continue
        t0 = ts_r[row]
        h_tot[row] = oth.sum()
        h_bef[row] = (oth & (tt <= t0)).sum()
        aft_m = oth & (tt > t0)
        h_aft[row] = aft_m.sum()
        h_aft_tx[row] = (aft_m & (tp > 1)).sum()

    test_signal("log1p(oth_hist_TOTAL) [ALL]", np.log1p(h_tot))
    test_signal("log1p(oth_hist_BEFORE) [ALL]", np.log1p(h_bef))
    test_signal("log1p(oth_hist_AFTER) [ALL]", np.log1p(h_aft))
    test_signal("log1p(oth_hist_AFTER_TX) [ALL]", np.log1p(h_aft_tx))
    test_signal("log1p(oth_hist_AFTER) [UNOBS f5]", np.log1p(h_aft), ~has_f5_v)
    test_signal("log1p(oth_hist_AFTER) [FRESH]", np.log1p(h_aft), fresh_v)

    # 4. IN-SPLIT OTHER-FEED CANDIDATE IMPRESSIONS (imp_cnt BEFORE vs AFTER t_self + mean s1 of OTHER feeds showing item i!)
    print("\n[4] IN-SPLIT CANDIDATE IMPRESSIONS & OTHER-FEED SCORE (RESIDUALIZED ON v037!)", flush=True)
    df_c = pl.DataFrame({"row": np.arange(len(yv), dtype=np.int32), "i": iiv, "ts": ts_r, "s": bz.astype(np.float64), "m": np.repeat(mv, mv).astype(np.float64)})
    agg_i = df_c.group_by("i").agg([
        pl.len().alias("icnt"),
        pl.col("s").sum().alias("ssum"),
        pl.col("m").sum().alias("msum"),
        pl.col("ts").max().alias("ts_max"),
        pl.col("ts").min().alias("ts_min"),
    ])
    jc = df_c.join(agg_i, on="i", how="left").sort("row")
    icnt = jc["icnt"].to_numpy()
    oth_cnt = np.maximum(icnt - 1, 0).astype(np.float64)
    oth_s_mean = np.where(oth_cnt > 0, (jc["ssum"].to_numpy() - bz) / np.maximum(oth_cnt, 1.0), 0.0)
    # Count impressions strictly BEFORE vs AFTER t_self
    df_cs = df_c.sort(["i", "ts"])
    ii_s = df_cs["i"].to_numpy(); ts_s = df_cs["ts"].to_numpy(); r_s = df_cs["row"].to_numpy()
    ui, ist, ic2 = np.unique(ii_s, return_index=True, return_counts=True)
    imp_bef = np.zeros(len(yv), np.float32); imp_aft = np.zeros(len(yv), np.float32)
    for k in range(len(ui)):
        s, c = int(ist[k]), int(ic2[k])
        if c <= 1:
            continue
        tts = ts_s[s : s + c]; rrs = r_s[s : s + c]
        # Exact counts strictly before and strictly after
        nb = np.searchsorted(tts, tts, side="left")
        na = c - np.searchsorted(tts, tts, side="right")
        imp_bef[rrs] = nb
        imp_aft[rrs] = na

    test_signal("log1p(in_split_imp_TOTAL) [ALL]", np.log1p(oth_cnt))
    test_signal("log1p(in_split_imp_BEFORE) [ALL]", np.log1p(imp_bef))
    test_signal("log1p(in_split_imp_AFTER) [ALL]", np.log1p(imp_aft))
    test_signal("log1p(imp_aft) - log1p(imp_bef)", np.log1p(imp_aft) - np.log1p(imp_bef))
    test_signal("log1p(in_split_imp_TOTAL) [FRESH]", np.log1p(oth_cnt), fresh_v)
    test_signal("oth_feeds_mean_s1 (LOO!) [ALL]", oth_s_mean, oth_cnt > 0)
    test_signal("oth_feeds_mean_s1 (LOO!) [FRESH]", oth_s_mean, (oth_cnt > 0) & fresh_v)
    test_signal("self_s1 - oth_feeds_mean_s1", bz - oth_s_mean, oth_cnt > 0)
    # Alive duration after t_self!
    alive_aft_h = (jc["ts_max"].to_numpy() - ts_r) / 3600.0
    test_signal("log1p(alive_after_hours) [ALL]", np.log1p(np.maximum(alive_aft_h, 0.0)))
    test_signal("log1p(alive_after_hours) [FRESH]", np.log1p(np.maximum(alive_aft_h, 0.0)), fresh_v)
    # Check ratio: oth_hist_AFTER / (imp_aft + 1)!! (CLICK-THROUGH VELOCITY IN THE FUTURE!!)
    test_signal("log((h_aft+0.1)/(imp_aft+1))", np.log((h_aft + 0.1) / (imp_aft + 1.0)))
    test_signal("log((h_tot+0.1)/(oth_cnt+1))", np.log((h_tot + 0.1) / (oth_cnt + 1.0)))


if __name__ == "__main__":
    main()
