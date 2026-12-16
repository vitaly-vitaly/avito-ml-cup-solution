#!/usr/bin/env python3
"""v090 FIRST-PRINCIPLES 0.410+ BREAKTHROUGH FORENSIC AUDIT.

Tests 6 potentially massive (+0.002..+0.008) untested / under-exploited hypotheses:
  1. Dynamic item embeddings INSIDE val & test:
     Do item_id__embedding_idx vectors change within val/test? If so, does Δe = e(t2) - e(t1)
     point toward clicker user_embedding u_cur (leaking clicks even when f5 doesn't jump)?
  2. Exact repeat-user overlap train -> val & train -> test (including train NEGATIVE impressions & clicker taste!).
  3. Exact f1, f2, f3, f4, f5 raw float32 structure, exact f4 -> t_created inversion, and f1/f2/f3 future drift!
  4. True randomized feed count in train USING pos + teacher correlation, AND exact train pos/truncation physics!
  5. Exact same-split OTHER-USER history hits in val & test (PAST vs FUTURE, fresh vs warm, event_type 1..10,
     and how much is ALREADY captured by LIVE vs still uncaptured Rao-Z!).
  6. User embedding & item embedding raw int8 L2 norms, pairwise dot vs cosine, and within-feed embedding geometry!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
REPRO = ROOT / "runs/v090/repro"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import val_splits
from tools.plateau_lib import offsets


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    ts_t = np.load(NN / "test/timestamp.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    uid_t = np.load(NN / "test/user_id.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    ei_t = np.load(NN / "test/item_id__embedding_idx.npy").astype(np.int64)
    stic_v = np.load(NN / "val/st_ic.npy").astype(np.int32)
    stic_t = np.load(NN / "test/st_ic.npy").astype(np.int32)

    co_v = offsets(m_v); st_v = co_v[:-1]
    _, _, late_v = val_splits(str(NN))
    sc_live = np.load(REPRO / "val_v090_repro_g3.npy").astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(sc_live, st_v), m_v)
    ex = np.exp(sc_live - mx)
    p_live = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    pos_f = np.add.reduceat(y_v, st_v)
    yw = y_v / np.repeat(np.maximum(pos_f, 1.0), m_v)
    resid = yw - p_live

    def rao_z(x: np.ndarray, mask_f: np.ndarray | None = None) -> float:
        g = np.add.reduceat(resid * x, st_v)
        if mask_f is not None:
            g = g[mask_f]
        return float(np.sum(g) / max(np.sqrt(np.sum(g * g)), 1e-12))

    # =========================================================================
    # 1. DYNAMIC ITEM EMBEDDINGS INSIDE VAL & TEST?!
    # =========================================================================
    print("=== [1] DYNAMIC ITEM EMBEDDINGS INSIDE VAL & TEST ===", flush=True)
    for sp, iid, ei, ts, m in [("val", iid_v, ei_v, ts_v, m_v), ("test", iid_t, ei_t, ts_t, m_t)]:
        meta = json.load(open(ROOT / f"data/competition/{sp}/item_embeddings/data.meta"))
        E = np.memmap(ROOT / f"data/competition/{sp}/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
        df = pl.DataFrame({"iid": iid, "ei": ei, "ts": np.repeat(ts, m)}).filter(pl.col("ei") >= 0)
        g = df.group_by("iid").agg(pl.col("ei").n_unique().alias("n_ei"), pl.len().alias("n_obs"))
        multi_obs = g.filter(pl.col("n_obs") >= 2)
        multi_ei = g.filter(pl.col("n_ei") >= 2)
        print(f"  [{sp}] emb_table={meta['shape']} | unique_cand_items={g.height:,} | multi_obs={multi_obs.height:,} | multi_distinct_ei={multi_ei.height:,}", flush=True)
        # Also check history embeddings for same item_id!
        hiid = np.load(NN / f"{sp}/history__item_id.npy").astype(np.int64)
        hei = np.load(NN / f"{sp}/history__item_id__embedding_idx.npy").astype(np.int64)
        df_all = pl.concat([
            df.select("iid", "ei"),
            pl.DataFrame({"iid": hiid, "ei": hei}).filter(pl.col("ei") >= 0),
        ])
        ga = df_all.group_by("iid").agg(pl.col("ei").n_unique().alias("n_ei"))
        print(f"  [{sp} cand+hist] unique_items={ga.height:,} | items with >=2 distinct ei={ga.filter(pl.col('n_ei')>=2).height:,}", flush=True)
        if multi_ei.height > 0:
            # Sample 1000 items with >=2 ei and check L2 norm of diff!
            s_ids = set(multi_ei["iid"].head(500).to_list())
            sub = df.filter(pl.col("iid").is_in(list(s_ids))).sort(["iid", "ts"])
            diffs = []
            for _, grp in sub.group_by("iid"):
                e_idxs = grp["ei"].to_numpy()
                if e_idxs[0] != e_idxs[-1]:
                    v1 = E[e_idxs[0]].astype(np.float32); v2 = E[e_idxs[-1]].astype(np.float32)
                    diffs.append(float(np.linalg.norm(v2 - v1)))
            print(f"    sample ||e_last - e_first||: n={len(diffs)}, mean={np.mean(diffs):.2f}, max={np.max(diffs):.2f}", flush=True)

    # =========================================================================
    # 2. TRAIN -> VAL & TRAIN -> TEST REPEAT USER OVERLAP (AND TRAIN CLICKS!)
    # =========================================================================
    print("\n=== [2] REPEAT USER & ITEM OVERLAP (TRAIN -> VAL / TEST) ===", flush=True)
    uid_tr = np.load(NN / "train/user_id.npy").astype(np.int64)
    u_tr_set = set(uid_tr[uid_tr > 0].tolist())
    # Count frequencies of train users
    u_tr_uniq, u_tr_cnt = np.unique(uid_tr[uid_tr > 0], return_counts=True)
    u_cnt_map = dict(zip(u_tr_uniq.tolist(), u_tr_cnt.tolist()))
    for sp, uid in [("val", uid_v), ("test", uid_t)]:
        nz = uid > 0
        in_tr = np.array([u in u_tr_set for u in uid])
        cnts = np.array([u_cnt_map.get(int(u), 0) for u in uid])
        print(
            f"  [{sp}] feeds={len(uid):,} | anon(uid==0)={(~nz).mean()*100:.2f}% | "
            f"uid seen in train={in_tr.mean()*100:.2f}% | >=3 tr feeds={(cnts>=3).mean()*100:.2f}% | >=10 tr feeds={(cnts>=10).mean()*100:.2f}% | mean tr feeds(seen)={cnts[in_tr].mean():.1f}",
            flush=True,
        )

    # =========================================================================
    # 3. EXACT f1..f5 FLOAT32 STRUCTURE & CROSS-FEED CHANGE ON VAL
    # =========================================================================
    print("\n=== [3] EXACT f1..f5 FLOAT32 STRUCTURE & FUTURE CHANGES ON VAL ===", flush=True)
    f_v = {k: np.load(F32 / f"val_f{k}.npy").astype(np.float32) for k in range(1, 6)}
    for k in range(1, 6):
        a = f_v[k]
        u = np.unique(a)
        print(f"  f{k}: n_unique={len(u):,} | min={a.min():.6f} max={a.max():.6f} | top5_vals={[(float(v), int(c)) for v, c in zip(*np.unique(a, return_counts=True)) if c > len(a)*0.01][:5]}", flush=True)

    # Check same-item future changes in f1, f2, f3, f4, f5 on val!
    ts_row_v = np.repeat(ts_v, m_v)
    df_f = pl.DataFrame({
        "row": np.arange(len(iid_v), dtype=np.int32),
        "iid": iid_v, "ts": ts_row_v, "y": y_v,
        "f1": f_v[1], "f2": f_v[2], "f3": f_v[3], "f4": f_v[4], "f5": f_v[5],
    }).sort(["iid", "ts", "row"])
    df_f = df_f.with_columns([
        (pl.col("ts").shift(-1).over("iid") - pl.col("ts")).alias("dt_next"),
        *[(pl.col(f"f{k}").shift(-1).over("iid") - pl.col(f"f{k}")).alias(f"df{k}") for k in range(1, 6)],
    ]).sort("row")
    has_nxt = (df_f["dt_next"].fill_null(-1).to_numpy() > 960)  # >16 min
    for k in range(1, 6):
        dfk = np.nan_to_num(df_f[f"df{k}"].fill_null(0.0).to_numpy())
        nz_rate = float((np.abs(dfk[has_nxt]) > 1e-6).mean())
        auc_k = roc_auc_score(y_v[has_nxt], dfk[has_nxt]) if dfk[has_nxt].std() > 0 else 0.5
        rz_all = rao_z(np.where(has_nxt, dfk, 0.0))
        rz_sgn = rao_z(np.where(has_nxt, np.sign(dfk), 0.0))
        print(f"  same-item dt>16m df{k}: nz={100*nz_rate:5.2f}% | AUC={auc_k:.4f} | RaoZ(df)={rz_all:+.2f} | RaoZ(sign)={rz_sgn:+.2f}", flush=True)

    # Check f4 inversion: for same item at t1 < t2, is df4 / dt constant or what function of (f4, dt)?
    sub4 = df_f.filter((pl.col("dt_next") > 3600) & (pl.col("df4") > 0))
    f4_0 = sub4["f4"].to_numpy()
    df4_0 = sub4["df4"].to_numpy()
    dt_0 = sub4["dt_next"].to_numpy()
    ratio = df4_0 / (dt_0 / 86400.0)
    print(f"  f4 slope df4/day quantiles: {np.quantile(ratio, [0.1, 0.25, 0.5, 0.75, 0.9]).round(5)} | corr(f4, log(df4/day))={np.corrcoef(f4_0, np.log(ratio+1e-9))[0,1]:.4f}", flush=True)

    # =========================================================================
    # 4. SAME-SPLIT OTHER-USER HISTORY EVENTS IN VAL & TEST (PAST vs FUTURE!)
    # =========================================================================
    print("\n=== [4] SAME-SPLIT OTHER-USER HISTORY EVENTS (STRICTLY WITHIN VAL / TEST!) ===", flush=True)
    for sp, iid, m, ts, h, uid, stic in [
        ("val", iid_v, m_v, ts_v, h_v, uid_v, stic_v),
        ("test", iid_t, m_t, ts_t, h_t, uid_t, stic_t),
    ]:
        hiid = np.load(NN / f"{sp}/history__item_id.npy").astype(np.int64)
        het = np.load(NN / f"{sp}/history__event_type.npy").astype(np.int8)
        hes = np.load(NN / f"{sp}/history__event_source.npy").astype(np.int8)
        hts = np.repeat(ts, h)
        huid = np.repeat(uid, h)
        # position in history (0 = most recent!)
        hco = offsets(h)
        hpos = np.arange(len(hiid), dtype=np.int32) - np.repeat(hco[:-1], h)
        hdf = pl.DataFrame({"iid": hiid, "hts": hts, "huid": huid, "het": het, "hpos": hpos})
        # Aggregate per item_id: total events, recent events (hpos<20), min/max hts, count of distinct users
        hagg = hdf.group_by("iid").agg([
            pl.len().alias("h_tot"),
            pl.col("huid").n_unique().alias("h_nu"),
            (pl.col("hpos") < 10).sum().alias("h_rec10"),
            pl.col("hts").max().alias("h_max_ts"),
            pl.col("hts").min().alias("h_min_ts"),
        ])
        cdf = pl.DataFrame({
            "row": np.arange(len(iid), dtype=np.int32),
            "iid": iid, "ts": np.repeat(ts, m), "fr": (stic == 0),
        }).join(hagg, on="iid", how="left").fill_null(0).sort("row")
        in_h = cdf["h_tot"].to_numpy() > 0
        in_h_fut = (cdf["h_tot"].to_numpy() > 0) & (cdf["h_max_ts"].to_numpy() > cdf["ts"].to_numpy())
        fr = cdf["fr"].to_numpy()
        print(
            f"  [{sp:4s}] hist_rows={len(hiid):,} | cand in split-hist: ALL={100*in_h.mean():.2f}% (FUT={100*in_h_fut.mean():.2f}%) | "
            f"FRESH(st_ic==0) in split-hist: ALL={100*in_h[fr].mean():.2f}% (FUT={100*in_h_fut[fr].mean():.2f}%)",
            flush=True,
        )
        if sp == "val":
            htot = np.log1p(cdf["h_tot"].to_numpy().astype(np.float64))
            hrec = np.log1p(cdf["h_rec10"].to_numpy().astype(np.float64))
            hf_ind = in_h_fut.astype(np.float64)
            print(
                f"    VAL CTR: not_in_h={y_v[~in_h].mean():.5f} vs in_h={y_v[in_h].mean():.5f} (in_h_fut={y_v[in_h_fut].mean():.5f}) | "
                f"FRESH CTR: not_in_h={y_v[fr&(~in_h)].mean():.5f} vs in_h={y_v[fr&in_h].mean():.5f}",
                flush=True,
            )
            print(
                f"    RaoZ above LIVE: log1p(h_tot)={rao_z(htot):+.2f} (LATE={rao_z(htot, late_v):+.2f}) | "
                f"log1p(h_rec10)={rao_z(hrec):+.2f} (LATE={rao_z(hrec, late_v):+.2f}) | "
                f"in_h_fut={rao_z(hf_ind):+.2f} | fresh*log1p(h_tot)={rao_z(htot*fr):+.2f}",
                flush=True,
            )

    # =========================================================================
    # 5. TRAIN POS & TRUE RANDOMIZED FEED PHYSICS (100k SAMPLE OF 3.15M TRAIN)
    # =========================================================================
    print("\n=== [5] TRAIN POS, TRUNCATION & TRUE RANDOMIZED FEED COUNT ===", flush=True)
    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    co_tr = offsets(m_tr)
    pos_tr = np.load(NN / "train/pos.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    adv_tr = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")
    t_gen11 = np.load(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy", mmap_mode="r")

    rng = np.random.default_rng(7)
    samp_f = rng.choice(len(m_tr), size=80000, replace=False)
    corrs = []
    advs = []
    y_at_last = []
    y_at_first = []
    gap_after_last_click = []
    max_pos_arr = []
    for fi in samp_f:
        a, b = int(co_tr[fi]), int(co_tr[fi + 1])
        M = b - a
        if M < 15: continue
        p = np.asarray(pos_tr[a:b], dtype=np.float64)
        t = np.asarray(t_gen11[a:b], dtype=np.float64)
        yy = np.asarray(y_tr[a:b], dtype=np.int8)
        # Pearson corr of pos vs teacher
        pc = p - p.mean(); tc = t - t.mean()
        den = np.sqrt((pc * pc).sum() * (tc * tc).sum())
        r = float((pc * tc).sum() / den) if den > 1e-12 else 0.0
        ord_p = np.argsort(p)
        yy_ord = yy[ord_p]
        p_ord = p[ord_p]
        corrs.append(r)
        advs.append(float(adv_tr[fi]))
        y_at_first.append(int(yy_ord[0]))
        y_at_last.append(int(yy_ord[-1]))
        pos_clicks = p_ord[yy_ord > 0]
        if len(pos_clicks) > 0:
            gap_after_last_click.append(float(p_ord[-1] - pos_clicks[-1]))
        max_pos_arr.append(float(p_ord[-1]))

    corrs = np.array(corrs); advs = np.array(advs)
    y_at_first = np.array(y_at_first); y_at_last = np.array(y_at_last)
    gap_after_last_click = np.array(gap_after_last_click)
    print(f"  Sampled {len(corrs):,} train feeds (M>=15):", flush=True)
    print(f"    corr(pos, teacher) quantiles: {np.quantile(corrs, [0.05, 0.25, 0.5, 0.75, 0.90, 0.95]).round(3)}", flush=True)
    for lo, hi in [(-1.0, -0.35), (-0.35, -0.20), (-0.20, -0.10), (-0.10, 0.05), (0.05, 1.0)]:
        mk = (corrs >= lo) & (corrs < hi)
        est_tot = int(mk.mean() * len(m_tr))
        print(
            f"    r(pos,T) in [{lo:+.2f},{hi:+.2f}): {100*mk.mean():5.2f}% (~{est_tot:7,} feeds) | "
            f"mean_adv={advs[mk].mean():.3f} | CTR(pos0)={y_at_first[mk].mean():.4f} | CTR(last)={y_at_last[mk].mean():.4f} | "
            f"frac(last_click_within_2_of_end)={(gap_after_last_click[mk]<=2).mean()*100:.1f}%",
            flush=True,
        )

    # Check val_gen11 vs -pos on production feeds!
    # Wait: how well does -pos ALONE predict clicks on production feeds vs teacher?
    print(f"\n[FORENSIC HUNT DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
