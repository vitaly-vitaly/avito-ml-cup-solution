"""Stage-2 rich listwise, neural-graph diffusion, exact f1/f2 group, multi-model pos_head,
val+test impression u2u, position-debiased train EB, and real-time split feature builder.

Strictly uses ONLY train-only base model scores and unlabeled split features (zero val target leakage!).
Supports both 'val' and 'test' identically.
"""

import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import embedding_table
from avito.train import load_cache
from tools.make_sub3 import zscore

NN = Path("artifacts/nn")
DATA = Path("data/competition")

TRAIN_ONLY_NETS = [
    *[f"runs/seq/pod_sync2/L{i}" for i in range(1, 7)],
    *[f"runs/takeover/2026-11-17/remote4090/M{i}" for i in range(4, 10)],
    "runs/seq/pod_sync2/P6",
    "runs/seq/pod_sync2/P5",
    "runs/seq/pod_sync2/P2m",
    "runs/seq/pod_sync2/Q1",
    "runs/seq/pod_sync2/Q2",
    "runs/seq/pod_sync2/Q3m",
    "runs/seq/pod_sync2/Q4m",
    "runs/seq/pod_sync2/gX3",
    "runs/seq/pod_sync2/gY3",
    "runs/seq/gU",
    "runs/seq/gV",
    "runs/seq/gW",
    "runs/seq/gT",
    "runs/seq/gS",
    "runs/seq/gF",
    "runs/seq/gP",
    "runs/seq/gD",
]

SEQ_MODELS = ["position", "uniform", "full_list", "smooth_ndcg"]
SHORT_MODELS = ["hard", "uniform"]


def raw_columns(split, cols):
    files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
    parts = [pl.read_parquet(f, columns=cols) for f in files]
    df = pl.concat(parts)
    return {c: df[c].explode().to_numpy().astype(np.float32) for c in cols}


def softmax_by_feed(s, m, temp=1.0):
    starts = np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]]
    x = s.astype(np.float64) / temp
    mx = np.repeat(np.maximum.reduceat(x, starts), m)
    e = np.exp(x - mx)
    z = np.repeat(np.add.reduceat(e, starts), m)
    return (e / z).astype(np.float32)


def neural_graph_diffusion(split, s_ens, m, cat):
    n = int(m.sum())
    eidx = np.load(NN / split / "item_id__embedding_idx.npy")
    emb_tbl = embedding_table(DATA / split)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]

    p1 = softmax_by_feed(s_ens, m, temp=1.0)
    p05 = softmax_by_feed(s_ens, m, temp=0.5)
    p2 = softmax_by_feed(s_ens, m, temp=2.0)

    out = np.zeros((n, 16), dtype=np.float32)
    names = [
        "diff_cos_T1", "diff_cos_T05", "diff_cos_T2", "diff_cos_sq_T1",
        "diff_cos_same_cat", "diff_cos_diff_cat",
        "cos_to_top1", "cos_to_top3_max", "cos_to_top5_mean", "cos_to_top10_mean",
        "nn_best_score_06", "nn_best_score_08", "nn_gap_06", "nn_gap_08",
        "nn_prob_sum_07", "nn_prob_sum_085",
    ]

    for f in range(len(m)):
        a, b = int(co[f]), int(co[f + 1])
        mf = b - a
        if mf <= 1:
            continue
        idx = eidx[a:b]
        valid = idx >= 0
        e = np.zeros((mf, 128), dtype=np.float32)
        if valid.any():
            raw = emb_tbl[idx[valid]].astype(np.float32)
            norms = np.linalg.norm(raw, axis=1, keepdims=True)
            e[valid] = raw / np.maximum(norms, 1e-6)
        sim = e @ e.T
        np.fill_diagonal(sim, 0.0)
        sim_pos = np.maximum(sim, 0.0)

        pf1, pf05, pf2 = p1[a:b], p05[a:b], p2[a:b]
        sf = s_ens[a:b].astype(np.float32)
        cf = cat[a:b]
        same_c = (cf[:, None] == cf[None, :]) & (cf[:, None] > 0)
        np.fill_diagonal(same_c, False)

        out[a:b, 0] = sim @ pf1
        out[a:b, 1] = sim @ pf05
        out[a:b, 2] = sim @ pf2
        out[a:b, 3] = (sim_pos * sim_pos) @ pf1
        out[a:b, 4] = (sim * same_c) @ pf1
        out[a:b, 5] = (sim * (~same_c)) @ pf1

        order = np.argsort(-sf)
        top1, top2 = order[0], order[1]
        c_top1 = sim[:, top1].copy()
        c_top1[top1] = sim[top1, top2]
        out[a:b, 6] = c_top1

        k3 = min(3, mf)
        s3 = sim[:, order[:k3]].copy()
        for r in range(k3):
            s3[order[r], r] = -2.0
        out[a:b, 7] = s3.max(axis=1)

        k5 = min(5, mf)
        s5 = sim[:, order[:k5]].copy()
        for r in range(k5):
            s5[order[r], r] = 0.0
        denom5 = np.full(mf, float(k5), dtype=np.float32)
        denom5[order[:k5]] = max(1.0, float(k5 - 1))
        out[a:b, 8] = s5.sum(axis=1) / denom5

        k10 = min(10, mf)
        s10 = sim[:, order[:k10]].copy()
        for r in range(k10):
            s10[order[r], r] = 0.0
        denom10 = np.full(mf, float(k10), dtype=np.float32)
        denom10[order[:k10]] = max(1.0, float(k10 - 1))
        out[a:b, 9] = s10.sum(axis=1) / denom10

        sim_nodiag = sim.copy()
        np.fill_diagonal(sim_nodiag, -2.0)
        m06 = sim_nodiag > 0.60
        m08 = sim_nodiag > 0.80
        sc_mat = np.broadcast_to(sf[None, :], (mf, mf))
        best06 = np.where(m06, sc_mat, -1e9).max(axis=1)
        best06 = np.where(m06.any(axis=1), best06, sf - 3.0)
        best08 = np.where(m08, sc_mat, -1e9).max(axis=1)
        best08 = np.where(m08.any(axis=1), best08, sf - 3.0)

        out[a:b, 10] = best06
        out[a:b, 11] = best08
        out[a:b, 12] = sf - best06
        out[a:b, 13] = sf - best08
        out[a:b, 14] = (sim_nodiag > 0.70).astype(np.float32) @ pf1
        out[a:b, 15] = (sim_nodiag > 0.85).astype(np.float32) @ pf1

    return out, names


def listwise_and_group_features(split, s_ens, s_L, s_M, s_Q, s_seq, s_short, m, cat, raw_f):
    feed = np.repeat(np.arange(len(m), dtype=np.int32), m)
    p1 = softmax_by_feed(s_ens, m, 1.0)
    p05 = softmax_by_feed(s_ens, m, 0.5)
    p2 = softmax_by_feed(s_ens, m, 2.0)
    sig = (1.0 / (1.0 + np.exp(-np.clip(s_ens, -20, 20)))).astype(np.float32)

    df = pl.DataFrame({
        "feed": feed,
        "cat": cat.astype(np.int32),
        "f1": raw_f["f1"],
        "f2": raw_f["f2"],
        "f3": raw_f["f3"],
        "f4": raw_f["f4"],
        "f5": raw_f["f5"],
        "s": s_ens.astype(np.float32),
        "p1": p1,
        "p05": p05,
        "p2": p2,
        "sig": sig,
        "sL": s_L.astype(np.float32),
        "sM": s_M.astype(np.float32),
        "sQ": s_Q.astype(np.float32),
        "sSeq": s_seq.astype(np.float32),
        "sSh": s_short.astype(np.float32),
    })

    df = df.with_columns([
        pl.len().over("feed").cast(pl.Float32).alias("feed_m"),
        pl.col("s").max().over("feed").alias("s_max1"),
        pl.col("s").mean().over("feed").alias("s_mean"),
        pl.col("s").std().over("feed").fill_null(1.0).alias("s_std"),
        pl.col("s").rank(descending=True).over("feed").cast(pl.Float32).alias("s_rank"),
        (-(pl.col("p1") * (pl.col("p1") + 1e-9).log())).sum().over("feed").alias("feed_entropy"),
        pl.col("p1").max().over("feed").alias("feed_p1_max"),
        pl.col("p1").sum().over(["feed", "cat"]).alias("cat_prob_sum"),
        pl.col("p05").sum().over(["feed", "cat"]).alias("cat_p05_sum"),
        pl.col("s").max().over(["feed", "cat"]).alias("cat_s_max"),
        pl.col("s").mean().over(["feed", "cat"]).alias("cat_s_mean"),
        pl.col("s").rank(descending=True).over(["feed", "cat"]).cast(pl.Float32).alias("cat_s_rank"),
        pl.len().over(["feed", "cat"]).cast(pl.Float32).alias("cat_cnt"),
        pl.col("p1").sum().over(["feed", "f2"]).alias("f2g_prob_sum"),
        pl.col("s").max().over(["feed", "f2"]).alias("f2g_s_max"),
        pl.col("s").mean().over(["feed", "f2"]).alias("f2g_s_mean"),
        pl.len().over(["feed", "f2"]).cast(pl.Float32).alias("f2g_cnt"),
        pl.col("p1").sum().over(["feed", "f1"]).alias("f1g_prob_sum"),
        pl.col("s").max().over(["feed", "f1"]).alias("f1g_s_max"),
        pl.len().over(["feed", "f1"]).cast(pl.Float32).alias("f1g_cnt"),
    ])

    df = df.with_columns([
        (pl.col("s") - pl.col("s_max1")).alias("s_gap_max1"),
        ((pl.col("s") - pl.col("s_mean")) / (pl.col("s_std") + 1e-6)).alias("s_zscore"),
        (pl.col("s_rank") / pl.col("feed_m")).alias("s_rank_pct"),
        (pl.col("s_rank").log1p()).alias("s_log_rank"),
        (pl.col("p1") / (pl.col("cat_prob_sum") + 1e-6)).alias("within_cat_prob"),
        (pl.col("s") - pl.col("cat_s_max")).alias("within_cat_gap_max"),
        (pl.col("s") - pl.col("cat_s_mean")).alias("within_cat_diff_mean"),
        (pl.col("cat_s_max") - pl.col("s_max1")).alias("cat_max_gap_feed_max"),
        (pl.col("cat_s_rank") / pl.col("cat_cnt")).alias("within_cat_rank_pct"),
        (pl.col("cat_cnt") / pl.col("feed_m")).alias("cat_share_in_feed"),
        (pl.col("p1") / (pl.col("f2g_prob_sum") + 1e-6)).alias("within_f2g_prob"),
        (pl.col("s") - pl.col("f2g_s_max")).alias("within_f2g_gap_max"),
        (pl.col("f2g_cnt") / pl.col("feed_m")).alias("f2g_share"),
        (pl.col("s") - pl.col("f1g_s_max")).alias("within_f1g_gap_max"),
        (pl.col("sM") - pl.col("sL")).alias("diff_M_L"),
        (pl.col("sQ") - pl.col("sL")).alias("diff_Q_L"),
        (pl.col("sL") - pl.col("sSeq")).alias("diff_L_Seq"),
        (pl.col("sL") - pl.col("sSh")).alias("diff_L_Short"),
        (pl.col("f5") == 0.0).cast(pl.Float32).alias("f5_is_zero"),
        ((pl.col("f5") - 1.0 / 62.0).abs() < 1e-6).cast(pl.Float32).alias("f5_is_cold"),
        ((pl.col("f5") - 61.0 / 62.0).abs() < 1e-6).cast(pl.Float32).alias("f5_is_cap"),
    ])

    keep_cols = [
        "s", "p1", "p05", "p2", "sig", "s_max1", "s_mean", "s_std", "s_gap_max1", "s_zscore",
        "s_rank_pct", "s_log_rank", "feed_entropy", "feed_p1_max",
        "cat_prob_sum", "cat_p05_sum", "cat_s_max", "cat_s_mean", "cat_max_gap_feed_max",
        "within_cat_prob", "within_cat_gap_max", "within_cat_diff_mean", "within_cat_rank_pct", "cat_share_in_feed",
        "f2g_prob_sum", "f2g_s_max", "within_f2g_prob", "within_f2g_gap_max", "f2g_share",
        "f1g_prob_sum", "within_f1g_gap_max",
        "diff_M_L", "diff_Q_L", "diff_L_Seq", "diff_L_Short",
        "f5_is_zero", "f5_is_cold", "f5_is_cap",
        "f1", "f2", "f3", "f4", "f5",
    ]
    return df.select(keep_cols).to_numpy().astype(np.float32), keep_cols


def realtime_split_features(split, m):
    n_feeds = float(len(m))
    scale = 10000.0 / n_feeds

    ts = np.load(NN / split / "timestamp.npy").astype(np.int64)
    uid = np.load(NN / split / "user_id.npy")
    iid = np.load(NN / split / "item_id.npy")
    h = np.load(NN / split / "h.npy")
    hiid = np.load(NN / split / "history__item_id.npy")
    htype = np.load(NN / split / "history__event_type.npy")

    c_feed = np.repeat(np.arange(len(m), dtype=np.int32), m)
    c_ts = ts[c_feed]
    c_uid = uid[c_feed]

    df_c = pl.DataFrame({"row": np.arange(len(iid), dtype=np.int32), "item_id": iid, "c_feed": c_feed, "c_ts": c_ts, "c_uid": c_uid})
    imp_cnt = df_c.group_by("item_id").agg(pl.len().alias("imp_tot"))
    df_c = df_c.join(imp_cnt, on="item_id", how="left")
    other_imp = np.maximum(df_c["imp_tot"].to_numpy() - 1, 0).astype(np.float32) * scale

    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    h_feed = np.repeat(np.arange(len(h), dtype=np.int32), h)
    h_uid = uid[h_feed]
    h_pos = (np.arange(len(hiid), dtype=np.int64) - np.repeat(ho[:-1], h)).astype(np.int32)

    df_h = pl.DataFrame({
        "item_id": hiid, "h_feed": h_feed, "h_uid": h_uid, "h_pos": h_pos, "htype": htype
    }).filter(pl.col("item_id") > 0)

    h_agg = df_h.group_by("item_id").agg([
        pl.len().alias("h_tot"),
        pl.col("h_feed").n_unique().alias("h_feeds"),
        (pl.col("h_pos") < 10).sum().alias("h_rec10"),
        (pl.col("h_pos") < 32).sum().alias("h_rec32"),
        (pl.col("htype") > 1).sum().alias("h_tx"),
    ])
    h_own = df_h.filter(pl.col("h_uid") > 0).group_by(["item_id", "h_uid"]).agg([
        pl.len().alias("own_tot"),
        pl.col("h_feed").n_unique().alias("own_feeds"),
        (pl.col("h_pos") < 10).sum().alias("own_rec10"),
        (pl.col("h_pos") < 32).sum().alias("own_rec32"),
        (pl.col("htype") > 1).sum().alias("own_tx"),
    ]).rename({"h_uid": "c_uid"})

    j = df_c.select(["row", "item_id", "c_uid"]).join(h_agg, on="item_id", how="left").join(h_own, on=["item_id", "c_uid"], how="left").fill_null(0).sort("row")
    rt_h_tot = np.log1p(np.maximum(j["h_tot"].to_numpy() - j["own_tot"].to_numpy(), 0) * scale).astype(np.float32)
    rt_h_feeds = np.log1p(np.maximum(j["h_feeds"].to_numpy() - j["own_feeds"].to_numpy(), 0) * scale).astype(np.float32)
    rt_h_rec10 = np.log1p(np.maximum(j["h_rec10"].to_numpy() - j["own_rec10"].to_numpy(), 0) * scale).astype(np.float32)
    rt_h_rec32 = np.log1p(np.maximum(j["h_rec32"].to_numpy() - j["own_rec32"].to_numpy(), 0) * scale).astype(np.float32)
    rt_h_tx = np.log1p(np.maximum(j["h_tx"].to_numpy() - j["own_tx"].to_numpy(), 0) * scale).astype(np.float32)
    rt_imp_log = np.log1p(other_imp).astype(np.float32)

    rt_h_z = zscore(rt_h_feeds, m).astype(np.float32)
    rt_imp_z = zscore(rt_imp_log, m).astype(np.float32)

    out = np.column_stack([rt_imp_log, rt_imp_z, rt_h_tot, rt_h_feeds, rt_h_z, rt_h_rec10, rt_h_rec32, rt_h_tx])
    names = ["rt_imp_log", "rt_imp_z", "rt_h_tot", "rt_h_feeds", "rt_h_z", "rt_h_rec10", "rt_h_rec32", "rt_h_tx"]
    return out, names


def valtest_imp_u2u_features(split, m):
    """Unlabeled impression-level user-to-user collaborative features across val+test (symmetric, excludes same user & val users from test)."""
    def norm(x):
        x = x.astype(np.float32)
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)

    u_val = norm(np.load(NN / "val/user_embedding.npy"))
    u_test = norm(np.load(NN / "test/user_embedding.npy"))
    u_all = np.vstack([u_val, u_test])
    mv, mt = np.load(NN / "val/m.npy"), np.load(NN / "test/m.npy")
    uid_v, uid_t = np.load(NN / "val/user_id.npy"), np.load(NN / "test/user_id.npy")
    val_users_list = np.unique(uid_v[uid_v > 0]).tolist()

    df_vi = pl.DataFrame({
        "urow": np.repeat(np.arange(len(mv), dtype=np.int32), mv),
        "uid": np.repeat(uid_v, mv),
        "item_id": np.load(NN / "val/item_id.npy"),
    })
    df_ti = pl.DataFrame({
        "urow": np.repeat(np.arange(len(mt), dtype=np.int32) + len(mv), mt),
        "uid": np.repeat(uid_t, mt),
        "item_id": np.load(NN / "test/item_id.npy"),
    })
    if split == "val":
        df_ti_use = df_ti.filter(~pl.col("uid").is_in(val_users_list))
        cand = df_vi.with_row_index("row")
    else:
        df_ti_use = df_ti
        cand = df_ti.with_row_index("row")

    pool_imps = pl.concat([df_vi, df_ti_use])
    j = cand.join(pool_imps.rename({"urow": "orow", "uid": "ouid"}), on="item_id", how="inner")
    j = j.filter((pl.col("urow") != pl.col("orow")) & ((pl.col("uid") == 0) | (pl.col("uid") != pl.col("ouid"))))
    q = j["urow"].to_numpy()
    o = j["orow"].to_numpy()
    sim = np.empty(len(j), dtype=np.float32)
    for a in range(0, len(j), 2_000_000):
        sim[a : a + 2_000_000] = np.einsum("ij,ij->i", u_all[q[a : a + 2_000_000]], u_all[o[a : a + 2_000_000]])
    w8 = np.exp((sim - 1.0) * 8.0)
    w16 = np.exp((sim - 1.0) * 16.0)
    j = j.with_columns([pl.Series("sim", sim), pl.Series("w8", w8), pl.Series("w16", w16)])
    agg = j.group_by("row").agg([
        pl.len().cast(pl.Float32).alias("u2i_vt_cnt"),
        pl.col("sim").max().alias("u2i_vt_maxsim"),
        pl.col("w8").sum().alias("u2i_vt_w8"),
        pl.col("w16").sum().alias("u2i_vt_w16"),
    ])
    out_df = cand.select("row").join(agg, on="row", how="left").sort("row").drop("row")
    arr = out_df.to_numpy().astype(np.float32)
    w8_log = np.log1p(np.nan_to_num(arr[:, 2], nan=0.0))
    w8_z = zscore(w8_log, m).astype(np.float32)
    return np.column_stack([arr, w8_log, w8_z]), ["u2i_vt_cnt", "u2i_vt_maxsim", "u2i_vt_w8", "u2i_vt_w16", "u2i_vt_w8_log", "u2i_vt_w8_z"]


def train_eb_features(split, m):
    p = Path(f"runs/train-eb-stats-v1/{split}_eb.npz")
    if not p.exists():
        return np.zeros((int(m.sum()), 0), dtype=np.float32), []
    z = np.load(p)
    cnt, pos, exp = z["cnt"], z["pos"], z["exp"]
    cnt5, pos5, exp5 = z["cnt5"], z["pos5"], z["exp5"]
    eb_all = np.where(cnt > 0, np.log((pos + 1.0) / (exp + 1.0)), 0.0).astype(np.float32)
    eb_5d = np.where(cnt5 > 0, np.log((pos5 + 0.5) / (exp5 + 0.5)), 0.0).astype(np.float32)
    ratio_all = np.where(cnt > 0, (pos + 0.2) / (exp + 0.2), 1.0).astype(np.float32)
    log_c5 = np.log1p(cnt5).astype(np.float32)
    return np.column_stack([eb_all, eb_5d, ratio_all, log_c5]), ["teb_all", "teb_5d", "teb_ratio", "teb_logc5"]


def build_stage2_matrix(split, top_intent_cols=None, pos_heads_dir="runs/pos-heads-v1"):
    t0 = time.time()
    m = np.load(NN / split / "m.npy")
    cat = np.load(NN / split / "category_id.npy")

    raw_nets = {}
    z_nets = {}
    for run in TRAIN_ONLY_NETS:
        name = Path(run).name
        arr = np.load(Path(run) / f"{split}_scores.npy").astype(np.float64)
        raw_nets[name] = arr
        z_nets[name] = zscore(arr, m)

    L_raw = np.mean([raw_nets[f"L{i}"] for i in range(1, 7)], axis=0)
    M_raw = np.mean([raw_nets[f"M{i}"] for i in range(4, 10)], axis=0)
    Q_raw = np.mean([raw_nets[k] for k in ("Q1", "Q2", "Q3m", "Q4m")], axis=0)
    L_z = np.mean([z_nets[f"L{i}"] for i in range(1, 7)], axis=0)
    M_z = np.mean([z_nets[f"M{i}"] for i in range(4, 10)], axis=0)
    Q_z = np.mean([z_nets[k] for k in ("Q1", "Q2", "Q3m", "Q4m")], axis=0)
    old_z = np.mean([z_nets[k] for k in ("P6", "P5", "P2m", "gX3", "gY3", "gU", "gV")], axis=0)

    L_std = np.std(np.column_stack([z_nets[f"L{i}"] for i in range(1, 7)]), axis=1).astype(np.float32)
    M_std = np.std(np.column_stack([z_nets[f"M{i}"] for i in range(4, 10)]), axis=1).astype(np.float32)
    LM_std = np.std(np.column_stack([z_nets[f"L{i}"] for i in range(1, 7)] + [z_nets[f"M{i}"] for i in range(4, 10)]), axis=1).astype(np.float32)

    s_ens = (0.55 * L_raw + 0.35 * M_raw + 0.10 * Q_raw)
    s_ens_z = (0.55 * L_z + 0.35 * M_z + 0.10 * Q_z)

    seq_z = {k: zscore(np.load(f"runs/semantic-sequence-v1/{split}_{k}.npy"), m) for k in SEQ_MODELS}
    seq_ens = 0.5 * seq_z["position"] + (seq_z["uniform"] + seq_z["full_list"] + seq_z["smooth_ndcg"]) / 6.0
    sh_z = {k: zscore(np.load(f"runs/shortlist-choice-v1/{split}_{k}.npy"), m) for k in SHORT_MODELS}

    model_cols, model_names = [], []
    for k in [f"L{i}" for i in range(1, 7)] + [f"M{i}" for i in range(4, 10)] + ["P6", "P5", "P2m", "Q1", "Q2", "Q3m", "Q4m", "gX3", "gY3", "gU", "gV", "gW", "gT", "gS", "gF", "gP", "gD"]:
        model_cols.append(z_nets[k].astype(np.float32))
        model_names.append(f"mz_{k}")
    for k, arr in [("L_raw", L_raw), ("M_raw", M_raw), ("Q_raw", Q_raw), ("L_z", L_z), ("M_z", M_z), ("Q_z", Q_z), ("old_z", old_z), ("L_std", L_std), ("M_std", M_std), ("LM_std", LM_std), ("seq_ens", seq_ens)]:
        model_cols.append(arr.astype(np.float32))
        model_names.append(f"mg_{k}")
    for k, arr in seq_z.items():
        model_cols.append(arr.astype(np.float32))
        model_names.append(f"mseq_{k}")
    for k, arr in sh_z.items():
        model_cols.append(arr.astype(np.float32))
        model_names.append(f"msh_{k}")

    # Multi-model pos_head features (L1..L6 and M4..M9 averaged!)
    if pos_heads_dir is not None and (Path(pos_heads_dir) / f"L_{split}_z.npy").exists():
        pdir = Path(pos_heads_dir)
        lz = np.load(pdir / f"L_{split}_z.npy")
        lr = np.load(pdir / f"L_{split}_raw.npy")
        mz = np.load(pdir / f"M_{split}_z.npy")
        mr = np.load(pdir / f"M_{split}_raw.npy")
        for j, nm in enumerate(("rel", "last3", "first3", "pair")):
            model_cols.extend([lz[:, j], mz[:, j], lr[:, j], mr[:, j]])
            model_names.extend([f"phL_z_{nm}", f"phM_z_{nm}", f"phL_r_{nm}", f"phM_r_{nm}"])
        model_cols.extend([(L_z - lz[:, 1]).astype(np.float32), (M_z - mz[:, 1]).astype(np.float32), (L_z - lz[:, 2]).astype(np.float32), (M_z - mz[:, 2]).astype(np.float32)])
        model_names.extend(["ph_L_m_last3", "ph_M_m_last3", "ph_L_m_first3", "ph_M_m_first3"])

    X_models = np.column_stack(model_cols).astype(np.float32)

    raw_f = raw_columns(split, ["f1", "f2", "f3", "f4", "f5"])
    X_list, list_names = listwise_and_group_features(split, s_ens, L_z, M_z, Q_z, seq_ens, sh_z["uniform"], m, cat, raw_f)
    X_diff, diff_names = neural_graph_diffusion(split, s_ens, m, cat)
    X_rt, rt_names = realtime_split_features(split, m)
    X_u2i, u2i_names = valtest_imp_u2u_features(split, m)
    X_teb, teb_names = train_eb_features(split, m)

    flat = pl.DataFrame({
        "feed_id": np.repeat(np.load(NN / split / "feed_id.npy"), m).astype(np.int32),
        "item_id": np.load(NN / split / "item_id.npy").astype(np.int32),
    })
    manifest = json.loads(Path("artifacts/intent/val/manifest.json").read_text())
    all_intent = manifest["features"]
    if top_intent_cols is None:
        top_intent_cols = [
            c for c in all_intent
            if not c.startswith("intent_source_") and not c.startswith("history_event_") and not c.startswith("category_event_")
        ]
    frame = load_cache(Path("artifacts/intent") / split, ["feed_id", "item_id", *top_intent_cols])
    frame = frame.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32))
    frame_u = frame.unique(subset=["feed_id", "item_id"], keep="first")
    aligned_int = flat.join(frame_u, on=["feed_id", "item_id"], how="left", maintain_order="left").drop(["feed_id", "item_id"]).fill_nan(None)
    X_int = aligned_int.to_numpy().astype(np.float32)
    int_names = [f"int_{c}" for c in aligned_int.columns]

    cov_dfs = [
        pl.read_parquet(f"artifacts/covis/{split}.parquet").drop("row", strict=False),
        pl.read_parquet(f"artifacts/covis/u2u_{split}.parquet").drop("row", strict=False),
    ]
    cov_cat = pl.concat(cov_dfs, how="horizontal").fill_nan(None)
    X_cov = cov_cat.to_numpy().astype(np.float32)
    cov_names = list(cov_cat.columns)

    X_aud = np.load(f"runs/item-audience-v1/{split}_features.npy").astype(np.float32)
    aud_names = [f"aud_{i}" for i in range(X_aud.shape[1])]
    X_sf = np.load(f"runs/session-factors-v1/{split}_features.npy").astype(np.float32)
    sf_names = [f"sf_{i}" for i in range(X_sf.shape[1])]

    X = np.hstack([X_models, X_list, X_diff, X_rt, X_u2i, X_teb, X_int, X_cov, X_aud, X_sf])
    names = model_names + list_names + diff_names + rt_names + u2i_names + teb_names + int_names + cov_names + aud_names + sf_names
    print(f"[{split}] Stage-2 matrix built: {X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X, names, s_ens, s_ens_z, m
