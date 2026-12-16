"""Upgraded User-Grouped 5-Fold + Strict Forward (fit+tune -> late) Soft-NDCG ValStack v044!
Fixes ALL 3 limitations of 8-day-old vs-allL-s3-soft / vs-allL-cb-soft:
  1. Uses strict USER-GROUPED 5-fold CV (no repeat-user leakage!) AND strict chronological
     forward validation (fit+tune -> late) on EVERY model before keeping it.
  2. Feeds ALL 310+ rich tabular/intent/covis/u2u/GBDT features from artifacts/intent PLUS:
       - ALL Next-Gen Stage-1 neural models (MR2, DIR1, MR3, DIR2, ..., FT533v2_6L/6M, 6L, 6M)
         as BOTH within-feed z-scores AND raw logits + top-gaps + ensemble disagreement!
       - Graph KNN v4 + Global v4 + Semantic-Twin + ev10 + ResidEB 533k!
       - ZERO Counter-Physics (cleanly keeps Stage-1/1.5 decoupled from Counter-Physics to
         guarantee zero test_pub vs test_priv interaction drift!).
  3. Trains BOTH LightGBM Soft-NDCG (y / IDCG(K), multi-seed) AND CatBoost Soft-NDCG!
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.scoring import load_tree, tree_scores
from avito.seqrank import feed_hash_fold
from avito.train import CATEGORICAL, group_sizes, load_cache
from tools.global_qsm_v2 import build_all_global_features
from tools.make_sub3 import zscore

KEYS = ["feed_id", "item_id"]
NN = Path("artifacts/nn")
PULL = Path("runs/v042/pod_pull")
D44 = Path("/data/avito_v044")


def soft_target(y, sizes):
    st = np.r_[0, np.cumsum(sizes)[:-1]]
    k = np.add.reduceat(y, st).astype(np.int64)
    idcg = np.r_[1.0, np.cumsum(1.0 / np.log2(np.arange(2, int(k.max()) + 2)))]
    return (y / np.repeat(idcg[k], sizes)).astype(np.float64)


def fc(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    return x - np.repeat(np.add.reduceat(x.astype(np.float64), st) / m, m)


def feed_top_gap(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    mx = np.repeat(np.maximum.reduceat(x.astype(np.float64), st), m)
    return np.clip(x.astype(np.float64) - mx, -10.0, 0.0).astype(np.float32)


def load_stage1_extras(split, extra_runs, blocks_idx):
    """Build flat-order DataFrame of Next-Gen Stage-1 neural scores + Global/Graph/Twin/ev10/REB."""
    root = NN / split
    m = np.load(root / "m.npy")
    flat = pl.DataFrame({
        "feed_id": np.repeat(np.load(root / "feed_id.npy"), m).astype(np.int32),
        "item_id": np.load(root / "item_id.npy").astype(np.int32),
    })

    # Core 6L, 6M, FT533v2_6L, FT533v2_6M
    sL = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    ftL = np.mean([np.load(D44 / f"ft533_v2/L{i}/{split}_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    ftM = np.mean([np.load(D44 / f"ft533_v2/M{i}/{split}_scores.npy").astype(np.float64) for i in range(4, 10)], axis=0)
    s_lm = 0.55 * (0.55 * sL + 0.45 * sM) + 0.45 * (0.55 * ftL + 0.45 * ftM)

    # Individual L1..L6 & M4..M9 + FT533v2 summaries + Next-Gen runs
    cols = {}
    for i in range(1, 7):
        v = np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy").astype(np.float64)
        cols[f"z_L{i}"] = zscore(v, m).astype(np.float32)
    for i in range(4, 10):
        v = np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy").astype(np.float64)
        cols[f"z_M{i}"] = zscore(v, m).astype(np.float32)

    cols["raw_sL"] = sL.astype(np.float32)
    cols["raw_sM"] = sM.astype(np.float32)
    cols["raw_ftL"] = ftL.astype(np.float32)
    cols["raw_ftM"] = ftM.astype(np.float32)
    cols["z_sL"] = zscore(sL, m).astype(np.float32)
    cols["z_sM"] = zscore(sM, m).astype(np.float32)
    cols["z_ftL"] = zscore(ftL, m).astype(np.float32)
    cols["z_ftM"] = zscore(ftM, m).astype(np.float32)
    cols["gap_lm"] = feed_top_gap(s_lm, m)
    cols["d_ft_orig"] = (zscore(0.55 * ftL + 0.45 * ftM, m) - zscore(0.55 * sL + 0.45 * sM, m)).astype(np.float32)

    ng_list = []
    for tag, pstr in extra_runs:
        p = Path(pstr)
        if (p / f"{split}_scores_qsm.npy").exists() and "DIR" in tag:
            v = 0.50 * np.load(p / f"{split}_scores.npy").astype(np.float64) + 0.50 * np.load(p / f"{split}_scores_qsm.npy").astype(np.float64)
        else:
            v = np.load(p / f"{split}_scores.npy").astype(np.float64)
        cols[f"raw_{tag}"] = v.astype(np.float32)
        cols[f"z_{tag}"] = zscore(v, m).astype(np.float32)
        cols[f"gap_{tag}"] = feed_top_gap(v, m)
        ng_list.append(v)

    if ng_list:
        ng_mean = np.mean(ng_list, axis=0)
        s_ens = 0.40 * s_lm + 0.60 * ng_mean
        cols["raw_s_ens"] = s_ens.astype(np.float32)
        cols["z_s_ens"] = zscore(s_ens, m).astype(np.float32)
        cols["gap_s_ens"] = feed_top_gap(s_ens, m)
        cols["d_ng_lm"] = (zscore(ng_mean, m) - zscore(s_lm, m)).astype(np.float32)
        if len(ng_list) >= 2:
            cols["ng_std"] = np.std(np.vstack([zscore(v, m) for v in ng_list]), axis=0).astype(np.float32)

    # Zero-drift Stage-2 global/graph/twin/ev10/reb signals (pre-aligned in flat order!)
    # Global v4 (21), Graph KNN v4 (9), ev10 (10), Semantic-Twin (9), ResidEB (7)
    blocks = build_all_global_features()
    idx_b = 0 if split == "val" else 1
    for blk_name in ("v4",):
        mat, names_b = blocks[blk_name][idx_b], blocks[blk_name][2]
        for j, cn in enumerate(names_b):
            cols[cn] = mat[:, j].astype(np.float32)

    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load(f"runs/v042/item_evtype_584m/{split}_evtype.npy").astype(np.float64)
    for k in ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]:
        cols[k] = np.clip(zscore(Ev[:, evn.index(k)], m), -4, 4).astype(np.float32)

    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load(f"runs/v042/semantic_twin/{split}_semantic_twin.npy").astype(np.float64)
    for k in ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]:
        cols[k] = np.clip(zscore(Tv[:, tn.index(k)], m), -4, 4).astype(np.float32)

    K4_r = np.load(f"runs/v042/graph_knn_v4/{split}_graph_knn_v4.npy").astype(np.float64)
    K4_vref = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    for k in ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]:
        sd = float(np.std(K4_vref[:, nk4.index(k)])) + 1e-6
        cols[k] = np.clip(K4_r[:, nk4.index(k)] / sd, -6, 6).astype(np.float32)

    rn = json.loads((PULL / "resid_eb_533k/feature_names.json").read_text())
    Rv = np.load(PULL / f"resid_eb_533k/{split}_resid_eb_533k.npy").astype(np.float64)
    for k in ["reb_twin_pmean", "reb_twin_max_cos", "reb_twin_a8", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]:
        cols[k] = np.clip(zscore(Rv[:, rn.index(k)], m), -4, 4).astype(np.float32)

    # Covis + u2u + cl
    cov_frames = [pl.read_parquet(f"artifacts/covis/{a.format(split=split)}.parquet").drop("row", strict=False)
                  for a in ("{split}", "u2u_{split}", "cl_{split}")]
    df_extra = pl.concat([flat, *cov_frames, pl.DataFrame(cols)], how="horizontal")
    return flat, df_extra


def load_full_matrix(split, extra_runs, threads):
    cache = Path("artifacts/intent")
    manifest = json.loads((cache / "val" / "manifest.json").read_text())
    feats = manifest["features"]
    frame = load_cache(cache / split, [*KEYS, *(["target"] if split == "val" else []), *feats])
    sizes = group_sizes(frame)
    cols = [frame.select(feats).to_numpy().astype(np.float32)]
    names = list(feats)

    for path in [
        "runs/intent-xendcg-large/model.txt",
        "runs/neural-intent-large/model.npz",
        "runs/statistics-xendcg/model.txt",
    ]:
        mdl = load_tree(path)
        cols.append(zscore(tree_scores(mdl, frame, threads).astype(np.float64), sizes).astype(np.float32)[:, None])
        names.append("m_" + Path(path).parent.name.replace("-", "_"))

    flat, df_extra = load_stage1_extras(split, extra_runs, 0 if split == "val" else 1)
    # Deduplicate keys safely if any duplicate (feed_id, item_id) exists in flat
    df_extra_u = df_extra.group_by(KEYS).first()
    joined = frame.select(KEYS).with_columns(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)
    ).join(df_extra_u, on=KEYS, how="left", maintain_order="left").drop(KEYS).fill_nan(None)
    cols.append(joined.to_numpy().astype(np.float32))
    names += joined.columns

    X = np.concatenate(cols, axis=1)
    # Map cache row order -> NN flat order (so output .npy matches val_scores.npy / test_scores.npy!)
    return frame.select(KEYS), flat, X, names, sizes


def map_to_flat(cache_keys, flat_keys, arr):
    df = cache_keys.with_columns(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.Series("val", arr.astype(np.float64))
    ).group_by(KEYS).agg(pl.col("val").mean())
    out = flat_keys.join(df, on=KEYS, how="left", maintain_order="left")["val"].to_numpy()
    assert not np.isnan(out).any(), "NaNs in map_to_flat!"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--extra", nargs="*", default=[
        f"MR2:{D44}/MR2_MegaV2",
        f"DIR1:{D44}/DIR1_DeepInt",
    ])
    ap.add_argument("--lgb-iters", type=int, default=750)
    ap.add_argument("--lgb-seeds", type=int, default=2)
    ap.add_argument("--cb-iters", type=int, default=900)
    ap.add_argument("--cb-depth", type=int, default=6)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    extra_runs = [tuple(x.split(":", 1)) for x in a.extra]
    print(f"Building ValStack v044 with extra Stage-1 runs: {extra_runs}", flush=True)

    vk, vflat, Xv, names, vsizes = load_full_matrix("val", extra_runs, a.threads)
    tk, tflat, Xt, tnames, tsizes = load_full_matrix("test", extra_runs, a.threads)
    assert names == tnames, "Feature mismatch between val and test!"
    print(f"Loaded Xv={Xv.shape}, Xt={Xt.shape} in {time.time()-t0:.1f}s", flush=True)

    # Align targets, user_id, splits from NN flat order onto cache order!
    m_v = np.load(NN / "val/m.npy")
    y_v_flat = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    fit_v, tune_v, late_v = val_splits()
    ll_v = late_v & (m_v > 150)

    # Strict USER-GROUPED 5-fold assignment by feed_id!
    keys_u = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64))
    folds_f = feed_hash_fold(keys_u.astype(np.uint64), 5, seed=42)
    df_meta = pl.DataFrame({
        "feed_id": fid_v.astype(np.int32),
        "fold": folds_f.astype(np.int32),
        "is_ft": (fit_v | tune_v),
        "is_late": late_v,
    })
    df_y = vflat.with_columns(pl.Series("y", y_v_flat.astype(np.int8))).group_by(KEYS).agg(pl.col("y").max())
    vmeta = vk.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).join(df_meta, on="feed_id", how="left").join(df_y, on=KEYS, how="left")
    y_c = vmeta["y"].to_numpy().astype(np.float64)
    rowfold = vmeta["fold"].to_numpy()
    r_ft = vmeta["is_ft"].to_numpy()
    r_la = vmeta["is_late"].to_numpy()
    label = soft_target(y_c, vsizes)
    cats = [c for c in CATEGORICAL if c in names]

    def report_model(tag, oof_c, tst_c, fwd_la_c, t1):
        oof_f = map_to_flat(vk, vflat, oof_c)
        tst_f = map_to_flat(tk, tflat, tst_c)
        fwd_c_full = np.zeros_like(oof_c); fwd_c_full[r_la] = fwd_la_c
        fwd_f = map_to_flat(vk, vflat, fwd_c_full)
        nd = ndcg_by_group(y_v_flat, oof_f, m_v, (None, 1, 5))
        ndf = ndcg_by_group(y_v_flat, fwd_f, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(fc(oof_f, m_v), y_v_flat, m_v, m_v > 0)
        ql = qsm_loss_np(fc(oof_f, m_v), y_v_flat, m_v, late_v)
        qfl = qsm_loss_np(fc(fwd_f, m_v), y_v_flat, m_v, late_v)
        print(
            f"  [{tag:16s}] ({time.time()-t1:4.0f}s) | val={nd['ndcg'].mean():.6f} fit={nd['ndcg'][fit_v].mean():.5f} tune={nd['ndcg'][tune_v].mean():.5f} "
            f"late={nd['ndcg'][late_v].mean():.5f} FWD->L={ndf[late_v].mean():.5f} ll={nd['ndcg'][ll_v].mean():.5f} | @1={nd['ndcg_at_1'].mean():.5f} | "
            f"QSM all={qa:.5f} late={ql:.5f} fwdL={qfl:.5f} | std v/t={oof_f.std():.3f}/{tst_f.std():.3f} ({100*tst_f.std()/oof_f.std():.1f}%)",
            flush=True,
        )
        np.save(a.output / f"val_{tag}.npy", oof_f.astype(np.float32))
        np.save(a.output / f"test_{tag}.npy", tst_f.astype(np.float32))
        np.save(a.output / f"fwd_{tag}.npy", fwd_f.astype(np.float32))
        return oof_f, tst_f, fwd_f

    # 1. LightGBM Soft-NDCG (multi-seed, user-grouped 5-fold + strict forward fit+tune -> late!)
    t1 = time.time()
    oof_lgb = np.zeros(len(y_c), np.float64)
    tst_lgb = np.zeros(len(Xt), np.float64)
    fwd_lgb = np.zeros(int(r_la.sum()), np.float64)
    gain = np.zeros(len(names), np.float64)
    for sd in range(a.lgb_seeds):
        for k in range(5):
            tr = rowfold != k
            params = dict(
                objective="cross_entropy", learning_rate=0.02, num_leaves=31, min_data_in_leaf=400,
                feature_fraction=0.30, bagging_fraction=0.80, bagging_freq=1, lambda_l2=15.0,
                verbosity=-1, num_threads=a.threads, seed=1000 + sd * 100 + k,
            )
            mdl = lgb.train(params, lgb.Dataset(Xv[tr], label=label[tr], feature_name=names, categorical_feature=cats), a.lgb_iters)
            oof_lgb[~tr] += mdl.predict(Xv[~tr], raw_score=True) / a.lgb_seeds
            tst_lgb += mdl.predict(Xt, raw_score=True) / (5.0 * a.lgb_seeds)
            gain += mdl.feature_importance("gain")
        # Strict chronological forward fit+tune -> late!
        params_f = dict(
            objective="cross_entropy", learning_rate=0.02, num_leaves=31, min_data_in_leaf=400,
            feature_fraction=0.30, bagging_fraction=0.80, bagging_freq=1, lambda_l2=15.0,
            verbosity=-1, num_threads=a.threads, seed=2000 + sd * 100,
        )
        mdl_f = lgb.train(params_f, lgb.Dataset(Xv[r_ft], label=label[r_ft], feature_name=names, categorical_feature=cats), a.lgb_iters)
        fwd_lgb += mdl_f.predict(Xv[r_la], raw_score=True) / a.lgb_seeds

    report_model("vs44_lgb_soft", oof_lgb, tst_lgb, fwd_lgb, t1)
    top20 = [(names[i], round(float(gain[i] / gain.sum()), 4)) for i in np.argsort(-gain)[:20]]
    print("  Top-20 LGB gain:", top20, flush=True)

    # 2. CatBoost Soft-NDCG (user-grouped 5-fold + strict forward fit+tune -> late!)
    t2 = time.time()
    oof_cb = np.zeros(len(y_c), np.float64)
    tst_cb = np.zeros(len(Xt), np.float64)
    fwd_cb = np.zeros(int(r_la.sum()), np.float64)
    for k in range(5):
        tr = rowfold != k
        cb = CatBoostClassifier(
            iterations=a.cb_iters, learning_rate=0.025, depth=a.cb_depth, l2_leaf_reg=15.0, rsm=0.35,
            border_count=128, thread_count=a.threads, random_seed=3000 + k, verbose=0,
            bootstrap_type="Bernoulli", subsample=0.80, loss_function="CrossEntropy",
        )
        cb.fit(Xv[tr], label[tr])
        oof_cb[~tr] = cb.predict(Xv[~tr], prediction_type="RawFormulaVal")
        tst_cb += cb.predict(Xt, prediction_type="RawFormulaVal") / 5.0
    cbf = CatBoostClassifier(
        iterations=a.cb_iters, learning_rate=0.025, depth=a.cb_depth, l2_leaf_reg=15.0, rsm=0.35,
        border_count=128, thread_count=a.threads, random_seed=3099, verbose=0,
        bootstrap_type="Bernoulli", subsample=0.80, loss_function="CrossEntropy",
    )
    cbf.fit(Xv[r_ft], label[r_ft])
    fwd_cb = cbf.predict(Xv[r_la], prediction_type="RawFormulaVal")
    report_model("vs44_cb_soft", oof_cb, tst_cb, fwd_cb, t2)

    # Blend 50/50 LGB + CB
    report_model("vs44_blend50", 0.50 * oof_lgb + 0.50 * oof_cb, 0.50 * tst_lgb + 0.50 * tst_cb, 0.50 * fwd_lgb + 0.50 * fwd_cb, t0)
    (a.output / "meta.json").write_text(json.dumps({"features": len(names), "top20_lgb": top20, "extra": a.extra}, indent=2))
    print(f"DONE ValStack v044 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
