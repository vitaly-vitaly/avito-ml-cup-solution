"""Second level trained directly on shuffled val feeds: features + train-model scores -> LightGBM (binary)."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.metrics import ranking_metrics
from avito.scoring import load_tree, tree_scores
from avito.seqrank import feed_hash_fold
from avito.submission import validate_submission
from avito.train import CATEGORICAL, group_sizes, load_cache

KEYS = ["feed_id", "item_id"]


def zscore(x, sizes):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    mu = np.repeat(np.add.reduceat(x, starts) / sizes, sizes)
    sd = np.repeat(np.sqrt(np.add.reduceat((x - mu) ** 2, starts) / sizes), sizes) + 1e-9
    return ((x - mu) / sd).astype(np.float32)


def soft_target(y, sizes):
    """y / IDCG(K): Bayes-optimal pointwise target for NDCG with binary relevance (sorting by its expectation maximises expected NDCG)."""
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    k = np.add.reduceat(y, starts).astype(np.int64)
    idcg = np.r_[1.0, np.cumsum(1 / np.log2(np.arange(2, int(k.max()) + 2)))]
    return (y / np.repeat(idcg[k], sizes)).astype(np.float64)


def load(split, cache, aligned, models, npy, threads):
    manifest = json.loads((Path(cache) / "val" / "manifest.json").read_text())
    feats = manifest["features"]
    missing = set(feats) - set(json.loads((Path(cache) / split / "manifest.json").read_text())["features"])
    if missing:
        raise ValueError(f"{split} cache lacks {sorted(missing)[:5]}")
    frame = load_cache(Path(cache) / split, [*KEYS, *(["target"] if split == "val" else []), *feats])
    sizes = group_sizes(frame)
    cols, names = [frame.select(feats).to_numpy()], list(feats)
    for path in models:
        model = load_tree(path)
        cols.append(zscore(tree_scores(model, frame, threads).astype(np.float64), sizes)[:, None])
        names.append("m_" + Path(path).parent.name.replace("-", "_"))
    root = Path("artifacts/nn") / split
    m = np.load(root / "m.npy")
    flat = pl.DataFrame({"feed_id": np.repeat(np.load(root / "feed_id.npy"), m), "item_id": np.load(root / "item_id.npy")})
    extra = [pl.read_parquet(f"artifacts/covis/{a.format(split=split)}.parquet").drop("row", strict=False) for a in aligned]
    for run in npy:  # raw per-candidate scores stored in flat order
        s = np.load(Path(run) / f"{split}_scores.npy").astype(np.float64)
        extra.append(pl.DataFrame({"m_" + Path(run).name: zscore(s, m)}))
    if extra:
        joined = frame.select(KEYS).join(pl.concat([flat, *extra], how="horizontal"), on=KEYS, how="left", maintain_order="left")
        joined = joined.drop(KEYS).fill_nan(None)
        cols.append(joined.to_numpy().astype(np.float32))
        names += joined.columns
    y = frame["target"].to_numpy() if split == "val" else None
    return frame.select(KEYS), np.concatenate(cols, axis=1), names, sizes, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache", default="artifacts/intent")
    p.add_argument("--aligned", nargs="*", default=["{split}", "u2u_{split}"])
    p.add_argument("--models", nargs="*", default=["runs/intent-xendcg-large/model.txt", "runs/neural-intent-large/model.npz",
                                                   "runs/statistics-xendcg/model.txt"])  # fmt: skip
    p.add_argument("--npy", nargs="*", default=[])
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--iterations", type=int, default=700)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--leaves", type=int, default=15)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--min-leaf", type=int, default=200)
    p.add_argument("--ff", type=float, default=0.5)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--test", action="store_true")
    p.add_argument("--objective", default="binary")
    p.add_argument("--engine", default="lightgbm", choices=["lightgbm", "catboost"])
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--soft", action="store_true", help="train on y / IDCG(K): the NDCG-optimal pointwise target (K = positives in the feed)")
    a = p.parse_args()
    if a.soft and a.objective != "binary":
        raise ValueError("--soft needs the pointwise objective (binary -> cross_entropy)")
    a.output.mkdir(parents=True, exist_ok=True)
    keys, X, names, sizes, y = load("val", a.cache, a.aligned, a.models, a.npy, a.threads)
    keep = [i for i, n in enumerate(names) if n not in a.drop]
    X, names = X[:, keep], [names[i] for i in keep]
    cats = [c for c in CATEGORICAL if c in names]
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    fold = feed_hash_fold(keys["feed_id"].to_numpy()[starts], a.folds)
    rowfold = np.repeat(fold, sizes)
    label = soft_target(y, sizes) if a.soft else y
    objective = "cross_entropy" if a.soft and a.objective == "binary" else a.objective
    checkpoints = sorted({a.iterations // 2, a.iterations * 3 // 4, a.iterations})
    oof = {it: np.zeros(len(y)) for it in checkpoints}
    boosters, gain = [], np.zeros(len(names))
    for seed in range(a.seeds):
        for k in range(a.folds):
            tr = rowfold != k
            params = dict(objective=objective, learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf, feature_fraction=a.ff,
                          lambda_l2=10, verbosity=-1, num_threads=a.threads, seed=seed * 100 + k, bagging_fraction=0.8,
                          bagging_freq=1)  # fmt: skip
            if a.engine == "catboost":
                from catboost import CatBoostClassifier

                cb = CatBoostClassifier(iterations=a.iterations, learning_rate=a.lr, depth=a.depth, l2_leaf_reg=10, rsm=a.ff,
                                        border_count=128, thread_count=a.threads, random_seed=seed * 100 + k, verbose=0,
                                        bootstrap_type="Bernoulli", subsample=0.8,
                                        loss_function="CrossEntropy" if a.soft else "Logloss")  # fmt: skip
                cb.fit(X[tr], label[tr])
                for it in checkpoints:
                    oof[it][~tr] += cb.predict(X[~tr], prediction_type="RawFormulaVal", ntree_end=it) / a.seeds
                boosters.append(cb)
                print(f"seed {seed} fold {k}", round(ranking_metrics(y[~tr], cb.predict(X[~tr], prediction_type="RawFormulaVal"), sizes[fold == k])["ndcg"], 5), flush=True)
                continue
            group = None
            if a.objective != "binary":
                group = sizes[fold != k]
                params.update(lambdarank_truncation_level=400, bagging_by_query=True)
            model = lgb.train(params, lgb.Dataset(X[tr], label=label[tr], group=group, feature_name=names, categorical_feature=cats), a.iterations)
            for it in checkpoints:
                oof[it][~tr] += model.predict(X[~tr], num_iteration=it, raw_score=True) / a.seeds
            boosters.append(model)
            model.save_model(str(a.output / f"model-{seed}-{k}.txt"))
            gain += model.feature_importance("gain")
            print(f"seed {seed} fold {k}", round(ranking_metrics(y[~tr], model.predict(X[~tr], raw_score=True), sizes[fold == k])["ndcg"], 5), flush=True)
    report = {"oof": {it: ranking_metrics(y, oof[it], sizes) for it in checkpoints}, "features": len(names), "args": {k: str(v) for k, v in vars(a).items()}}
    if a.engine == "catboost":
        gain = np.sum([b.get_feature_importance() for b in boosters], axis=0)
    order = np.argsort(-gain)
    report["importance"] = [(names[i], round(float(gain[i] / gain.sum()), 4)) for i in order[:40]]
    print(json.dumps(report["oof"], indent=1), flush=True)
    keys.with_columns(target=pl.Series(y), score=pl.Series(oof[a.iterations].astype(np.float32))).write_parquet(a.output / "oof.parquet")
    (a.output / "report.json").write_text(json.dumps(report, indent=1))
    if a.test:
        tkeys, TX, tnames, tsizes, _ = load("test", a.cache, a.aligned, a.models, a.npy, a.threads)
        TX = TX[:, keep]
        if [tnames[i] for i in keep] != names:
            raise ValueError("test features differ")
        if a.engine == "catboost":
            score = np.mean([b.predict(TX, prediction_type="RawFormulaVal") for b in boosters], axis=0)
        else:
            score = np.mean([b.predict(TX, raw_score=True) for b in boosters], axis=0)
        # unique within-feed ordinal scores keep the order and rule out pessimistic ties
        frame = tkeys.with_columns(raw=pl.Series(score)).with_columns(
            score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
        )
        frame.select("feed_id", "item_id", "raw").write_parquet(a.output / "test_raw.parquet")
        sub = frame.select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
        check = validate_submission(sub, Path("data/competition/sample_submission.parquet"))
        sub.write_parquet(a.output / "submission.parquet", compression="zstd")
        print(json.dumps(check), flush=True)


if __name__ == "__main__":
    main()
