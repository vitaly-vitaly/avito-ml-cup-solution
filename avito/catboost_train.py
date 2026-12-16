"""GPU CatBoost YetiRank with reusable quantized pools and official NDCG."""

import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from avito.data import sample_mask
from avito.metrics import ranking_metrics
from avito.train import CATEGORICAL, group_sizes, load_cache


def make_pool(frame, features, cats, threads):
    data = frame.select(features).with_columns([pl.col(c).cast(pl.Int32) for c in cats])
    return Pool(
        data,
        label=frame["target"].to_numpy(),
        group_id=frame["feed_id"].to_numpy(),
        cat_features=cats,
        thread_count=threads,
    )


def prepare_pools(train_cache, val_cache, output, threads=16, borders=64):
    trmeta = json.loads((train_cache / "manifest.json").read_text())
    vameta = json.loads((val_cache / "manifest.json").read_text())
    if (
        trmeta["config"]["split"] != "train"
        or vameta["config"]["split"] != "val"
        or vameta["config"]["fraction"] != 1.0
    ):
        raise ValueError("Use sampled train and the full official val")
    features = trmeta["features"]
    cats = [c for c in CATEGORICAL if c in features]
    fingerprint = hashlib.sha256(
        json.dumps([trmeta["fingerprint"], vameta["fingerprint"], features, cats, borders]).encode()
    ).hexdigest()
    metadata_path = output / "pools.json"
    if metadata_path.exists():
        info = json.loads(metadata_path.read_text())
        if info["fingerprint"] != fingerprint:
            raise ValueError("Quantized pool cache mismatch")
        return info
    output.mkdir(parents=True, exist_ok=True)
    tr = load_cache(train_cache, ["feed_id", "target", *features])
    sizes = group_sizes(tr)
    pool = make_pool(tr, features, cats, threads)
    del tr
    gc.collect()
    print(f"Quantizing {pool.num_row():,} training candidates", flush=True)
    pool.quantize(border_count=borders, random_seed=666)
    pool.save(str(output / "train.pool"))
    pool.save_quantization_borders(str(output / "borders.tsv"))
    train_rows = pool.num_row()
    del pool
    gc.collect()
    va = load_cache(val_cache, ["feed_id", "target", *features])
    pool = make_pool(va, features, cats, threads)
    del va
    gc.collect()
    pool.quantize(input_borders=str(output / "borders.tsv"))
    pool.save(str(output / "val.pool"))
    info = {
        "fingerprint": fingerprint,
        "features": features,
        "categorical_features": cats,
        "train_rows": train_rows,
        "train_feeds": len(sizes),
        "val_rows": pool.num_row(),
        "borders": borders,
        "cache_fingerprints": {"train": trmeta["fingerprint"], "val": vameta["fingerprint"]},
    }
    metadata_path.write_text(json.dumps(info, indent=2) + "\n")
    return info


def train(
    train_cache,
    val_cache,
    pools,
    output,
    task_type="GPU",
    iterations=2000,
    depth=7,
    learning_rate=0.15,
    threads=16,
    seed=666,
    loss="YetiRank",
    train_fraction=1.0,
    resume_snapshot=None,
    stop_after_restore=False,
):
    if stop_after_restore and resume_snapshot is None:
        raise ValueError("Stopping after restoration requires a saved snapshot")
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    info = prepare_pools(train_cache, val_cache, pools, threads=threads)
    output.mkdir(parents=True)
    if resume_snapshot:
        shutil.copyfile(resume_snapshot, output / "snapshot.cbs")
    tr = Pool("quantized://" + str((pools / "train.pool").resolve()), thread_count=threads)
    actual_feeds = info["train_feeds"]
    if train_fraction < 1:
        ids = tr.get_group_id_hash()
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(ids)])
        keep = sample_mask(ids[starts], train_fraction, seed)
        tr = tr.slice(np.flatnonzero(np.repeat(keep, sizes)).tolist())
        actual_feeds = int(keep.sum())
        print(f"CPU pilot subset: {actual_feeds:,} complete feeds, {tr.num_row():,} candidates", flush=True)
    va = Pool("quantized://" + str((pools / "val.pool").resolve()), thread_count=threads)
    params = dict(
        loss_function=loss,
        eval_metric="NDCG:type=Base",
        task_type=task_type,
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=7.0,
        random_seed=seed,
        boosting_type="Plain",
        max_ctr_complexity=1,
        nan_mode="Min",
        border_count=info["borders"],
        thread_count=threads,
        train_dir=str(output / "catboost_info"),
        save_snapshot=True,
        snapshot_file=str((output / "snapshot.cbs").resolve()),
    )
    if task_type == "GPU":
        params.update(devices="0", gpu_ram_part=0.85)
    model = CatBoostRanker(**params)

    class StopAfterRestore:
        def after_iteration(self, info):
            return False

    model.fit(
        tr,
        eval_set=va,
        use_best_model=True,
        early_stopping_rounds=100,
        verbose=50,
        callbacks=[StopAfterRestore()] if stop_after_restore else None,
    )
    model.save_model(str(output / "model.cbm"))
    # Quantized categorical pools can fail in CatBoost's Python prediction API.
    # Score raw columns with the trained model's own borders instead.
    frame = load_cache(val_cache, ["feed_id", "item_id", "timestamp", "target", *info["features"]])
    raw_val = make_pool(frame, info["features"], info["categorical_features"], threads)
    scores = model.predict(raw_val, thread_count=threads).astype(np.float32)
    sizes = group_sizes(frame)
    metrics = ranking_metrics(frame["target"].to_numpy(), scores, sizes)
    frame.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", scores)
    ).write_parquet(output / "val_predictions.parquet")
    report = {
        "kind": "catboost",
        "features": info["features"],
        "categorical_features": info["categorical_features"],
        "params": params,
        "metrics": metrics,
        "best_iteration": model.tree_count_,
        "train_feeds": actual_feeds,
        "train_candidates": tr.num_row(),
        "train_fraction_of_cache": train_fraction,
        "val_feeds": len(sizes),
        "val_candidates": len(frame),
        "cache_fingerprints": info["cache_fingerprints"],
        "seconds": time.monotonic() - started,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "recovered_snapshot": str(resume_snapshot) if resume_snapshot else None,
    }
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"metrics": metrics, "trees": model.tree_count_, "seconds": report["seconds"]}, indent=2),
        flush=True,
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", type=Path, default=Path("artifacts/with_stats/train"))
    p.add_argument("--val-cache", type=Path, default=Path("artifacts/with_stats/val"))
    p.add_argument("--pools", type=Path, default=Path("artifacts/catboost_pools"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task-type", choices=["CPU", "GPU"], default="GPU")
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--depth", type=int, default=7)
    p.add_argument("--learning-rate", type=float, default=0.15)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--resume-snapshot", type=Path)
    p.add_argument("--stop-after-restore", action="store_true")
    p.add_argument("--seed", type=int, default=666)
    p.add_argument("--loss", choices=["YetiRank", "QuerySoftMax", "QueryRMSE"], default="YetiRank")
    p.add_argument("--train-fraction", type=float, default=1.0)
    train(**vars(p.parse_args()))
