"""Fit neighborhood corrections on later randomized-looking train feeds with earlier donors."""

import argparse
import json

import lightgbm as lgb
import numpy as np

from tools.slate_neighbors import OUT, ar, offsets

ARMS = ("pop", "neighbors")


def inputs(split, arm):
    x = np.load(OUT / f"{split}_exact.npy", mmap_mode="r")
    if arm == "pop":
        return x[:, :3].copy()
    return np.column_stack([x, np.load(OUT / f"{split}_transfer.npy", mmap_mode="r")])


def train(arm):
    dest = OUT / arm
    dest.mkdir(exist_ok=True)
    rows, meta, feeds = [np.load(OUT / f"train_{k}.npy") for k in ("rows", "meta_rows", "feeds")]
    cache = "artifacts/future_counter/v1/"
    y = ar("train", "target")[rows]
    if not np.array_equal(y, np.load(cache + "train_y.npy", mmap_mode="r")[meta]):
        raise ValueError("Earlier scorer row alignment mismatch")
    b = np.load(cache + "train_init.npy", mmap_mode="r")[meta]
    m = ar("train", "m")[feeds]
    k = np.add.reduceat(y, offsets(m)[:-1])
    dc = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, m.max() + 2)))]
    weights = np.repeat(1 / dc[k], m)
    params = dict(
        objective="binary",
        num_leaves=15,
        min_data_in_leaf=500,
        learning_rate=0.025,
        lambda_l2=50,
        feature_fraction=1.0,
        verbosity=-1,
        seed=448,
        num_threads=6,
        force_col_wise=True,
    )
    model = lgb.train(params, lgb.Dataset(inputs("train", arm), label=y, init_score=b, weight=weights), 160)
    model.save_model(str(dest / "model.txt"))
    (dest / "fit.json").write_text(
        json.dumps(
            dict(feeds=len(m), rows=len(y), positives=int(y.sum()), donor_gap_days=2, params=params), indent=2
        )
    )


def predict(split, arm):
    dest = OUT / arm
    model = lgb.Booster(model_file=str(dest / "model.txt"))
    x = inputs(split, arm)
    # Freeze depth and scale selection before inspecting the late validation block.
    correction = np.column_stack(
        [model.predict(x, num_iteration=k, raw_score=True, num_threads=6) for k in (40, 160)]
    ).astype(np.float32)
    np.save(dest / f"{split}_features.npy", correction)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fit", "val", "test"])
    p.add_argument("--arm", choices=ARMS, required=True)
    a = p.parse_args()
    if a.stage == "fit":
        train(a.arm)
    else:
        predict(a.stage, a.arm)
