"""Flat per-candidate train statistics for the sequence model (past-only for train, all train for val/test)."""
import json
import numpy as np

meta = json.load(open("artifacts/statistics/metadata.json"))
A = {n: np.load(f"artifacts/statistics/{n}.npy", mmap_mode="r") for n in ("item_count", "item_positive", "user_category_count", "user_category_positive")}
for split in ("val", "test", "train"):
    d = f"artifacts/nn/{split}/"
    m = np.load(d + "m.npy"); ts = np.load(d + "timestamp.npy"); user = np.load(d + "user_id.npy").astype(np.int64)
    item = np.load(d + "item_id.npy").astype(np.int64); cat = np.load(d + "category_id.npy").astype(np.int64)
    stage = np.searchsorted(meta["cutoffs"], ts, side="right") if split == "train" else np.full(len(m), 3)
    stage_r, user_r = np.repeat(stage, m), np.repeat(user, m)
    out = {k: np.zeros(len(item), np.float16) for k in ("st_ic", "st_ip", "st_ucc", "st_ucp")}
    for s in range(1, 4):
        rows = np.flatnonzero(stage_r == s)
        if not len(rows):
            continue
        it = item[rows]; ok = (it > 0) & (it < meta["dimensions"]["item"]); safe = np.where(ok, it, 0)
        out["st_ic"][rows] = np.log1p(np.where(ok, A["item_count"][s][safe], 0))
        out["st_ip"][rows] = np.log1p(np.where(ok, A["item_positive"][s][safe], 0))
        u = user_r[rows]; ok = (u > 0) & (u < meta["dimensions"]["user"]); safe = np.where(ok, u * 54 + cat[rows], 0)
        out["st_ucc"][rows] = np.log1p(np.where(ok, A["user_category_count"][s][safe], 0))
        out["st_ucp"][rows] = np.log1p(np.where(ok, A["user_category_positive"][s][safe], 0))
        print(split, s, len(rows), flush=True)
    for k, v in out.items():
        np.save(d + k + ".npy", v)
    print(split, {k: (float(v.astype(np.float32).mean()), float((v > 0).mean())) for k, v in out.items()}, "stage share", np.bincount(stage, minlength=4) / len(stage), flush=True)
