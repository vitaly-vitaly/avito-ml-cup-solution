"""Exact-item collaborative features: similarity of the current user to users who touched this item."""

import sys
import time

import numpy as np
import polars as pl

D = "data/competition/"
R = "artifacts/nn/"
CAP = 300


def norm(x):
    x = x.astype(np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def sources():
    cands = np.unique(np.concatenate([np.load(f"{R}{s}/item_id.npy") for s in ("val", "test")]))
    cset = pl.Series("item_id", cands)
    frames, embs, base = [], [], 0
    imps = None
    val_users = pl.read_parquet(D + "val/impressions/*.parquet", columns=["user_id"]).filter(pl.col("user_id") != 0)["user_id"].unique()
    for split in ("train", "val", "test"):
        cols = ["user_id", "timestamp", "user_embedding", "history__item_id", "history__event_type"]
        f = pl.scan_parquet(D + f"{split}/impressions/*.parquet").select(cols + (["item_id", "target"] if split == "train" else [])).collect()
        f = f.with_row_index("urow", offset=base)
        embs.append(norm(np.asarray(f["user_embedding"].to_list(), dtype=np.int8).reshape(len(f), 128)))
        base += len(f)
        if split == "train":
            imps = (
                f.lazy().select("urow", "item_id", "target").explode("item_id", "target", empty_as_null=False)
                .filter(pl.col("item_id").is_in(cset.implode())).collect()
            )
            known = f.filter(pl.col("user_id") != 0).sort("timestamp").group_by("user_id", maintain_order=True).last()
            f = pl.concat([known.select(f.columns), f.filter(pl.col("user_id") == 0)])
        if split == "test":
            f = f.filter(~pl.col("user_id").is_in(val_users.implode()))
        h = (
            f.lazy().select("urow", "history__item_id", "history__event_type")
            .with_columns(j=pl.int_ranges(pl.col("history__item_id").list.len()))
            .explode("history__item_id", "history__event_type", "j", empty_as_null=False)
            .filter(pl.col("history__item_id").is_in(cset.implode()))
            .group_by("urow", "history__item_id").agg(pl.col("j").min(), (pl.col("history__event_type") > 1).any().alias("strong"))
            .rename({"history__item_id": "item_id"}).collect()
        )
        frames.append(h.with_columns(src=pl.lit(split)))
        print(split, "hist events", h.height, flush=True)
    return pl.concat(frames), imps, np.concatenate(embs)


def cap(frame, rng_col="urow"):
    return frame.filter(pl.int_range(pl.len()).shuffle(seed=0).over("item_id") < CAP)


def features(split, hist, imps, uemb, offset):
    d = R + split + "/"
    m = np.load(d + "m.npy")
    n = int(m.sum())
    cand = pl.DataFrame({"row": np.arange(n, dtype=np.int32), "item_id": np.load(d + "item_id.npy"),
                         "qrow": (np.repeat(np.arange(len(m)), m) + offset).astype(np.uint32)})  # fmt: skip
    out = cand.select("row")
    for name, table in (("h", hist), ("i", imps)):
        j = cand.join(table, on="item_id").filter(pl.col("qrow") != pl.col("urow"))
        q, u = j["qrow"].to_numpy(), j["urow"].to_numpy()
        sim = np.zeros(len(j), np.float32)
        for a in range(0, len(j), 2_000_000):
            sim[a : a + 2_000_000] = np.einsum("ij,ij->i", uemb[q[a : a + 2_000_000]], uemb[u[a : a + 2_000_000]])
        j = j.with_columns(sim=pl.Series(sim), w=pl.Series(np.exp((sim - 1.0) * 8.0)))
        if name == "h":
            agg = j.group_by("row").agg(
                h_cnt=pl.len(), h_max=pl.col("sim").max(), h_mean=pl.col("sim").mean(),
                h_top5=pl.col("sim").top_k(5).mean(), h_w=pl.col("w").sum(),
                h_wrec=(pl.col("w") / (1 + pl.col("j") / 16.0)).sum(),
                h_strong_max=pl.col("sim").filter(pl.col("strong")).max(), h_strong_w=(pl.col("w") * pl.col("strong")).sum(),
                h_recent_max=pl.col("sim").filter(pl.col("j") < 16).max(),
                h_valtest_w=(pl.col("w") * (pl.col("src") != "train")).sum(),
            )  # fmt: skip
        else:
            y = pl.col("target") == 1
            agg = j.group_by("row").agg(
                i_cnt=pl.len(), i_clk=pl.col("target").sum(),
                i_max_clk=pl.col("sim").filter(y).max(), i_mean_clk=pl.col("sim").filter(y).mean(),
                i_max_no=pl.col("sim").filter(~y).max(), i_mean_no=pl.col("sim").filter(~y).mean(),
                i_wctr=(pl.col("w") * pl.col("target")).sum() / (pl.col("w").sum() + 0.05),
                i_wclk=(pl.col("w") * pl.col("target")).sum(), i_w=pl.col("w").sum(),
            )  # fmt: skip
            agg = agg.with_columns(i_gap=pl.col("i_mean_clk") - pl.col("i_mean_no"), i_ctr=(pl.col("i_clk") + 0.2) / (pl.col("i_cnt") + 10))
        out = out.join(agg, on="row", how="left")
        print(split, name, "pairs", len(j), flush=True)
    return out.sort("row").drop("row").with_columns(pl.all().cast(pl.Float32))


def main():
    started = time.time()
    hist, imps, uemb = sources()
    hist, imps = cap(hist), cap(imps)
    print("sources", hist.height, imps.height, uemb.shape, time.time() - started, flush=True)
    n_train = 3151208
    n_val = len(np.load(R + "val/m.npy"))
    for split, off in (("val", n_train), ("test", n_train + n_val)):
        f = features(split, hist, imps, uemb, off)
        f.write_parquet(f"artifacts/covis/u2u_{split}.parquet")
        print(split, f.shape, time.time() - started, flush=True)


if __name__ == "__main__":
    sys.exit(main())
