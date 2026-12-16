"""A tiny real Parquet/memmap → train → predict integration test."""

import json

import numpy as np
import polars as pl

from avito.blend import build_blend
from avito.predict import predict
from avito.prepare import prepare
from avito.train import train


def test_complete_pipeline(tmp_path):
    rng = np.random.default_rng(42)
    data = tmp_path / "competition"
    caches = tmp_path / "cache"
    template_rows = []
    for offset, (split, count) in enumerate([("train", 60), ("val", 20), ("test", 12)]):
        directory = data / split
        (directory / "impressions").mkdir(parents=True)
        (directory / "item_embeddings").mkdir()
        table = rng.integers(-80, 80, (16, 128), dtype=np.int8)
        (directory / "item_embeddings/data.memmap").write_bytes(table.tobytes())
        (directory / "item_embeddings/data.meta").write_text(
            json.dumps({"shape": [16, 128], "dtype": "int8", "order": "C"})
        )
        rows = []
        for i in range(count):
            values = rng.permutation(np.arange(8, dtype=float)).tolist()
            feed_id = 10000 * offset + i
            row = {
                "feed_id": feed_id,
                "timestamp": 1790000000 + i,
                "user_id": i,
                "item_id": list(range(1, 9)),
                "category_id": [1, 2] * 4,
                "item_id__embedding_idx": list(range(8)),
                "user_embedding": table[0].tolist(),
                "history__item_id": [10, 11],
                "history__category_id": [1, 2],
                "history__event_type": [1, 2],
                "history__event_source": [1, 2],
                "history__item_id__embedding_idx": [10, 11],
            }
            for j in range(1, 6):
                row[f"f{j}"] = values if j == 1 else rng.random(8).tolist()
            if split != "test":
                row["target"] = [int(x == 7) for x in values]
            if split == "train":
                row["pos"] = list(range(8))
            if split == "test":
                template_rows.extend((feed_id, item, 0.0) for item in row["item_id"])
            rows.append(row)
        pl.DataFrame(rows).write_parquet(directory / "impressions/part-00000.parquet")
        prepare(data, caches / split, split, workers=1)
    sample = data / "sample_submission.parquet"
    pl.DataFrame(
        template_rows, schema={"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}, orient="row"
    ).write_parquet(sample)
    run = tmp_path / "run"
    report = train(
        caches / "train",
        caches / "val",
        run,
        iterations=20,
        early_stopping=5,
        learning_rate=0.2,
        min_data_in_leaf=5,
        num_leaves=7,
        threads=1,
        debias_position=True,
        data=data,
    )
    assert report["metrics"]["ndcg"] > 0.9
    assert "pos" not in report["features"]
    predict(caches / "test", run / "model.txt", run / "submission.parquet", sample, threads=1)
    assert pl.read_parquet(run / "submission.parquet").height == 12 * 8
    bundle = tmp_path / "blend"
    build_blend([run, run], caches / "val", bundle)
    predict(caches / "test", bundle / "bundle.json", bundle / "submission.parquet", sample, threads=1)
    assert pl.read_parquet(bundle / "submission.parquet").height == 12 * 8
