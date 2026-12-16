"""Shared, label-free prediction for LightGBM and CatBoost source models."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool

from avito.mlp import NumpyMLPModel


def load_tree(path):
    path = Path(path)
    if path.suffix == ".npz":
        return NumpyMLPModel(path)
    if path.suffix == ".cbm":
        model = CatBoostRanker()
        model.load_model(str(path))
        return model
    return lgb.Booster(model_file=str(path))


def feature_names(model):
    return model.feature_name() if isinstance(model, lgb.Booster) else model.feature_names_


def tree_scores(model, frame, threads=16):
    names = feature_names(model)
    if isinstance(model, lgb.Booster):
        scores = model.predict(frame.select(names).to_numpy(order="c"), num_threads=threads)
    elif isinstance(model, NumpyMLPModel):
        scores = model.predict_frame(frame)
    else:
        cats = model.get_cat_feature_indices()
        data = frame.select(names).with_columns([pl.col(names[i]).cast(pl.Int32) for i in cats])
        pool = Pool(data, cat_features=cats, thread_count=threads)
        scores = model.predict(pool, thread_count=threads)
    return np.asarray(scores, dtype=np.float32)
