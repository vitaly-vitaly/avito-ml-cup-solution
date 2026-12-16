"""Permutation-equivariant, label-free candidate/history feature engineering."""

import numpy as np
from scipy.stats import rankdata

from avito.data import lookup

FEATURE_VERSION = 1
BASE_FEATURES = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "category_id",
    "embedding_dot",
    "embedding_cosine",
    "embedding_missing",
]


def normalize(matrix):
    lengths = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return np.divide(matrix, lengths, out=np.zeros_like(matrix), where=lengths > 0)


def feed_features(row, table, history_top_k=32):
    category = np.asarray(row["category_id"], dtype=np.int32)
    m = len(category)
    items = lookup(table, row["item_id__embedding_idx"])
    unit_items = normalize(items)
    user = np.asarray(row["user_embedding"], dtype=np.float32)
    unit_user = normalize(user)
    history_category = np.asarray(row["history__category_id"], dtype=np.int32)
    event = np.asarray(row["history__event_type"], dtype=np.int32)
    source = np.asarray(row["history__event_source"], dtype=np.int32)
    h = len(history_category)
    if any(
        len(row[name]) != m for name in ("item_id", "item_id__embedding_idx", "f1", "f2", "f3", "f4", "f5")
    ):
        raise ValueError("Misaligned candidate lists")
    if any(
        len(row[name]) != h
        for name in (
            "history__item_id",
            "history__event_type",
            "history__event_source",
            "history__item_id__embedding_idx",
        )
    ):
        raise ValueError("Misaligned history lists")
    features = {f"f{i}": np.asarray(row[f"f{i}"], dtype=np.float32) for i in range(1, 6)}
    features.update(
        category_id=category,
        embedding_dot=items @ user,
        embedding_cosine=unit_items @ unit_user,
        embedding_missing=(np.asarray(row["item_id__embedding_idx"]) == -1),
        item_norm=np.linalg.norm(items, axis=1),
        user_norm=np.linalg.norm(user),
        feed_size=m,
        history_size=h,
        hour_sin=np.sin(2 * np.pi * (row["timestamp"] % 86400) / 86400),
        hour_cos=np.cos(2 * np.pi * (row["timestamp"] % 86400) / 86400),
        weekday=((row["timestamp"] // 86400 + 3) % 7),
    )
    # Histories are newest first. Recency here is an event index, not elapsed time.
    match = category[:, None] == history_category[None, :]
    ages = np.arange(h, dtype=np.float32)
    weights = np.exp2(-ages / 32)
    features["history_category_count"] = match.sum(axis=1)
    features["history_category_fraction"] = match.mean(axis=1) if h else np.zeros(m)
    features["history_category_recency"] = (
        np.where(match.any(axis=1), match.argmax(axis=1), 256) if h else 256
    )
    features["history_category_decay"] = (match @ weights) / max(weights.sum(), 1e-8)
    features["category_matches_last"] = category == history_category[0] if h else np.zeros(m)
    features["history_unique_categories"] = len(np.unique(history_category))
    features["history_unique_items"] = len(np.unique(row["history__item_id"]))
    features["history_item_count"] = (
        np.asarray(row["item_id"])[:, None] == np.asarray(row["history__item_id"])[None, :]
    ).sum(axis=1)
    for size in (8, 32):
        features[f"history_category_fraction_{size}"] = match[:, :size].mean(axis=1) if h else np.zeros(m)
    for code in range(1, 11):
        mask = event == code
        features[f"history_event_{code}_fraction"] = mask.mean() if h else 0
        features[f"category_event_{code}_count"] = match[:, mask].sum(axis=1)
        features[f"category_event_{code}_fraction"] = match[:, mask].sum(axis=1) / max(mask.sum(), 1)
    # Source IDs are anonymized; use all codes without assuming their meaning.
    source_counts = np.bincount(source, minlength=31)
    common_source = int(source_counts.argmax()) if h else 0
    features["history_common_source"] = common_source
    features["category_common_source_fraction"] = match[:, source == common_source].sum(axis=1) / max(
        source_counts[common_source], 1
    )
    history = normalize(lookup(table, row["history__item_id__embedding_idx"]))
    present = np.linalg.norm(history, axis=1) > 0
    features["history_embedding_fraction"] = present.mean() if h else 0

    def centroid(mask, name, decay=None):
        w = mask.astype(np.float32)
        if decay is not None:
            w *= decay
        center = normalize(w @ history) if h else np.zeros(128, dtype=np.float32)
        features[name] = unit_items @ center

    centroid(present, "history_cosine_mean")
    centroid(present, "history_cosine_decay", weights)
    centroid(present & (ages < 8), "history_cosine_recent8")
    centroid(present & (ages < 32), "history_cosine_recent32")
    for code in range(1, 11):
        centroid(present & (event == code), f"history_cosine_event_{code}")
    category_centers = np.zeros((54, 128), dtype=np.float32)
    if h:
        np.add.at(category_centers, history_category, history * weights[:, None])
    features["history_cosine_category"] = np.einsum(
        "ij,ij->i", unit_items, normalize(category_centers)[category]
    )
    k = min(h, history_top_k)
    if k:
        sim = unit_items @ history[:k].T
        sim[:, ~present[:k]] = -1
        top_index = sim.argmax(axis=1)
        sorted_sim = np.sort(sim, axis=1)
        features["history_cosine_max"] = sorted_sim[:, -1]
        features["history_cosine_top3"] = sorted_sim[:, -min(k, 3) :].mean(axis=1)
        features["history_cosine_last"] = sim[:, 0]
        features["nearest_history_event"] = event[top_index]
        features["nearest_history_source"] = source[top_index]
        features["nearest_history_recency"] = top_index
        features["nearest_history_same_category"] = history_category[top_index] == category
    else:
        for name in (
            "history_cosine_max",
            "history_cosine_top3",
            "history_cosine_last",
            "nearest_history_event",
            "nearest_history_source",
            "nearest_history_recency",
            "nearest_history_same_category",
        ):
            features[name] = np.zeros(m)
    features["feed_category_fraction"] = (category[:, None] == category[None, :]).mean(axis=1)
    relative = [
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "embedding_cosine",
        "history_cosine_mean",
        "history_cosine_decay",
        "history_cosine_max",
    ]
    for name in relative:
        values = np.asarray(features[name], dtype=np.float32)
        features[f"{name}_percentile"] = rankdata(values, method="average").astype(np.float32) / m
        features[f"{name}_centered"] = values - values.mean()
        features[f"{name}_zscore"] = (values - values.mean()) / (values.std() + 1e-6)
        features[f"{name}_gap_max"] = values - values.max()
    # Category-conditional ranks retain ties and do not use the input order.
    for name in ("f1", "f2", "f3", "f4", "f5", "embedding_cosine"):
        rank = np.empty(m, dtype=np.float32)
        for cat in np.unique(category):
            mask = category == cat
            rank[mask] = rankdata(features[name][mask], method="average") / mask.sum()
        features[f"{name}_category_percentile"] = rank
    return {
        name: np.broadcast_to(np.asarray(value, dtype=np.float32), (m,)).copy()
        for name, value in features.items()
    }
