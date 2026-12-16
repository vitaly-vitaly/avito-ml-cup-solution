"""Additional, unlabelled item-counter trajectories for the future-f5 experiment."""

import numpy as np


def trajectory_features(query, observers):
    """Use strictly earlier/later observations of the same item in the same window.

    Differences, time gaps, and bounded log-odds changes do not assume that f5
    can be decoded into exact impression/click counts.
    """
    size = len(query["ts"])
    columns = {}
    qv = np.asarray(query["f5"], dtype=np.float64)
    qt = np.asarray(query["ts"], dtype=np.int64)
    og = np.asarray(observers["win"], dtype=np.int64) * (1 << 31) + observers["item"]
    qg = np.asarray(query["win"], dtype=np.int64) * (1 << 31) + query["item"]
    if size == 0:
        raise ValueError("No query candidates")
    base = min(int(qt.min()), int(np.min(observers["ts"]))) if len(og) else int(qt.min())
    if len(og):
        order = np.lexsort((observers["ts"], og))
        og = og[order]
        ot = np.asarray(observers["ts"], dtype=np.int64)[order]
        ov = np.asarray(observers["f5"], dtype=np.float64)[order]
        if max(qt.max(), ot.max()) - base >= (1 << 22):
            raise ValueError("Timestamp span exceeds the supported packed key range")
        if max(og.max(), qg.max()) >= (1 << 41) or min(og.min(), qg.min()) < 0:
            raise ValueError("Item/window group cannot be safely packed into int64")
        keys = (og << 22) + ot - base
        qkeys = (qg << 22) + qt - base
        first = np.searchsorted(keys, qkeys, side="right")
        end = np.searchsorted(keys, (qg + 1) << 22)
        prev = np.searchsorted(keys, qkeys, side="left") - 1
        safe = np.clip(prev, 0, len(keys) - 1)
        valid = (prev >= 0) & (og[safe] == qg)
        past_delta = np.where(valid, qv - ov[safe], np.nan)
        past_hours = np.where(valid, (qt - ot[safe]) / 3600, np.nan)
    else:
        first = end = np.zeros(size, dtype=np.int64)
        past_delta = past_hours = np.full(size, np.nan)
    columns["past_delta"] = past_delta
    columns["past_hours"] = past_hours
    columns["past_rate"] = past_delta / np.maximum(past_hours, 1 / 60)
    logit = lambda v: np.log(np.clip(v, 1e-5, 1 - 1e-5) / np.clip(1 - v, 1e-5, 1 - 1e-5))  # noqa: E731
    for hours in (0.0, 0.25, 1.0, 4.0, 12.0, 24.0):
        tag = f"trajectory_{hours:g}h"
        if len(og):
            pos = np.searchsorted(keys, qkeys + int(hours * 3600), side="right")
            safe = np.minimum(pos, len(keys) - 1)
            valid = pos < end
            delta = np.where(valid, ov[safe] - qv, np.nan)
            gap = np.where(valid, (ot[safe] - qt) / 3600, np.nan)
            change = np.where(valid, logit(ov[safe]) - logit(qv), np.nan)
            upper = np.minimum(np.searchsorted(keys, qkeys + max(1, int(hours * 3600)), side="right"), end)
            count = upper - first
        else:
            delta = gap = change = np.full(size, np.nan)
            count = np.zeros(size)
        columns[tag + "_delta"] = delta
        columns[tag + "_hours"] = gap
        columns[tag + "_logodds"] = change
        columns[tag + "_relative"] = delta / np.maximum(qv, 1e-4)
        columns[tag + "_count"] = count
        columns[tag + "_detrended"] = delta - past_delta * np.minimum(gap / np.maximum(past_hours, 1 / 60), 24)
    return np.stack(list(columns.values()), axis=1).astype(np.float32), list(columns)
