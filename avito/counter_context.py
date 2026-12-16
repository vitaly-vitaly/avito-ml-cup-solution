"""Unlabelled same-item exposure context for counter residual models."""

import numpy as np


def context_features(query, observers):
    """Aggregate neural click priors within each item/window, excluding self.

    ``observed`` says whether the query itself is in the observer population.
    Anchors are strictly later counter observations; their own click prior is
    excluded because the counter was measured before that exposure's outcome.
    No targets or counter decoding enter these features.
    """
    qt = np.asarray(query["ts"], dtype=np.int64)
    ot = np.asarray(observers["ts"], dtype=np.int64)
    probability = np.asarray(query["probability"], dtype=np.float64)
    observed = np.asarray(query["observed"], dtype=bool)
    op = np.asarray(observers["probability"], dtype=np.float64)
    if not len(qt):
        raise ValueError("No query candidates")
    if not np.isfinite(probability).all() or not np.isfinite(op).all():
        raise ValueError("Non-finite click prior")
    if ((probability < 0) | (probability > 1)).any() or ((op < 0) | (op > 1)).any():
        raise ValueError("Click priors must be probabilities")

    def groups(data):
        item, window = np.asarray(data["item"], np.int64), np.asarray(data["win"], np.int64)
        if ((item < 0) | (item >= (1 << 31)) | (window < 0) | (window >= (1 << 10))).any():
            raise ValueError("Item/window cannot be safely packed")
        return (window << 31) + item

    qg, og = groups(query), groups(observers)
    base = min(int(qt.min()), int(ot.min())) if len(ot) else int(qt.min())
    last = max(int(qt.max()), int(ot.max())) if len(ot) else int(qt.max())
    if last - base >= (1 << 22):
        raise ValueError("Timestamp span exceeds packed key range")
    order = np.lexsort((ot, og))
    ot, og, op = ot[order], og[order], op[order]
    keys, qkeys = (og << 22) + ot - base, (qg << 22) + qt - base
    begin = np.searchsorted(keys, qg << 22)
    end = np.searchsorted(keys, (qg + 1) << 22)
    prefix = np.r_[0.0, np.cumsum(op)]

    def position(delta, side="left"):
        pos = np.searchsorted(keys, qkeys + delta, side=side)
        return np.minimum(np.maximum(pos, begin), end)

    def aggregate(lo, hi, remove_self=False):
        count = (hi - lo).astype(np.float64)
        mass = prefix[hi] - prefix[lo]
        if remove_self:
            count -= observed
            mass -= probability * observed
        return np.maximum(count, 0), np.maximum(mass, 0)

    columns = {"context_prior_logit": np.log(np.maximum(probability, 1e-7) / np.maximum(1 - probability, 1e-7))}
    same_left, same_right = position(0), position(0, "right")
    count, mass = aggregate(same_left, same_right, True)
    columns.update(context_same_count=count, context_same_mass=mass,
                   context_same_share=probability / (probability + mass + 0.01))
    for hours in (0.5, 2.0, 6.0):
        tag = f"context_{hours:g}h"
        before_count, before_mass = aggregate(position(-int(hours * 3600)), same_left)
        after_count, after_mass = aggregate(same_right, position(int(hours * 3600), "right"))
        columns.update({tag + "_past_count": before_count, tag + "_past_mass": before_mass,
                        tag + "_future_count": after_count, tag + "_future_mass": after_mass,
                        tag + "_share": probability / (probability + mass + before_mass + after_mass + 0.01)})
    for hours in (0.0, 0.5, 2.0):
        tag = f"context_anchor_{hours:g}h"
        anchor = position(int(hours * 3600), "right")
        valid = anchor < end
        safe = np.minimum(anchor, max(0, len(keys) - 1))
        # search left excludes every exposure at the anchor's timestamp.
        before_anchor = np.searchsorted(keys, keys[safe]) if len(keys) else anchor
        before_anchor = np.minimum(np.maximum(before_anchor, begin), end)
        count, mass = aggregate(position(-3600), before_anchor, True)
        columns.update({tag + "_other_count": np.where(valid, count, np.nan),
                        tag + "_other_mass": np.where(valid, mass, np.nan),
                        tag + "_share": np.where(valid, probability / (probability + mass + 0.01), np.nan),
                        tag + "_hours": np.where(valid, (ot[safe] - qt) / 3600, np.nan) if len(keys) else np.full(len(qt), np.nan)})
    return np.stack(list(columns.values()), axis=1).astype(np.float32), list(columns)
