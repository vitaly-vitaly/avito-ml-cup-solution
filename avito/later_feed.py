"""Candidates of a feed that show up as new events in the history of the same user's next feed.

Uses only unlabeled features: a later history is the earlier one plus the events in between.
"""

import collections
from pathlib import Path

import numpy as np


def load(root, name):
    d = Path(root) / name
    g = lambda n: np.load(d / f"{n}.npy")  # noqa: E731
    out = dict(user=g("user_id"), ts=g("timestamp"), m=g("m"), h=g("h"), item=g("item_id"), hist=g("history__item_id"))
    out["co"] = np.r_[0, np.cumsum(out["m"], dtype=np.int64)]
    out["ho"] = np.r_[0, np.cumsum(out["h"], dtype=np.int64)]
    return out


def new_prefix(old, new, probe=20):
    """Number of events at the head of `new` that are absent from `old`; None if the histories do not align."""
    n = min(len(old), probe)
    if n == 0:
        return len(new) if len(new) < 256 else None
    for k in range(len(new) - n + 1):
        if (new[k : k + n] == old[:n]).all():
            return k
    return None


def hits(target, later=()):
    """Boolean mask over candidates of `target`: item appears among the events before the user's next feed.

    `later` are additional splits (strictly later in time) whose histories may be used.
    """
    feeds = collections.defaultdict(list)
    for s, d in enumerate((target, *later)):
        for i in np.flatnonzero(d["user"] != 0):
            feeds[int(d["user"][i])].append((int(d["ts"][i]), s, int(i)))
    splits = (target, *later)
    mask = np.zeros(int(target["co"][-1]), bool)
    aligned = 0
    for fl in feeds.values():
        if len(fl) < 2:
            continue
        fl.sort()
        for (_, s, i), (_, s2, j) in zip(fl[:-1], fl[1:]):
            if s != 0:
                continue
            a, b = splits[s2], target
            old = b["hist"][b["ho"][i] : b["ho"][i + 1]]
            new = a["hist"][a["ho"][j] : a["ho"][j + 1]]
            k = new_prefix(old, new)
            if not k:
                continue
            aligned += 1
            lo, hi = b["co"][i], b["co"][i + 1]
            mask[lo:hi] = np.isin(b["item"][lo:hi], new[:k])
    return mask, aligned


def hits_by_history(d, window=12):
    """Like `hits`, but links feeds of one person by history overlap instead of user_id (also finds user_id=0 feeds).

    Feed A is linked to the earliest later feed B whose history holds A's newest `window` events at an offset k > 0;
    the k newer events of B happened after A was shown. Returns the candidate mask and the number of linked feeds.
    """
    h, ts, hist, item, ho, co = d["h"], d["ts"], d["hist"], d["item"], d["ho"], d["co"]
    index = collections.defaultdict(list)
    for f in range(len(h)):
        hh = hist[ho[f] : ho[f + 1]]
        for k in range(1, len(hh) - window + 1):
            index[hash(hh[k : k + window].tobytes())].append((f, k))
    mask = np.zeros(int(co[-1]), bool)
    linked = 0
    for a in range(len(h)):
        if h[a] < window:
            continue
        head = hist[ho[a] : ho[a] + window]
        best = None
        for b, k in index.get(hash(head.tobytes()), ()):
            if b != a and ts[b] >= ts[a] and (hist[ho[b] + k : ho[b] + k + window] == head).all():
                if best is None or ts[b] < ts[best[0]]:
                    best = (b, k)
        if best is None:
            continue
        b, k = best
        linked += 1
        lo, hi = co[a], co[a + 1]
        mask[lo:hi] = np.isin(item[lo:hi], hist[ho[b] : ho[b] + k])
    return mask, linked
