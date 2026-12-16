"""Shared helpers for the plateau audit (reads runs/plateau_audit/cache, no /data access)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

C = Path("runs/plateau_audit/cache")


def ld(name: str, mmap: bool = False) -> np.ndarray:
    return np.load(C / f"{name}.npy", mmap_mode="r" if mmap else None)


def offsets(m: np.ndarray) -> np.ndarray:
    return np.r_[0, np.cumsum(m.astype(np.int64))]


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = offsets(m)[:-1]
    return x - np.repeat(np.add.reduceat(x, st) / m, m)


def fz(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = offsets(m)[:-1]
    x = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x, st) / m, m)
    xc = x - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m), m)
    return xc / np.maximum(sd, 1e-6)


def feed_reduce(x: np.ndarray, m: np.ndarray, how: str = "mean") -> np.ndarray:
    st = offsets(m)[:-1]
    s = np.add.reduceat(x.astype(np.float64), st)
    return s / m if how == "mean" else s


def ndcg_feed(y: np.ndarray, s: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Full-list NDCG per feed; ties broken pessimistically (negatives first), like the official script."""
    nf = len(m)
    fid = np.repeat(np.arange(nf), m)
    # sort by feed, score desc, then y asc (pessimistic ties)
    order = np.lexsort((y, -s, fid))
    ys = y[order].astype(np.float64)
    off = offsets(m)
    pos_in_feed = np.arange(len(y)) - np.repeat(off[:-1], m)
    disc = 1.0 / np.log2(pos_in_feed + 2.0)
    dcg = np.add.reduceat(ys * disc, off[:-1])
    k = np.add.reduceat(y.astype(np.int64), off[:-1])
    cdisc = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(m.max())) + 2.0))]
    idcg = cdisc[k]
    return np.where(k > 0, dcg / np.maximum(idcg, 1e-12), 1.0)


def paired(d: np.ndarray, w: np.ndarray | None = None, cluster: np.ndarray | None = None) -> tuple[float, float]:
    """Mean and SE of a per-feed paired difference; optional weights and user clustering."""
    if w is None:
        w = np.ones_like(d)
    w = w / w.sum()
    mu = float((w * d).sum())
    r = w * (d - mu)
    if cluster is not None:
        _, inv = np.unique(cluster, return_inverse=True)
        r = np.bincount(inv, weights=r)
    return mu, float(np.sqrt((r * r).sum()))


@lru_cache(maxsize=1)
def base() -> dict:
    m_v, m_t = ld("A_m_v").astype(np.int64), ld("A_m_t").astype(np.int64)
    y_v = ld("A_y_v").astype(np.int8)
    uid_v, fid_v = ld("user_id_val").astype(np.int64), ld("feed_id_val").astype(np.int64)
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    off_v = offsets(m_v)
    has_v, has_t = ld("A_has_v"), ld("A_has_t")
    fr_v, fr_t = ld("A_fr_v"), ld("A_fr_t")
    ts_v = ld("timestamp_val")
    day_v = ((ts_v + 3 * 3600) // 86400).astype(np.int64)
    pub_r = ld("A_pub_r")
    off_t = offsets(m_t)
    return dict(
        m_v=m_v, m_t=m_t, y_v=y_v, cl=cl, off_v=off_v, off_t=off_t, has_v=has_v, has_t=has_t, fr_v=fr_v, fr_t=fr_t,
        has_f=np.maximum.reduceat(has_v.astype(np.int8), off_v[:-1]).astype(bool),
        cold_f=feed_reduce(fr_v, m_v), h_v=ld("h_val"), h_t=ld("h_test"), day_v=day_v, anon_v=uid_v == 0,
        w_pub=ld("W_pub"), w_priv=ld("W_priv"), pub_r=pub_r, pub_f=pub_r[off_t[:-1]],
        fit_v=ld("A_fit_v"), tune_v=ld("A_tune_v"), late_v=ld("A_late_v"),
        hits_v=ld("A_hits_v"), hits_t=ld("A_hits_t"), neg_v=ld("A_neg_v"), neg_t=ld("A_neg_t"),
    )


def segments(B: dict) -> dict[str, np.ndarray]:
    m, h = B["m_v"], B["h_v"]
    dv, cnt = np.unique(B["day_v"], return_counts=True)
    d1, d2 = sorted(dv[np.argsort(cnt)[-2:]])
    seg = {
        "all": np.ones(len(m), bool),
        "has_fut feed": B["has_f"], "no fut obs": ~B["has_f"],
        "M<=30": m <= 30, "30<M<=100": (m > 30) & (m <= 100), "M>100": m > 100,
        "H=0": h == 0, "1<=H<=15": (h >= 1) & (h <= 15), "16<=H<=60": (h >= 16) & (h <= 60), "H>60": h > 60,
        "cold>=40%": B["cold_f"] >= 0.4, "cold<15%": B["cold_f"] < 0.15,
        "anon user": B["anon_v"],
        "day 22": B["day_v"] <= d1, "day 24": B["day_v"] >= d2,
    }
    return seg


def mt_names() -> list[str]:
    return json.loads((C / "mt_names.json").read_text())


def load_mt(name: str) -> dict:
    return {k: ld(f"M_{name}__{k}").astype(np.float64) for k in ("tr_v", "ft_v", "fw_v", "tr_t", "ft_t")}
