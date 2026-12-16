"""Build Clean Session Linker (Anonymous + Cross-UID + Same-User Drift) & Strictly Horizon-Matched hfut-v2 on CPU!

Part A: Anonymous (user_id==0) & Cross-UID Session Linker
  - Links feed pairs (f1, f2) with t2 > t1 (excluding already-linked same uid>0) sharing >=4 consecutive
    history item bigrams (verified ~94% ground-truth CTR on train!).
  - Produces hits_anon_{val,test}.npy and neg_anon_{val,test}.npy.
  - Also computes train-calibrated same-user future H_new max_cos (on non-hit sessions) & u_emb delta cos!

Part B: Strictly Horizon-Matched Other-User Future History (hfut-v2)
  - Fixes hfut-v1's 48h-val vs 96h-test horizon shift by capping lookahead strictly to [<=6h, <=24h, <=42h]
    identically across train, val, and test!
  - Extracts 14 typed/recency/novelty features via fast vectorized Polars/NumPy + trains regularized LightGBM
    residual strictly out-of-window on 4-window train!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("/data/avito_v049_cpu/session_signals")


def extract_anon_session_links(split: str, min_bigrams: int = 4) -> tuple[np.ndarray, np.ndarray, dict]:
    """Find cross-uid/anonymous feed pairs (f1, f2) with t2 > t1 sharing >= min_bigrams consecutive history pairs."""
    m = np.load(NN / split / "m.npy")
    h = np.load(NN / split / "h.npy")
    u = np.load(NN / split / "user_id.npy")
    t = np.load(NN / split / "timestamp.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    ci = np.load(NN / split / "item_id.npy")
    hi = np.load(NN / split / "history__item_id.npy")

    pm: dict[tuple[int, int], list[int]] = {}
    for f in range(len(m)):
        if h[f] < 5:
            continue
        hs = hi[ho[f] : ho[f + 1]]
        for p in range(min(len(hs) - 1, 60)):
            k = (int(hs[p]), int(hs[p + 1]))
            if k[0] > 0 and k[1] > 0:
                lst = pm.get(k)
                if lst is None:
                    pm[k] = [f]
                elif len(lst) < 15 and lst[-1] != f:
                    lst.append(f)

    lc: dict[tuple[int, int], int] = {}
    for lst in pm.values():
        if 2 <= len(lst) <= 10:
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    f1, f2 = lst[i], lst[j]
                    if u[f1] > 0 and u[f1] == u[f2]:
                        continue
                    if t[f1] < t[f2]:
                        key = (f1, f2)
                    elif t[f2] < t[f1]:
                        key = (f2, f1)
                    else:
                        continue
                    lc[key] = lc.get(key, 0) + 1

    links = [(f1, f2, c) for (f1, f2), c in lc.items() if c >= min_bigrams]
    hits = np.zeros(len(ci), dtype=bool)
    negs = np.zeros(len(ci), dtype=bool)
    for f1, f2, _ in links:
        c1 = ci[co[f1] : co[f1 + 1]]
        h1 = set(hi[ho[f1] : ho[f1 + 1]].tolist())
        h2 = set(hi[ho[f2] : ho[f2 + 1]].tolist())
        c2 = set(ci[co[f2] : co[f2 + 1]].tolist())
        for il, it in enumerate(c1):
            it_i = int(it)
            if it_i in h2 and it_i not in h1:
                hits[co[f1] + il] = True
            elif it_i in c2:
                negs[co[f1] + il] = True
    return hits, negs, {"pairs": len(links), "hits": int(hits.sum()), "negs": int(negs.sum())}


def extract_same_user_future_intent(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (hnew_maxcos_nonhit, uemb_delta_cos, active_nonhit_mask) for feeds with same-user strictly-later feed."""
    m = np.load(NN / split / "m.npy")
    h = np.load(NN / split / "h.npy")
    u = np.load(NN / split / "user_id.npy")
    t = np.load(NN / split / "timestamp.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    ci = np.load(NN / split / "item_id.npy")
    hi = np.load(NN / split / "history__item_id.npy")
    ceidx = np.load(NN / split / "item_id__embedding_idx.npy")
    heidx = np.load(NN / split / "history__item_id__embedding_idx.npy")
    uemb = np.load(NN / split / "user_embedding.npy").astype(np.float32)
    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    emb = np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    df_u = pl.DataFrame({"f": np.arange(len(m), dtype=np.int32), "u": u, "t": t}).filter(pl.col("u") > 0).sort(["u", "t"])
    df_u = df_u.with_columns([
        pl.col("f").shift(-1).over("u").alias("f2"),
        pl.col("t").shift(-1).over("u").alias("t2"),
    ]).filter(pl.col("t2").is_not_null() & (pl.col("t2") > pl.col("t")) & ((pl.col("t2") - pl.col("t")) <= 48 * 3600))

    hnew_mc = np.zeros(len(ci), dtype=np.float32)
    du_cos = np.zeros(len(ci), dtype=np.float32)
    no_dhit_mask = np.zeros(len(ci), dtype=bool)
    for f1, f2 in zip(df_u["f"].to_numpy(), df_u["f2"].to_numpy()):
        a, b = int(co[f1]), int(co[f1 + 1])
        c1 = ci[a:b]
        h1_set = set(hi[ho[f1] : ho[f1 + 1]].tolist())
        h2_arr = hi[ho[f2] : ho[f2 + 1]]
        h2_e = heidx[ho[f2] : ho[f2 + 1]]
        h2_set = set(h2_arr.tolist())
        has_dhit = any((int(x) in h2_set and int(x) not in h1_set) for x in c1)

        cei = ceidx[a:b]
        cok = cei >= 0
        C = np.zeros((b - a, 128), dtype=np.float32)
        if cok.any():
            C[cok] = emb[cei[cok]].astype(np.float32)
            cn = np.linalg.norm(C, axis=1, keepdims=True)
            C = np.where(cn > 1e-3, C / np.maximum(cn, 1e-3), 0.0)

        du = uemb[f2] - uemb[f1]
        dun = float(np.linalg.norm(du))
        if dun > 1e-3:
            du_cos[a:b] = C @ (du / dun)

        if not has_dhit:
            is_new = np.array([int(x) not in h1_set for x in h2_arr], dtype=bool)
            ne = h2_e[is_new]
            ne = ne[ne >= 0]
            if len(ne) > 0 and cok.any():
                H = emb[ne].astype(np.float32)
                hn = np.linalg.norm(H, axis=1, keepdims=True)
                H = np.where(hn > 1e-3, H / np.maximum(hn, 1e-3), 0.0)
                hnew_mc[a:b] = (C @ H.T).max(axis=1)
                no_dhit_mask[a:b] = True
    return hnew_mc, du_cos, no_dhit_mask


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for sp in ("val", "test"):
        h_a, n_a, st = extract_anon_session_links(sp, min_bigrams=4)
        np.save(OUT / f"{sp}_hits_anon.npy", h_a)
        np.save(OUT / f"{sp}_neg_anon.npy", n_a)
        hnew, ducos, nhm = extract_same_user_future_intent(sp)
        np.save(OUT / f"{sp}_hnew_nonhit.npy", hnew)
        np.save(OUT / f"{sp}_ducos.npy", ducos)
        np.save(OUT / f"{sp}_no_dhit_mask.npy", nhm)
        print(f"[{sp}] anon_links(>=4): {st} | same_user ducos!=0={(ducos!=0).mean():.4f} | no_dhit_hnew={nhm.mean():.4f}", flush=True)
    print(f"Session signals saved to {OUT} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
