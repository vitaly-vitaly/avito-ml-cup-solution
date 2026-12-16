"""Validate fresh-stats inference recovery for test's 7-10 day staleness gap (-0.00083 on L1!).
Simulates exact test-like staleness on val:
  1) Base stale: train stats truncated at Sep 15 (s=2, sdays=10) -> matches test's 7-10d lag!
  2) Fresh recovery: add 14,423 random-density feeds from Sep 17-19 (exact val density = 7.2k/day!)
     with density scale factor alpha to st_ic, st_ip, st_ucc, st_ucp AND add val-density histories to pq_*!
  3) Measure L1 inference NDCG recovery on val (all / fit / tune / late) -> if positive, apply identical
     val->test fresh-stats inference to L1..L6 + M4..M9 on test!
"""

import time
from pathlib import Path

import numpy as np
import torch

import avito.seqrank as S
from avito.metrics import ndcg_by_group
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    A = {
        n: np.load(f"artifacts/statistics/{n}.npy", mmap_mode="r")
        for n in ("item_count", "item_positive", "user_category_count", "user_category_positive")
    }
    ck = torch.load("runs/seq/pod_sync2/L1/best.pt", weights_only=True, map_location="cpu")
    model = S.SeqRanker(**ck["cfg"]).eval()
    model.load_state_dict(ck["state"])

    split = S.Split("artifacts/nn", "data/competition", "val")
    feeds = np.arange(len(split))
    y_v, m_v = split.target, split.m
    fit_v, tune_v, late_v = splits()

    # Load full-fresh baseline scores from saved L1
    s_full = np.load("runs/seq/pod_sync2/L1/val_scores.npy")
    nd_full = ndcg_by_group(y_v, s_full, m_v, (None,))["ndcg"]
    print(f"L1 full-fresh (Sep 19): {nd_full.mean():.6f} (late {nd_full[late_v].mean():.6f})", flush=True)

    # Stale Sep 15 stats (s=2)
    item = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat = np.load(NN / "val/category_id.npy").astype(np.int64)
    user = np.repeat(np.load(NN / "val/user_id.npy").astype(np.int64), m_v)
    ni, nu = A["item_count"].shape[1], A["user_category_count"].shape[1]
    ok_i = (item > 0) & (item < ni)
    safe_i = np.where(ok_i, item, 0)
    uk = user * 54 + cat
    ok_u = (user > 0) & (uk < nu)
    safe_u = np.where(ok_u, uk, 0)

    ic_stale = np.where(ok_i, A["item_count"][2][safe_i], 0).astype(np.float64)
    ip_stale = np.where(ok_i, A["item_positive"][2][safe_i], 0).astype(np.float64)
    uc_stale = np.where(ok_u, A["user_category_count"][2][safe_u], 0).astype(np.float64)
    up_stale = np.where(ok_u, A["user_category_positive"][2][safe_u], 0).astype(np.float64)

    # Sample 14,423 feeds from Sep 17-19 (exact val size & randomized distribution via adv>0.5!)
    ts_tr = np.load(NN / "train/timestamp.npy")
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    rng = np.random.default_rng(42)
    pool_recent = np.flatnonzero((ts_tr >= S.STAT_CUTOFFS[1]) & (adv > 0.5))
    sim_val_feeds = np.sort(rng.choice(pool_recent, min(14423, len(pool_recent)), replace=False))
    m_tr = np.load(NN / "train/m.npy")
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    rows = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in sim_val_feeds])
    sv_iid = np.asarray(np.load(NN / "train/item_id.npy", mmap_mode="r")[rows])
    sv_y = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows])
    sv_cat = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows])
    sv_uid = np.repeat(np.load(NN / "train/user_id.npy")[sim_val_feeds], m_tr[sim_val_feeds])

    # Accumulate fresh counts from the 14,423 simulated-val feeds
    max_id = max(int(item.max()), int(sv_iid.max())) + 1
    f_ic = np.bincount(sv_iid[sv_iid > 0], minlength=max_id)
    f_ip = np.bincount(sv_iid[(sv_iid > 0) & (sv_y > 0)], minlength=max_id)
    ic_fresh = f_ic[np.minimum(item, max_id - 1)].astype(np.float64)
    ip_fresh = f_ip[np.minimum(item, max_id - 1)].astype(np.float64)
    ic_fresh[item <= 0] = 0.0
    ip_fresh[item <= 0] = 0.0

    # Also fresh user-category counts
    sv_uk = sv_uid.astype(np.int64) * 54 + sv_cat.astype(np.int64)
    max_uk = max(int(uk.max()), int(sv_uk.max())) + 1
    f_uc = np.bincount(sv_uk[sv_uid > 0], minlength=max_uk)
    f_up = np.bincount(sv_uk[(sv_uid > 0) & (sv_y > 0)], minlength=max_uk)
    uc_fresh = np.where(user > 0, f_uc[np.minimum(uk, max_uk - 1)], 0).astype(np.float64)
    up_fresh = np.where(user > 0, f_up[np.minimum(uk, max_uk - 1)], 0).astype(np.float64)
    print(f"Sim-val fresh coverage on val: {(ic_fresh > 0).mean():.4f} (pos>0: {(ip_fresh > 0).mean():.4f})", flush=True)

    orig_batch = S.Split.batch

    def eval_variant(tag, mult, sdays_val):
        split.st = [
            np.log1p(ic_stale + mult * ic_fresh).astype(np.float16),
            np.log1p(ip_stale + mult * ip_fresh).astype(np.float16),
            np.log1p(uc_stale + mult * uc_fresh).astype(np.float16),
            np.log1p(up_stale + mult * up_fresh).astype(np.float16),
        ]

        def patched(self, f, max_hist=256):
            b = orig_batch(self, f, max_hist)
            b["sdays"] = torch.full_like(b["sdays"], float(sdays_val))
            return b

        S.Split.batch = patched
        sc = S.predict(model, split, feeds, 12000, 4, 256)
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        print(f"  {tag:28s}: all={nd.mean():.6f} fit={nd[fit_v].mean():.6f} tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f}", flush=True)
        return nd

    nd_stale = eval_variant("stale (Sep 15, mult=0)", 0.0, 10.0)
    for mult in (1.0, 5.0, 15.0, 30.0):
        nd_m = eval_variant(f"stale + {mult:g}x sim_val", mult, 10.0 + 0.1 * mult)
        p = paired(nd_m, nd_stale, m_v > 0)
        print(f"    vs stale: delta={p['delta']:+.6f} CI95={[round(x, 6) for x in p['cluster_ci95']]}", flush=True)
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
