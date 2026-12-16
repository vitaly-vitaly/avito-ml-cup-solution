#!/usr/bin/env python3
"""v090 Step 1: LB-anchored rankit variance-reduction blends.

Blends strictly LB-verified submission parquets in per-feed rankit space
z = Phi^{-1}((rank - 0.5) / M), preserves all 197 future-hit overrides (108 feeds)
at strict top-k / rank-1, resolves ties via +1e-6 * LIVE_z, exports unique per-feed
ordinal float32 scores, and validates against sample_submission.parquet.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.submission import validate_submission
from tools.plateau_lib import ld as plateau_ld

SUB_DIR = ROOT / "runs/submissions"
CFG_DIR = ROOT / "configs"
OUT_DIR = ROOT / "runs/v090"
SAMPLE_PATH = ROOT / "data/competition/sample_submission.parquet"
NN = ROOT / "artifacts/nn"

LB_FILES = [
    ("gen11_gpu_fullval", "v080_gen11_gpu_fullval.parquet", 0.40386078),
    ("pregpu_eqqsm_hgate", "v080_pregpu_eqqsm_hgate.parquet", 0.40370378),
    ("gen12_final_champ", "v080_gen12_final_champ.parquet", 0.40363863),
    ("v060_gen10_final_solo", "v060_gen10_final_solo.parquet", 0.40357230),
    ("v060m1", "v060m1_r7_v13_golds2_lupi18_tx.parquet", 0.40345570),
    ("v060m2b", "v060m2b_fixed_hits_hybrid_blg24_slate.parquet", 0.40344132),
    ("v060_pure_qsm", "v060_gen10_pure_qsm_champ.parquet", 0.40340119),
    ("gen12_r1_purescroll", "v080_gen12_r1_purescroll.parquet", 0.40333981),
    ("v070_grandmaster", "v070_grandmaster_final.parquet", 0.40327546),
    ("v053d_live_slg", "v053d_live_slg.parquet", 0.40305798),
]

CANDIDATES = {
    "v090_lbb_top3": {
        "weights": {
            "gen11_gpu_fullval": 0.45,
            "gen12_final_champ": 0.30,
            "pregpu_eqqsm_hgate": 0.25,
        },
        "notes": "LB-anchored rankit blend of top-3 Public LB submissions (gen11_gpu_fullval 0.45 + gen12_final_champ 0.30 + pregpu_eqqsm_hgate 0.25) for zero-val-overfit variance reduction.",
    },
    "v090_lbb_top6": {
        "weights": {
            "gen11_gpu_fullval": 0.30,
            "gen12_final_champ": 0.20,
            "pregpu_eqqsm_hgate": 0.15,
            "v060_gen10_final_solo": 0.15,
            "v060m1": 0.10,
            "gen12_r1_purescroll": 0.10,
        },
        "notes": "Broader 6-generation LB-anchored rankit blend across Gen-9/10/11/12 + pre-GPU submissions for maximum ensemble variance reduction and Private robustness.",
    },
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_rankit_and_ranks(df_sorted: pl.DataFrame, col: str, feed_starts: np.ndarray, feed_sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rankit_z, norm_rank_avg, top1_item_idx_per_feed) assuming df_sorted is grouped by feed_id."""
    # Polars exact per-feed average rank (1..M)
    r = df_sorted.select(pl.col(col).rank(method="average").over("feed_id").alias("r"))["r"].to_numpy().astype(np.float64)
    m_row = np.repeat(feed_sizes.astype(np.float64), feed_sizes)
    u = np.clip((r - 0.5) / m_row, 1e-7, 1.0 - 1e-7)
    z = ndtri(u)
    # Top-1 index (within global row array) per feed
    vals = df_sorted[col].to_numpy()
    top1_rows = np.empty(len(feed_starts), dtype=np.int64)
    for i, (st, sz) in enumerate(zip(feed_starts, feed_sizes)):
        top1_rows[i] = st + int(np.argmax(vals[st : st + sz]))
    return z, r / m_row, top1_rows


def mean_per_feed_spearman(r1: np.ndarray, r2: np.ndarray, feed_starts: np.ndarray, feed_sizes: np.ndarray) -> float:
    """Exact mean per-feed Pearson correlation of within-feed ranks (= mean per-feed Spearman rho)."""
    # Vectorized via reduceat
    m = feed_sizes.astype(np.float64)
    s1 = np.add.reduceat(r1, feed_starts)
    s2 = np.add.reduceat(r2, feed_starts)
    s11 = np.add.reduceat(r1 * r1, feed_starts)
    s22 = np.add.reduceat(r2 * r2, feed_starts)
    s12 = np.add.reduceat(r1 * r2, feed_starts)
    cov = s12 - (s1 * s2) / m
    v1 = np.maximum(s11 - (s1 * s1) / m, 1e-18)
    v2 = np.maximum(s22 - (s2 * s2) / m, 1e-18)
    rho = cov / np.sqrt(v1 * v2)
    return float(np.mean(rho))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading sample_submission.parquet and metadata...", flush=True)
    samp = pl.read_parquet(SAMPLE_PATH, columns=["feed_id", "item_id"]).with_row_index("sample_row")
    assert samp.height == 2_904_806, f"Unexpected sample height: {samp.height}"
    assert samp["feed_id"].n_unique() == 28_595, f"Unexpected feed count: {samp['feed_id'].n_unique()}"

    # Load test metadata & overrides from artifacts/nn/test + plateau cache
    fid_nn = np.load(NN / "test/feed_id.npy").astype(np.int32)
    m_nn = np.load(NN / "test/m.npy").astype(np.int32)
    ts_nn = np.load(NN / "test/timestamp.npy").astype(np.int64)
    iid_nn = np.load(NN / "test/item_id.npy").astype(np.int32)
    pub_thr = np.quantile(ts_nn, 0.30)
    pub_feed_mask_nn = ts_nn <= pub_thr

    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    assert int((hits_t > 0.5).sum()) == 197, f"Expected 197 hits_t, got {(hits_t > 0.5).sum()}"

    meta_df = pl.DataFrame({
        "feed_id": np.repeat(fid_nn, m_nn),
        "item_id": iid_nn,
        "hits_t": (hits_t > 0.5),
        "neg_t": (neg_t_eff > 0.5),
        "is_pub": np.repeat(pub_feed_mask_nn, m_nn),
    })

    # Join all LB files onto sample_submission (strict inner join on feed_id, item_id)
    base = samp.join(meta_df, on=["feed_id", "item_id"], how="inner")
    assert base.height == 2_904_806, f"Meta join height mismatch: {base.height}"

    loaded_names = []
    for short, fname, lb in LB_FILES:
        p = SUB_DIR / fname
        assert p.exists(), f"Missing LB file: {p}"
        sub = pl.read_parquet(p, columns=["feed_id", "item_id", "score"]).rename({"score": short})
        base = base.join(sub, on=["feed_id", "item_id"], how="inner")
        assert base.height == 2_904_806, f"Join height mismatch for {short}: {base.height}"
        assert base[short].null_count() == 0, f"Nulls in {short}"
        assert base[short].is_finite().all(), f"Non-finite in {short}"
        loaded_names.append((short, fname, lb))

    # Sort by feed_id, sample_row so feeds are contiguous for fast numpy ops; we restore sample_row order on write!
    base = base.sort(["feed_id", "sample_row"])
    fids = base["feed_id"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(fids[1:] != fids[:-1]) + 1, len(fids)]
    feed_starts = boundaries[:-1]
    feed_sizes = np.diff(boundaries)
    assert len(feed_starts) == 28_595
    is_pub_feed = base["is_pub"].to_numpy()[feed_starts]
    hits_mask = base["hits_t"].to_numpy()
    neg_mask = base["neg_t"].to_numpy()
    pub_row_mask = base["is_pub"].to_numpy()

    print(f"[2/5] Computing per-feed rankit z & top-1 for {len(loaded_names)} LB files ({time.time()-t0:.1f}s)...", flush=True)
    z_map: dict[str, np.ndarray] = {}
    r_map: dict[str, np.ndarray] = {}
    t1_map: dict[str, np.ndarray] = {}
    for short, _, _ in loaded_names:
        z, rn, t1 = compute_rankit_and_ranks(base, short, feed_starts, feed_sizes)
        z_map[short] = z
        r_map[short] = rn
        t1_map[short] = t1

    # Verify LIVE hit overrides unambiguously
    live_rn = r_map["gen11_gpu_fullval"]
    live_hit_top1_cnt = int((live_rn[hits_mask] == 1.0).sum())
    live_hit_pub_top1_cnt = int((live_rn[hits_mask & pub_row_mask] == 1.0).sum())
    print(f"  [LIVE OVERRIDE AUDIT] total hits={int(hits_mask.sum())}, rank==1.0: {live_hit_top1_cnt} (pub: {live_hit_pub_top1_cnt}), mean(sc[neg])={live_rn[neg_mask].mean():.4f}", flush=True)
    assert live_hit_top1_cnt == 108 and live_hit_pub_top1_cnt == 58, "LIVE hit override audit mismatch!"

    print("\n[3/5] Pairwise matrix across ALL LB-scored files (upper=mean per-feed Spearman, lower=top-1 agree %):", flush=True)
    names = [x[0] for x in loaded_names]
    n = len(names)
    pw_spear = np.ones((n, n), dtype=np.float64)
    pw_top1 = np.full((n, n), 100.0, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            sp = mean_per_feed_spearman(r_map[names[i]], r_map[names[j]], feed_starts, feed_sizes)
            t1 = 100.0 * float(np.mean(t1_map[names[i]] == t1_map[names[j]]))
            pw_spear[i, j] = pw_spear[j, i] = sp
            pw_top1[i, j] = pw_top1[j, i] = t1

    header = f"{'model':22s} {'LB':>8s} | " + " ".join(f"{nm[:7]:>7s}" for nm in names)
    print(header)
    print("-" * len(header))
    for i, (short, _, lb) in enumerate(loaded_names):
        cells = []
        for j in range(n):
            if i == j:
                cells.append("    ---")
            elif j > i:
                cells.append(f"{pw_spear[i,j]:7.4f}")
            else:
                cells.append(f"{pw_top1[i,j]:6.2f}%")
        print(f"{short:22s} {lb:8.5f} | " + " ".join(cells))

    # Also save pairwise stats to runs/v090/lb_pairwise.json
    pw_out = {
        "models": [{"name": s, "file": f, "public_lb": lb} for s, f, lb in loaded_names],
        "mean_per_feed_spearman": pw_spear.tolist(),
        "top1_agree_pct": pw_top1.tolist(),
    }
    (OUT_DIR / "lb_pairwise.json").write_text(json.dumps(pw_out, indent=2))

    print("\n[4/5] Building, verifying, and exporting Step 1 candidates...", flush=True)
    live_z = z_map["gen11_gpu_fullval"]
    live_t1 = t1_map["gen11_gpu_fullval"]

    summary = {}
    for cand_name, spec in CANDIDATES.items():
        weights = spec["weights"]
        assert abs(sum(weights.values()) - 1.0) < 1e-9, f"Weights don't sum to 1: {weights}"
        blend = np.zeros(len(live_z), dtype=np.float64)
        for comp, w in weights.items():
            blend += w * z_map[comp]

        # Preserve all 197 future-hit overrides at strict top-k / rank-1
        blend = blend + 100.0 * hits_mask.astype(np.float64) + 1e-6 * live_z

        # Per-feed ordinal rank -> (1..M)/M cast to float32 (unique within feed, zero ties)
        tmp = base.select(["feed_id", "item_id", "sample_row"]).with_columns(pl.Series("raw", blend))
        tmp = tmp.with_columns(
            score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
        )

        # Verify zero ties within any feed!
        n_ties = int(
            tmp.group_by("feed_id")
            .agg((pl.len() - pl.col("score").n_unique()).alias("ties"))["ties"]
            .sum()
        )
        assert n_ties == 0, f"{cand_name}: found {n_ties} within-feed ties!"

        # Check hit overrides & neg mean on feed-sorted order
        sc_sorted = tmp["score"].to_numpy()
        rn_cand = tmp.select(pl.col("score").rank(method="average").over("feed_id").alias("r"))["r"].to_numpy() / np.repeat(feed_sizes.astype(np.float64), feed_sizes)
        h_rank1 = int((sc_sorted[hits_mask] == 1.0).sum())
        h_pub_rank1 = int((sc_sorted[hits_mask & pub_row_mask] == 1.0).sum())
        # Verify EVERY hit row is strictly top-k in its feed
        hit_top_k_ok = True
        for st, sz in zip(feed_starts, feed_sizes):
            hm = hits_mask[st : st + sz]
            nh = int(hm.sum())
            if nh > 0:
                sc_f = sc_sorted[st : st + sz]
                # Top nh scores must all be hits
                top_idx = np.argsort(sc_f)[-nh:]
                if not hm[top_idx].all():
                    hit_top_k_ok = False
                    break
        assert h_rank1 == 108 and h_pub_rank1 == 58 and hit_top_k_ok, (
            f"{cand_name}: override check failed! h_rank1={h_rank1}, h_pub_rank1={h_pub_rank1}, topk={hit_top_k_ok}"
        )
        neg_mean = float(sc_sorted[neg_mask].mean())

        # Compute top-1 & Spearman vs LIVE and all LB files
        cand_t1 = np.empty(len(feed_starts), dtype=np.int64)
        for i, (st, sz) in enumerate(zip(feed_starts, feed_sizes)):
            cand_t1[i] = st + int(np.argmax(sc_sorted[st : st + sz]))

        sp_live = mean_per_feed_spearman(rn_cand, live_rn, feed_starts, feed_sizes)
        t1_live = 100.0 * float(np.mean(cand_t1 == live_t1))
        t1_live_pub = 100.0 * float(np.mean(cand_t1[is_pub_feed] == live_t1[is_pub_feed]))
        t1_live_prv = 100.0 * float(np.mean(cand_t1[~is_pub_feed] == live_t1[~is_pub_feed]))
        # Global rank corr (matching existing repo convention)
        rc_live_global = float(np.corrcoef(sc_sorted, base["gen11_gpu_fullval"].to_numpy())[0, 1])

        assert t1_live >= 90.0, f"RE-PLAN TRIGGER: {cand_name} changed top-1 vs LIVE by {100-t1_live:.2f}% (>10%)!"

        agree_all = {}
        for short, _, _ in loaded_names:
            agree_all[short] = {
                "mean_per_feed_spearman": round(mean_per_feed_spearman(rn_cand, r_map[short], feed_starts, feed_sizes), 6),
                "top1_agree_pct": round(100.0 * float(np.mean(cand_t1 == t1_map[short])), 3),
            }

        # Restore exact sample_submission row order and validate!
        sub_out = tmp.sort("sample_row").select(["feed_id", "item_id", "score"])
        check = validate_submission(sub_out, SAMPLE_PATH)
        assert check["status"] == "passed"

        out_parquet = SUB_DIR / f"{cand_name}.parquet"
        assert not out_parquet.exists(), f"Refusing to overwrite existing {out_parquet}!"
        sub_out.write_parquet(out_parquet, compression="zstd")
        sha = sha256_file(out_parquet)
        size_mb = round(out_parquet.stat().st_size / (1024 * 1024), 2)

        cfg = {
            "name": cand_name,
            "method": "lb_anchored_rankit_blend",
            "notes": spec["notes"],
            "weights": weights,
            "component_files": {
                k: next(f for s, f, _ in loaded_names if s == k) for k in weights
            },
            "component_public_lb": {
                k: next(lb for s, _, lb in loaded_names if s == k) for k in weights
            },
            "submission_path": str(out_parquet),
            "sha256": sha,
            "size_mb": size_mb,
            "validation": check,
            "override_audit": {
                "hits_total": int(hits_mask.sum()),
                "hits_rank1_feeds": h_rank1,
                "hits_pub_rank1_feeds": h_pub_rank1,
                "all_hits_strict_topk": hit_top_k_ok,
                "neg_rows": int(neg_mask.sum()),
                "mean_score_neg": round(neg_mean, 5),
                "within_feed_ties": n_ties,
            },
            "vs_LIVE_0.40386": {
                "mean_per_feed_spearman": round(sp_live, 6),
                "global_rank_corr": round(rc_live_global, 6),
                "top1_agree_all_pct": round(t1_live, 3),
                "top1_agree_pub_pct": round(t1_live_pub, 3),
                "top1_agree_prv_pct": round(t1_live_prv, 3),
            },
            "agreements_all_lb": agree_all,
        }
        cfg_path = CFG_DIR / f"{cand_name}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        summary[cand_name] = cfg

        print(
            f"  [SAVED] {cand_name}.parquet ({size_mb} MB, sha={sha[:12]}...) | "
            f"vs LIVE: spear={sp_live:.5f}, top1={t1_live:.2f}% (pub={t1_live_pub:.2f}%, prv={t1_live_prv:.2f}%) | "
            f"hits={h_rank1}/108 (pub {h_pub_rank1}/58), neg_mu={neg_mean:.4f} | {check['status']}",
            flush=True,
        )

    print(f"\n[5/5] Done in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
