#!/usr/bin/env python3
"""v090 Track D.3: One-command general rankit blender over any validated submission parquets.

Example:
  .venv/bin/python tools/v090/blend_any.py \
    --name v090_final_blend \
    --spec v090_live_bagged.parquet:0.40,v090_live_plus_mt20b.parquet:0.30,v090_lbb_top3.parquet:0.30 \
    --notes "Final blend of bagged LIVE + MT20b + LB-anchored top-3"
"""
from __future__ import annotations

import argparse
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
from tools.v090.lb_blend import compute_rankit_and_ranks, mean_per_feed_spearman

SUB_DIR = ROOT / "runs/submissions"
CFG_DIR = ROOT / "configs"
SAMPLE_PATH = ROOT / "data/competition/sample_submission.parquet"
LIVE_PATH = SUB_DIR / "v080_gen11_gpu_fullval.parquet"
NN = ROOT / "artifacts/nn"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_spec(spec_str: str) -> list[tuple[str, Path, float]]:
    items = []
    for tok in spec_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        fname, wstr = tok.rsplit(":", 1)
        p = Path(fname) if Path(fname).exists() else (SUB_DIR / fname)
        assert p.exists(), f"Missing component parquet: {p}"
        items.append((p.stem, p, float(wstr)))
    tot = sum(w for _, _, w in items)
    assert abs(tot - 1.0) < 1e-6, f"Weights must sum to 1.0, got {tot}"
    return items


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Output submission name (must start with v090_)")
    ap.add_argument("--spec", required=True, help="Comma-separated file.parquet:weight pairs summing to 1.0")
    ap.add_argument("--notes", default="")
    ap.add_argument("--dry-run", action="store_true", help="Compute diagnostics without writing parquet/config")
    a = ap.parse_args()
    assert a.name.startswith("v090_"), f"Output name must start with v090_: {a.name}"

    items = parse_spec(a.spec)
    samp = pl.read_parquet(SAMPLE_PATH, columns=["feed_id", "item_id"]).with_row_index("sample_row")
    assert samp.height == 2_904_806

    fid_nn = np.load(NN / "test/feed_id.npy").astype(np.int32)
    m_nn = np.load(NN / "test/m.npy").astype(np.int32)
    ts_nn = np.load(NN / "test/timestamp.npy").astype(np.int64)
    iid_nn = np.load(NN / "test/item_id.npy").astype(np.int32)
    pub_feed_mask_nn = ts_nn <= np.quantile(ts_nn, 0.30)

    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))

    meta_df = pl.DataFrame({
        "feed_id": np.repeat(fid_nn, m_nn),
        "item_id": iid_nn,
        "hits_t": (hits_t > 0.5),
        "neg_t": (neg_t_eff > 0.5),
        "is_pub": np.repeat(pub_feed_mask_nn, m_nn),
    })
    base = samp.join(meta_df, on=["feed_id", "item_id"], how="inner")

    # Always join LIVE for tie-break and agreement audit
    live_sub = pl.read_parquet(LIVE_PATH, columns=["feed_id", "item_id", "score"]).rename({"score": "__LIVE__"})
    base = base.join(live_sub, on=["feed_id", "item_id"], how="inner")

    for stem, p, _ in items:
        sub = pl.read_parquet(p, columns=["feed_id", "item_id", "score"]).rename({"score": stem})
        base = base.join(sub, on=["feed_id", "item_id"], how="inner")
        assert base.height == 2_904_806 and base[stem].null_count() == 0 and base[stem].is_finite().all()

    base = base.sort(["feed_id", "sample_row"])
    fids = base["feed_id"].to_numpy()
    boundaries = np.r_[0, np.flatnonzero(fids[1:] != fids[:-1]) + 1, len(fids)]
    feed_starts = boundaries[:-1]
    feed_sizes = np.diff(boundaries)
    is_pub_feed = base["is_pub"].to_numpy()[feed_starts]
    hits_mask = base["hits_t"].to_numpy()
    neg_mask = base["neg_t"].to_numpy()
    pub_row_mask = base["is_pub"].to_numpy()

    live_z, live_rn, live_t1 = compute_rankit_and_ranks(base, "__LIVE__", feed_starts, feed_sizes)

    blend = np.zeros(len(live_z), dtype=np.float64)
    for stem, _, w in items:
        z, rn, t1 = compute_rankit_and_ranks(base, stem, feed_starts, feed_sizes)
        sp = mean_per_feed_spearman(rn, live_rn, feed_starts, feed_sizes)
        t1a = 100.0 * float(np.mean(t1 == live_t1))
        print(f"  [COMP] {stem:32s} w={w:.3f} | vs LIVE: spear={sp:.5f}, top1={t1a:.2f}%", flush=True)
        blend += w * z

    blend = blend + 100.0 * hits_mask.astype(np.float64) + 1e-6 * live_z
    tmp = base.select(["feed_id", "item_id", "sample_row"]).with_columns(pl.Series("raw", blend))
    tmp = tmp.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    )

    n_ties = int(tmp.group_by("feed_id").agg((pl.len() - pl.col("score").n_unique()).alias("ties"))["ties"].sum())
    assert n_ties == 0, f"Found {n_ties} within-feed ties!"
    sc_sorted = tmp["score"].to_numpy()
    h_rank1 = int((sc_sorted[hits_mask] == 1.0).sum())
    h_pub_rank1 = int((sc_sorted[hits_mask & pub_row_mask] == 1.0).sum())
    neg_mean = float(sc_sorted[neg_mask].mean())
    assert h_rank1 == 108 and h_pub_rank1 == 58 and neg_mean < 0.08, f"Override check failed: h1={h_rank1}, pub={h_pub_rank1}, neg={neg_mean}"

    rn_cand = tmp.select(pl.col("score").rank(method="average").over("feed_id").alias("r"))["r"].to_numpy() / np.repeat(feed_sizes.astype(np.float64), feed_sizes)
    cand_t1 = np.array([st + int(np.argmax(sc_sorted[st : st + sz])) for st, sz in zip(feed_starts, feed_sizes)], dtype=np.int64)
    sp_live = mean_per_feed_spearman(rn_cand, live_rn, feed_starts, feed_sizes)
    t1_live = 100.0 * float(np.mean(cand_t1 == live_t1))
    t1_pub = 100.0 * float(np.mean(cand_t1[is_pub_feed] == live_t1[is_pub_feed]))
    t1_prv = 100.0 * float(np.mean(cand_t1[~is_pub_feed] == live_t1[~is_pub_feed]))
    assert t1_live >= 90.0, f"RE-PLAN TRIGGER: top1_agree vs LIVE = {t1_live:.2f}% (<90%)!"

    print(
        f"[BLEND {a.name}] vs LIVE: spear={sp_live:.6f} top1={t1_live:.2f}% (pub={t1_pub:.2f}%, prv={t1_prv:.2f}%) | "
        f"hits={h_rank1}/108 (pub {h_pub_rank1}/58) neg_mu={neg_mean:.4f} ties={n_ties}",
        flush=True,
    )

    if a.dry_run:
        print(f"[DRY-RUN COMPLETE in {time.time()-t0:.1f}s]", flush=True)
        return

    out_p = SUB_DIR / f"{a.name}.parquet"
    assert not out_p.exists(), f"Refusing to overwrite {out_p}!"
    sub_out = tmp.sort("sample_row").select(["feed_id", "item_id", "score"])
    check = validate_submission(sub_out, SAMPLE_PATH)
    sub_out.write_parquet(out_p, compression="zstd")
    sha = sha256_file(out_p)
    cfg = {
        "name": a.name,
        "method": "general_rankit_blend",
        "notes": a.notes,
        "weights": {stem: w for stem, _, w in items},
        "component_files": {stem: str(p) for stem, p, _ in items},
        "submission_path": str(out_p),
        "sha256": sha,
        "size_mb": round(out_p.stat().st_size / 1e6, 2),
        "validation": check,
        "override_audit": {"hits_rank1": h_rank1, "hits_pub_rank1": h_pub_rank1, "mean_score_neg": round(neg_mean, 5), "within_feed_ties": n_ties},
        "vs_LIVE_0.40386": {"mean_per_feed_spearman": round(sp_live, 6), "top1_agree_all_pct": round(t1_live, 3), "top1_agree_pub_pct": round(t1_pub, 3), "top1_agree_prv_pct": round(t1_prv, 3)},
    }
    (CFG_DIR / f"{a.name}.json").write_text(json.dumps(cfg, indent=2))
    print(f"[SAVED] {out_p} ({cfg['size_mb']} MB, sha={sha[:12]}...) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
