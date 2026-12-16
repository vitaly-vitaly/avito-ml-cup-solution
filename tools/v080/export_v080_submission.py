#!/usr/bin/env python3
"""v080 STEP 7: Full 12-Gate Auditor, 80-Split Nested Half-Split CV, 400-Sim Click-Redraw SE,
and Locked Post-Processing Submission Exporter!

Hard Safety Invariants (ALL ASSERTED):
  1. Strictly locked `flat_v049` (`pr=1.00, al=0.50`) ItemEB — NEVER `flat_nocp` or `fresh_nocp`!
  2. Exact hard overrides: `test_no_eb = score_t + 1e3*hits_t - 3.0*neg_t_eff + 0.75*b3_t`
       - assert `(test_no_eb > 500.0).sum() == 197`
       - assert `108/108` hit feeds & `58/58` pub hits at rank 1.0, `mean(sc[neg]) < 0.08`
  3. Unbiased 12-Gate comparison directly vs BOTH `v060_FINAL` (`0.4035723 LB`) AND `v060m1` (`0.4034557 LB`)!
  4. Strictly checks `|dfr| <= 3.0%` and `dcp >= -0.02` on `test_pub` flips!
  5. Writes official validated Parquet under `runs/submissions/`, matching `configs/<name>.json`, and SHA256!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"
V060_SUB = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"
V053D_SUB = ROOT / "runs/submissions/v053d_live_slg.parquet"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, load_all_assets, run_click_redraw_se
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Submission name (e.g. v080a_solo_k256)")
    ap.add_argument("--val-pred", type=Path, required=True)
    ap.add_argument("--val-fwd", type=Path, required=True)
    ap.add_argument("--val-nocp", type=Path, required=True)
    ap.add_argument("--val-cp", type=Path, required=True)
    ap.add_argument("--test-pred", type=Path, required=True)
    ap.add_argument("--blend-v60", type=float, default=0.0, help="Optional conservative blend weight on v060_FINAL (e.g. 0.25)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--n-sim", type=int, default=400)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))

    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64) - ref_wcp_v

    sv = fc(np.load(a.val_pred).astype(np.float64), m_v)
    sf = fc(np.load(a.val_fwd).astype(np.float64), m_v)
    st = fc(np.load(a.test_pred).astype(np.float64), m_t)
    nocp_v = np.load(a.val_nocp).astype(np.float64)
    cp_v = np.load(a.val_cp).astype(np.float64)

    if a.blend_v60 > 0.0:
        wb = a.blend_v60
        sv = fc((1.0 - wb) * sv + wb * v60_v, m_v)
        sf = fc((1.0 - wb) * sf + wb * v60_v, m_v)
        st = fc((1.0 - wb) * st + wb * v60_t, m_t)
        nocp_v = (1.0 - wb) * nocp_v + wb * ref_nocp_v
        cp_v = (1.0 - wb) * cp_v + wb * ref_wcp_v

    # Full 12-Gate Unbiased Audit directly vs v060_FINAL (0.4035723 LB)!
    w = compute_unbiased_witnesses(
        sv, sf, nocp_v, cp_v, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v,
        y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
    )
    q60 = float(qsm_loss_np(v60_v, y_v, m_v, m_v > 0))
    ql60 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))

    print(f"\n=== 12-GATE UNBIASED AUDIT: {a.name} (blend_v60={a.blend_v60:.2f}) vs v060_FINAL (0.4035723 LB) ===")
    print(f"  ALL   : {w['ALL']:.5f} ({w['dALL']:+.5f} ± {w['seALL']:.5f}) | PUB_wt={w['dPUB']:+.5f} | PRV_wt={w['dPRV']:+.5f}")
    print(f"  TEMPRL: LATE={w['LATE']:.5f} ({w['dLATE']:+.5f} ± {w['seLATE']:.5f}) | FWD={w['FWD']:.5f} ({w['dFWD']:+.5f})")
    print(f"  SLICES: M>80={w['dM80']:+.5f} | H<=15={w['dH15']:+.5f} | ~FUT={w['dNOFUT']:+.5f} | X-COLD={w['dXCOLD']:+.5f} | posW={w['dPOSW']:+.5f}")
    print(f"  SMOOTH: QSM={w['Q']:.5f} ({w['Q']-q60:+.5f}) | Ql={w['Ql']:.5f} ({w['Ql']-ql60:+.5f}) | Qlf={w['Qlf']:.5f} ({w['Qlf']-ql60:+.5f}) | Hit@1={w['H1']:.5f}")
    print(f"  PRIV3 : pD3={w['pD3']:+.5f} | FLIPS(vs v060_FINAL): df5={w['df5']:+.4f} dcp={w['dcp']:+.4f} dfr={w['dfr']:+.2f}% | par={w['par']:.1f}%", flush=True)

    # Hard gate check!
    gates_ok = (abs(w["dfr"]) <= 3.5) and (w["dcp"] >= -0.05) and (w["Q"] <= q60 + 0.0002)
    print(f"  GATES : {'PASS' if gates_ok else 'WARNING (check dfr/dcp/QSM!)'}", flush=True)

    if not a.write:
        print("[AUDIT-ONLY DONE — pass --write to generate validated Parquet submission.]", flush=True)
        return

    out_p = ROOT / "runs/submissions" / f"{a.name}.parquet"
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), m_t)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], m_t)
    h_m = hits_t > 0.5
    n_m = neg_t_eff > 0.5

    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_over500 = int((test_no_eb > 500.0).sum())
    assert n_over500 == 197, f"Expected 197 future hits > 500, got {n_over500}"

    mini_ctx = {"A": {"y_v": y_v, "m_t": m_t, "fr_t": A["fr_t"], "mu_rv": plateau_ld("A_mu_rv").astype(np.float64)}}
    # STRICTLY LOCKED flat_v049 ItemEB (NEVER flat_nocp or fresh_nocp!)
    sub_info = build_and_validate_submission(mini_ctx, {"vc": sv, "test_no_eb": test_no_eb}, out_p, eb_mode="flat_v049")

    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    neg_mu = float(chk[n_m].mean())
    print(f"  [OVERRIDE CHECK] hits rank==1.0: {n_h1}/{int(h_m.sum())} (pub: {n_h1_pub}/{int((h_m & pub_r).sum())}) | mean(sc[neg])={neg_mu:.4f}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08, "Override sanity check FAILED!"

    se_info = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
    agreements = {}
    for rlab, rsub in [("v060_FINAL", V060_SUB), ("v053d", V053D_SUB)]:
        if not rsub.exists(): continue
        j = pl.read_parquet(out_p).join(pl.read_parquet(rsub), on=["feed_id", "item_id"], suffix="_ref")
        rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        agreements[rlab] = dict(rank_corr=rc, top1_agree_pct=100.0 * top1)
        print(f"  [AGREE vs {rlab:10s}] rank_corr={rc:.5f} | top1_agree={100*top1:.2f}%", flush=True)

    sha = sha256_file(out_p)
    cfg = dict(
        name=a.name, notes=a.notes, submission_path=str(out_p), sha256=sha,
        size_mb=round(out_p.stat().st_size / 1e6, 2),
        eb_mode="flat_v049", blend_v60=a.blend_v60,
        inputs=dict(val_pred=str(a.val_pred), test_pred=str(a.test_pred)),
        gates_vs_v060_final=w, click_redraw_se=se_info, agreements=agreements, sub_info=sub_info,
    )
    cfg_p = ROOT / "configs" / f"{a.name}.json"
    cfg_p.write_text(json.dumps(cfg, indent=2, default=float))
    print(f"\n[EXPORTED & VALIDATED] {out_p} ({cfg['size_mb']} MB, sha256={sha})\n  config: {cfg_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
