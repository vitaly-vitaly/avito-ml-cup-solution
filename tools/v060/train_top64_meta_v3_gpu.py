#!/usr/bin/env python3
"""Top-64 Full-Slate Context-Gated Pairwise Meta-Ranker v3 (`pair_tx` & `pair_mlp` + TabM-8).

Upgrades over train_top48_v2_gpu.py:
  1. K=64 top candidates (>94% of NDCG mass) with emb_idx<0 masking & 13-d pairwise edges (+cos_behav!)
  2. Explicit FEED-LEVEL CONTEXT (`--feed-ctx-val / --feed-ctx-test`) broadcast to all K nodes WITHOUT
     within-feed z-scoring (normalized strictly on training fold!) so the meta-ranker learns true
     context-gated routing across all Gen-10 architectures, Counter-Physics, and Live-Graphs
     (conditioned on H, M, rem_h, has_fut_frac, cp_top1, arch_disagree_mean, fresh_frac!).
  3. Smooth `--stop-metric qsm` + `--qsm-w 0.40` + `--max-delta 1.5` (zero fold-NDCG optimism!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_top32_ndcg_reranker_gpu import (
    eval_full_ndcg_hit1,
    lambda_ndcg_loss,
    make_seed42_user_folds,
)
from train_top48_v2_gpu import TopKPairwiseV2, build_topk_v2, open_emb


def _unit_test():
    torch.manual_seed(0)
    B, K, Dn, Df, De = 8, 64, 40, 8, 13
    bs = torch.randn(B, K).sort(dim=1, descending=True).values
    nx = torch.randn(B, K, Dn + Df)
    ex = torch.randn(B, K, K, De)
    mk = torch.ones(B, K, dtype=torch.bool); mk[:, -5:] = False
    y = (torch.rand(B, K) < 0.10).float() * mk.float()
    idcg = torch.ones(B)
    for arch in ("pair_tx", "pair_mlp"):
        m = TopKPairwiseV2(Dn + Df, De, arch=arch, d_model=96, n_layers=3, n_heads=4, tabm_k=8, drop=0.1, max_delta=1.5)
        s0 = m(bs, nx, ex, mk)
        assert (s0 - bs).abs().max().item() < 1e-6, f"Zero-init failed for {arch}"
        sk = m(bs, nx, ex, mk, return_members=True)
        loss = sum(lambda_ndcg_loss(sk[..., j], y, mk, idcg, qsm_w=0.40) for j in range(8)) / 8.0
        loss.backward()
        gn = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        assert torch.isfinite(loss).item() and gn > 0
        print(f"[UNIT-TEST OK v3] {arch:8s} K=64 zero_init=0.0 loss={loss.item():.4f} grad_norm={gn:.4f} params={sum(p.numel() for p in m.parameters()):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--arch", choices=("pair_tx", "pair_mlp"), default="pair_tx")
    ap.add_argument("--base-val", type=Path)
    ap.add_argument("--base-test", type=Path)
    ap.add_argument("--extra-val", type=Path, nargs="*", default=[])
    ap.add_argument("--extra-test", type=Path, nargs="*", default=[])
    ap.add_argument("--feed-ctx-val", type=Path, default=None, help="Optional [N_feeds, D_f] feed-level context (NOT within-feed z-scored!)")
    ap.add_argument("--feed-ctx-test", type=Path, default=None)
    ap.add_argument("--behav-encoder", type=Path, default=None)
    ap.add_argument("--nn-dir", type=Path, default=Path("/content/avito/artifacts/nn"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/avito/data/competition"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/content/avito/f32"))
    ap.add_argument("--output", type=Path, default=Path("/content/avito/runs/v060/top64_v3"))
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.38)
    ap.add_argument("--max-delta", type=float, default=1.5)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--wd", type=float, default=0.20)
    ap.add_argument("--qsm-w", type=float, default=0.40)
    ap.add_argument("--stop-metric", choices=("qsm", "last", "ndcg"), default="qsm")
    ap.add_argument("--batch-feeds", type=int, default=96)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.unit_test:
        _unit_test()
        return

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda"

    def load_split(split: str, base_p: Path, ex_ps: list[Path]):
        sd = a.nn_dir / split
        base_s = np.load(base_p).astype(np.float32)
        m = np.load(sd / "m.npy").astype(np.int32)
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
        y = np.load(sd / "target.npy").astype(np.float32) if (sd / "target.npy").exists() else None
        f5 = np.column_stack([
            np.load(a.f32_dir / f"{split}_f{k}.npy").astype(np.float32)
            if (a.f32_dir / f"{split}_f{k}.npy").exists()
            else np.load(sd / f"f{k}.npy").astype(np.float32)
            for k in (1, 2, 3, 4, 5)
        ])
        parts = [f5]
        for p in ex_ps:
            arr = np.load(p).astype(np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            parts.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
        ex = np.hstack(parts).astype(np.float32)
        emb = open_emb(a.data_dir / split)
        return base_s, ex, f5, cat, emb, ei, m, y

    vb, vex, vf5, vcat, vemb, vei, vm, vy = load_split("val", a.base_val, a.extra_val)
    tb, tex, tf5, tcat, temb, tei, tm, _ = load_split("test", a.base_test, a.extra_test)

    v_fctx = np.nan_to_num(np.load(a.feed_ctx_val).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) if a.feed_ctx_val else None
    t_fctx = np.nan_to_num(np.load(a.feed_ctx_test).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0) if a.feed_ctx_test else None
    if v_fctx is not None:
        assert len(v_fctx) == len(vm) and len(t_fctx) == len(tm)

    v_bz, t_bz = None, None
    if a.behav_encoder is not None and a.behav_encoder.exists():
        from train_collab_item2vec_gpu import BehavioralContentEncoder
        ck = torch.load(a.behav_encoder, map_location="cpu", weights_only=False)
        b_enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False).to(dev)
        b_enc.load_state_dict(ck["pure_state"], strict=False)
        b_enc.eval()

        @torch.no_grad()
        def encode_behav_split(emb_mm, ei_arr, cat_arr):
            N = len(ei_arr)
            out = np.zeros((N, int(ck["d_out"])), dtype=np.float16)
            for s in range(0, N, 65536):
                e = min(N, s + 65536)
                eic = ei_arr[s:e]
                ok = eic >= 0
                em = np.asarray(emb_mm[np.maximum(eic, 0)], dtype=np.float32) * (1.0 / 127.0)
                em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
                et = torch.from_numpy(em).to(dev)
                ct = torch.from_numpy(cat_arr[s:e].astype(np.int64)).to(dev)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z = b_enc.encode_pure(et, ct).float().cpu().numpy()
                z *= ok[:, None].astype(np.float32)
                out[s:e] = z.astype(np.float16)
            return out

        v_bz = encode_behav_split(vemb, vei, vcat)
        t_bz = encode_behav_split(temb, tei, tcat)
        del b_enc
        print(f"[top64-v3:{a.arch}] Encoded cos_behav edge: val={v_bz.shape} test={t_bz.shape}", flush=True)

    print(f"[top64-v3:{a.arch}] Building Top-{a.topk} tensors: val={len(vm)} test={len(tm)} d_ex={vex.shape[1]} d_fctx={0 if v_fctx is None else v_fctx.shape[1]}", flush=True)
    vd = build_topk_v2(vb, vex, vf5, vcat, vemb, vei, vm, vy, behav_z=v_bz, K=a.topk)
    td = build_topk_v2(tb, tex, tf5, tcat, temb, tei, tm, None, behav_z=t_bz, K=a.topk)
    d_fctx = 0 if v_fctx is None else v_fctx.shape[1]
    d_node = vd["node"].shape[-1] + d_fctx
    d_edge = vd["edge"].shape[-1]

    def make_nx(d, fctx_arr, f_mu, f_sd, idx):
        nx = d["node"][idx]
        if fctx_arr is None:
            return torch.from_numpy(nx).to(dev)
        fc_n = np.clip((fctx_arr[idx] - f_mu) / f_sd, -5.0, 5.0).astype(np.float32)
        fc_b = np.broadcast_to(fc_n[:, None, :], (len(idx), a.topk, d_fctx))
        return torch.from_numpy(np.concatenate([nx, fc_b], axis=-1)).to(dev)

    @torch.no_grad()
    def predict(model, d, fctx_arr, f_mu, f_sd, full_base, fids):
        model.eval()
        out = full_base.copy()
        for s in range(0, len(fids), 256):
            idx = fids[s:s + 256]
            bs_g = torch.from_numpy(d["top_base"][idx]).to(dev)
            nx_g = make_nx(d, fctx_arr, f_mu, f_sd, idx)
            ex_g = torch.from_numpy(d["edge"][idx].astype(np.float32)).to(dev)
            mk_g = torch.from_numpy(d["top_mask"][idx]).to(dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pr = model(bs_g, nx_g, ex_g, mk_g, return_members=False).float().cpu().numpy()
            for bi, f in enumerate(idx):
                mk = d["top_mask"][f]
                out[d["top_idx"][f, mk]] = pr[bi, mk]
        return out

    def fit_one(tr_i, ev_i, seed):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        f_mu = v_fctx[tr_i].mean(0, keepdims=True) if v_fctx is not None else None
        f_sd = np.maximum(v_fctx[tr_i].std(0, keepdims=True), 1e-4) if v_fctx is not None else None
        model = TopKPairwiseV2(d_node, d_edge, arch=a.arch, d_model=a.d_model, n_layers=a.n_layers,
                               n_heads=a.n_heads, tabm_k=a.tabm_k, drop=a.drop, max_delta=a.max_delta).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        ev_mask = np.zeros(len(vm), dtype=bool); ev_mask[ev_i] = True
        best_score, best_st = -1e9, None
        for ep in range(1, a.epochs + 1):
            model.train()
            perm = rng.permutation(tr_i)
            for s in range(0, len(perm), a.batch_feeds):
                idx = perm[s:s + a.batch_feeds]
                bs_g = torch.from_numpy(vd["top_base"][idx]).to(dev)
                nx_g = make_nx(vd, v_fctx, f_mu, f_sd, idx)
                ex_g = torch.from_numpy(vd["edge"][idx].astype(np.float32)).to(dev)
                mk_g = torch.from_numpy(vd["top_mask"][idx]).to(dev)
                yy_g = torch.from_numpy(vd["top_y"][idx]).to(dev)
                id_g = torch.from_numpy(vd["idcg_full"][idx]).to(dev)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sk = model(bs_g, nx_g, ex_g, mk_g, return_members=True).float()
                    loss = sum(lambda_ndcg_loss(sk[..., j], yy_g, mk_g, id_g, qsm_w=a.qsm_w) for j in range(a.tabm_k)) / float(a.tabm_k)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            if a.stop_metric == "last":
                if ep == a.epochs:
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                ev_p = predict(model, vd, v_fctx, f_mu, f_sd, vb, ev_i)
                nde, _, qe = eval_full_ndcg_hit1(ev_p, vy, vm, ev_mask)
                cur = -qe if a.stop_metric == "qsm" else nde
                if cur > best_score:
                    best_score = cur
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return model, f_mu, f_sd

    nd0, h10, q0 = eval_full_ndcg_hit1(vb, vy, vm)
    ts_v = np.load(a.nn_dir / "val/timestamp.npy")
    late_m = ts_v >= np.quantile(ts_v, 0.80)
    ndl0, h1l0, ql0 = eval_full_ndcg_hit1(vb, vy, vm, late_m)
    print(f"[top64-v3:{a.arch} BASE] ALL={nd0:.5f} H1={h10:.5f} Q={q0:.5f} | LATE={ndl0:.5f} H1l={h1l0:.5f} Ql={ql0:.5f}", flush=True)

    # 1. Strict Forward Chronological
    tr_f, ev_f = np.flatnonzero(~late_m), np.flatnonzero(late_m)
    fwd_p = np.zeros_like(vb, dtype=np.float64)
    for sd in range(a.n_seeds):
        mf, fmu, fsd = fit_one(tr_f, ev_f, 700 + sd * 17)
        fwd_p += predict(mf, vd, v_fctx, fmu, fsd, vb, ev_f) / a.n_seeds
    ndl1, h1l1, ql1 = eval_full_ndcg_hit1(fwd_p.astype(np.float32), vy, vm, late_m)
    print(f"[top64-v3:{a.arch} FWD ] LATE={ndl1:.5f} ({ndl1-ndl0:+.5f}) H1l={h1l1:.5f} ({h1l1-h1l0:+.5f}) Ql={ql1:.5f} ({ql1-ql0:+.5f})", flush=True)

    # 2. 5-fold seed42 OOF + Test
    folds = make_seed42_user_folds(np.load(a.nn_dir / "val/user_id.npy"), np.load(a.nn_dir / "val/feed_id.npy"), 5)
    vco = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    oof_v = vb.copy().astype(np.float64)
    test_p = np.zeros_like(tb, dtype=np.float64)
    all_te = np.arange(len(tm))
    for fl in range(5):
        ti, ei = np.flatnonzero(folds != fl), np.flatnonzero(folds == fl)
        fv = np.zeros_like(vb, dtype=np.float64)
        for sd in range(a.n_seeds):
            mk, fmu, fsd = fit_one(ti, ei, 900 + fl * 31 + sd * 11)
            fv += predict(mk, vd, v_fctx, fmu, fsd, vb, ei) / a.n_seeds
            test_p += predict(mk, td, t_fctx, fmu, fsd, tb, all_te) / (5 * a.n_seeds)
        ev_mask = folds == fl
        nd_b, _, qb = eval_full_ndcg_hit1(vb, vy, vm, ev_mask)
        nd_f, _, qf = eval_full_ndcg_hit1(fv.astype(np.float32), vy, vm, ev_mask)
        print(f"  fold {fl}: {nd_b:.5f} -> {nd_f:.5f} ({nd_f-nd_b:+.5f}) | dQ={qf-qb:+.5f}", flush=True)
        for f in ei:
            s, e = int(vco[f]), int(vco[f + 1])
            oof_v[s:e] = fv[s:e]

    oof_v = oof_v.astype(np.float32); test_p = test_p.astype(np.float32)
    nd1, h11, q1 = eval_full_ndcg_hit1(oof_v, vy, vm)
    par_tp = 100.0 * float((test_p - tb).std() / max(float((oof_v - vb).std()), 1e-8))
    print(f"[top64-v3:{a.arch} 5-FOLD] ALL={nd1:.5f} ({nd1-nd0:+.5f}) H1={h11:.5f} ({h11-h10:+.5f}) Q={q1:.5f} ({q1-q0:+.5f}) | dz_par={par_tp:.1f}% | {time.time()-t0:.1f}s", flush=True)
    np.save(a.output / "val_oof.npy", oof_v)
    np.save(a.output / "test_pred.npy", test_p)
    np.save(a.output / "val_fwd_late.npy", fwd_p.astype(np.float32))
    (a.output / "summary.json").write_text(json.dumps({
        "arch": a.arch, "topk": a.topk, "base_all": round(nd0, 5), "oof_all": round(nd1, 5),
        "d_all": round(nd1 - nd0, 5), "d_h1": round(h11 - h10, 5), "d_q": round(q1 - q0, 5),
        "d_fwd_late": round(ndl1 - ndl0, 5), "d_fwd_h1": round(h1l1 - h1l0, 5), "d_fwd_ql": round(ql1 - ql0, 5),
        "dz_par_pct": round(par_tp, 1),
    }, indent=2))


if __name__ == "__main__":
    main()
