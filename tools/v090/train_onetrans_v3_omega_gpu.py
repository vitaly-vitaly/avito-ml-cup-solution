#!/usr/bin/env python3
"""v090 FLAGSHIP ARCHITECTURE #4: `OneTrans-v3-Omega` (Unified Single-Stream [User, Hist, Cand] Co-Attention + Innovation #1 + God-Teacher)!

Upgrades `OneTransUnifiedV2Ranker` with EVERY verified v090 breakthrough:
  1. Exact 2D `delta_end[M, dist]` (ALL feeds) + `p_rand_v2 * b_pos[rk]` (RAND only, `M<50` restored!).
  2. Exact per-batch feed-mean (`/ w_feed.sum()`) + `M^0.25` test-shift reweighting (kills 5.7x M>160 suppression!).
  3. Exact `1/IDCG(K)` + 239k Train Hindsight Soft Positives + Vectorized O(B*P*M*K) Within-Cat `NDCG-Loss2++`!
  4. Privileged LOO God-Teacher (`v090_god_teacher_fp16`) with WSD-annealed `tw: 0.55 -> 0.25`!
  5. Clean NorMuon (`wd=0` on TabM/PLR/emb, `min_dim>=32`) + bit-exact fp32 `ExactF32FastSplit`!
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule
from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    ExplorationStream,
    compute_dense_stats,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import gather_hist_items
from tools.v080.gpu.train_onetrans_v2_gpu import ExactF32FastSplit, OneTransUnifiedV2Ranker
from tools.v090.v090_losses import (
    build_clean_normuon_adamw,
    compute_deconf_offset,
    compute_feed_weights,
    deconf_idcg_listwise_loss,
    fast_within_cat_ndcg_loss2pp_members,
    make_idcg_lut,
    mean_kd_loss,
    mean_prod_order_aux_loss,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--view", default="full_g16")
    ap.add_argument("--foundation-ckpt", type=Path, required=True)
    ap.add_argument("--behav-ckpt", type=Path, required=True)
    ap.add_argument("--deconf-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--hindsight-rows", type=Path, default=None)
    ap.add_argument("--hs-weight", type=float, default=0.25)
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data/competition")
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, default=None)
    ap.add_argument("--phi-npz", type=Path, default=ROOT / "runs/v042/f5_physics.npz")
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--tw-start", type=float, default=0.55)
    ap.add_argument("--tw-end", type=float, default=0.25)
    ap.add_argument("--teacher-temp", type=float, default=1.02)
    ap.add_argument("--ndcg-w", type=float, default=0.12)
    ap.add_argument("--m-pow", type=float, default=0.25)
    ap.add_argument("--end-alpha", type=float, default=0.85)
    ap.add_argument("--pos-alpha", type=float, default=0.90)
    ap.add_argument("--next-w", type=float, default=0.06)
    ap.add_argument("--pos-w-start", type=float, default=0.35)
    ap.add_argument("--pos-w-end", type=float, default=0.08)
    ap.add_argument("--d-model", type=int, default=320)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--n-cross", type=int, default=3)
    ap.add_argument("--n-unified", type=int, default=4)
    ap.add_argument("--max-hist-uni", type=int, default=64)
    ap.add_argument("--tabm-k", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--st-drop", type=float, default=0.25)
    ap.add_argument("--xp-drop", type=float, default=0.20)
    ap.add_argument("--epochs", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.25)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--rand-cd-rate", type=float, default=0.04)
    ap.add_argument("--max-cand", type=int, default=16384)
    ap.add_argument("--max-feeds", type=int, default=384)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=9401)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    g16_tr = a.g16_dir if ("g16" in a.view and a.g16_dir is not None and a.g16_dir.exists()) else None

    deconf = np.load(a.deconf_npz)
    delta_end_g = torch.from_numpy(deconf["delta_end"].astype(np.float32)).to(dev)
    b_pos_g = torch.from_numpy(deconf["b_pos"].astype(np.float32)).to(dev)
    idcg_lut = make_idcg_lut(dev)

    tr = ExactF32FastSplit("train", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, g16_tr, dev, storage="cpu")
    val = ExactF32FastSplit("val", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, g16_tr, dev, storage="cpu")
    test = ExactF32FastSplit("test", a.view, a.nn_dir, a.data_dir, a.hfeat_dir, a.f32_dir, g16_tr, dev, storage="cpu")

    p_rand = np.clip(np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0), 0.0, 1.0)
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero(p_rand > 0.5)
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    hs_mask_cpu = None
    if a.hindsight_rows is not None and a.hindsight_rows.exists() and a.hs_weight > 0.0:
        hs_rows = np.load(a.hindsight_rows).astype(np.int64)
        hs_mask_cpu = torch.zeros(tr.n_cand, dtype=torch.bool)
        hs_mask_cpu[torch.from_numpy(hs_rows)] = True

    tr_hist_item = tr_hist_off = tr_hist_len = None
    if a.next_w > 0.0:
        tr_hist_item = np.load(a.nn_dir / "train/history__item_id.npy", mmap_mode="r")
        tr_hist_len = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
        tr_hist_off = np.r_[0, np.cumsum(tr_hist_len[:-1], dtype=np.int64)]

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
    fck = torch.load(a.foundation_ckpt, map_location="cpu", weights_only=False) if a.foundation_ckpt.exists() else None
    d_hist = int(fck["cfg"]["d_model"]) if fck is not None else 512
    n_hl = int(fck["cfg"]["n_layers"]) if fck is not None else 6
    d_behav = int(torch.load(a.behav_ckpt, map_location="cpu", weights_only=False)["d_out"]) if a.behav_ckpt.exists() else 256

    model = OneTransUnifiedV2Ranker(
        view_name=a.view, d_model=a.d_model, n_heads=a.n_heads, d_hist=d_hist, n_history_layers=n_hl,
        d_behav=d_behav, n_cross=a.n_cross, n_unified_layers=a.n_unified, tabm_k=a.tabm_k,
        dropout=a.dropout, st_drop=a.st_drop, xp_drop=a.xp_drop, max_hist_uni=a.max_hist_uni, phi_knots=phi_knots,
    ).to(dev)
    if fck is not None:
        model.foundation.load_state_dict(fck["state"], strict=True)
    model.attach_behav_encoder(a.behav_ckpt, dev)

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    mu, sd = compute_dense_stats(tr, model, all_feeds, n_batches=80, seed=a.seed)
    model.set_dense_scaling(mu, sd)

    opts = build_clean_normuon_adamw(model, learning_rate=a.lr, weight_decay=0.02, found_lr_mult=a.found_lr_mult)
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[OneTrans-v3-Omega] view={a.view} d={a.d_model} L_uni={a.n_unified} total={total_steps:,} params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0; long_v = val.feed_sizes > 160; short_v = val.feed_sizes < 50
    rng = np.random.default_rng(a.seed)
    best_ndcg, best_qsm = -1.0, 999.0
    log = []; step = 0; loss_acc = 0.0; n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = float(qsm_loss_np(vs, val.targets, val.feed_sizes, all_v))
        ql = float(qsm_loss_np(vs, val.targets, val.feed_sizes, late_v))
        rec = dict(
            tag=tag, step=step, ep=round(step / steps_per_ep, 2),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6),
            m_lt50=round(float(nd[short_v].mean()), 6), m_gt160=round(float(nd[long_v].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        mark = ""
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]; mark += " *ND"
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_split(model, test))
        if qa < best_qsm:
            best_qsm = qa; mark += " *QSM"
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            st = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
            torch.save({"arch": "onetrans_v2", "cfg": model.cfg, "state": st, "step": step, "log": log}, a.output / "best_qsm.pt")
        print(
            f"  [{tag:5s}] st={step:5d} ep={rec['ep']:.2f} | ALL={rec['val']:.5f} LA={rec['late']:.5f} "
            f"M<50={rec['m_lt50']:.5f} M>160={rec['m_gt160']:.5f} | Q={qa:.5f} Ql={ql:.5f} ({rec['mins']:.1f}m){mark}",
            flush=True,
        )
        (a.output / "log.json").write_text(json.dumps(log, indent=2))

    def batch_stream():
        s_l = 0
        while s_l < total_steps:
            for bf in plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng):
                if s_l >= total_steps: break
                if sched.in_cooldown(s_l) and expl.should_replace(): bf = expl.next_batch()
                bf_arr = np.asarray(bf, dtype=np.int64)
                b = tr.gather(bf_arr, with_positions=True)
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                hs_m = hs_mask_cpu[b["cand_row"].cpu()].to(dev, non_blocking=True) if hs_mask_cpu is not None else None
                h_items = gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev) if tr_hist_item is not None else None
                yield b, t_sc, hs_m, h_items
                s_l += 1

    q: queue.Queue = queue.Queue(maxsize=3); stop_ev = threading.Event(); err_box: list[BaseException] = []
    def producer():
        try:
            for it in batch_stream():
                if stop_ev.is_set(): break
                q.put(it)
        except BaseException as e: err_box.append(e)
        finally: q.put(None)
    th = threading.Thread(target=producer, daemon=True); th.start()
    model.train()

    while True:
        item = q.get()
        if item is None: break
        b, t_sc, hs_m, h_items = item
        base_lr = sched.lr(step)
        for o in opts:
            for g in o.param_groups: g["lr"] = base_lr * g.get("lr_mult", 1.0)
        tw_cur = a.tw_start if step < sched.cooldown_start else (a.tw_end + 0.5 * (a.tw_start - a.tw_end) * (1.0 + math.cos(math.pi * min(1.0, (step - sched.cooldown_start) / max(1, total_steps - sched.cooldown_start)))))
        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            out = model(b, dense, with_position_scores=True, return_members=True, hist_item_for_aux=h_items)
        sc, psc, l_next = (out[0], out[1], out[2]) if h_items is not None else (out[0], out[1], None)

        mask = b["cand_mask"]; tgt = b["target"]; cat = b["cand_cat"]
        w_feed = compute_feed_weights(mask, tgt, m_pow=a.m_pow)
        deconf_off = compute_deconf_offset(b["position"], mask, b["domain_mix"][:, 1], delta_end_g, b_pos_g, a.end_alpha, a.pos_alpha)
        t_prob = torch.softmax((t_sc / a.teacher_temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()
        sc_ck = sc + deconf_off.unsqueeze(-1)
        loss_ck = deconf_idcg_listwise_loss(sc_ck, tgt, mask, w_feed, idcg_lut, hs_m, a.hs_weight)
        loss_kd = mean_kd_loss(sc, t_prob, mask, w_feed)
        loss_nd = fast_within_cat_ndcg_loss2pp_members(sc_ck, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0) if a.ndcg_w > 0.0 else sc.sum() * 0.0
        loss = (1.0 - tw_cur) * (loss_ck + a.ndcg_w * loss_nd) + tw_cur * loss_kd + mean_prod_order_aux_loss(psc, b["position"], mask, b["domain_mix"][:, 0], w_feed, temp=10.0, weight=sched.pos_weight(step, a.pos_w_start, a.pos_w_end))
        if l_next is not None:
            loss = loss + a.next_w * l_next

        for o in opts: o.zero_grad(set_to_none=True)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts: o.step()
        loss_acc += float(loss.item()); n_acc += 1; step += 1
        if step == 20 or step % 400 == 0:
            rate = step / max(time.time() - t0, 1e-3)
            print(f"  [OneTrans-v3 hb] st={step:5d}/{total_steps} ({100*step/total_steps:4.1f}%) | L={float(loss.item()):.4f} tw={tw_cur:.2f} | {rate:.2f} st/s eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)
        if step % a.eval_every == 0:
            evaluate("eval"); loss_acc = 0.0; n_acc = 0; model.train()

    stop_ev.set(); th.join(timeout=5.0)
    if err_box: raise err_box[0]
    evaluate("final")
    np.save(a.output / "val_scores.npy", predict_split(model, val))
    np.save(a.output / "test_scores.npy", predict_split(model, test))
    st = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("behav_enc.")}
    torch.save({"arch": "onetrans_v2", "cfg": model.cfg, "state": st, "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[OneTrans-v3-Omega DONE] {a.output} in {(time.time()-t0)/60:.1f}m | best_ND={best_ndcg:.5f} best_QSM={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
