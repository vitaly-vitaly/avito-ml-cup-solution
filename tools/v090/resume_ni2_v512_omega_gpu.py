#!/usr/bin/env python3
"""v090 FLAGSHIP STAGE-1 ENGINE #1: `NI2-v512-Omega` (Resume `NI2_v512_full` 2.7ep -> 6.2ep + Full Innovation #1!).

Why this is our highest-velocity Stage-1 breakthrough (targeting 0.4050-0.4065+ zero-shot VAL NDCG!):
  - `NI2_v512_full/best_qsm.pt` (28M params, 6L d=512 584M RoPE Foundation v2 + d=384 TabM-K12) hit
    `0.40058 / Q=3.71096` at ONLY 2.7 epochs (+0.0026 NDCG & -0.0074 QSM ahead of MT20 at the same epoch!),
    and NEVER got its full 6+ epoch WSD cooldown with a strong unconfounded teacher!
  - Resumes cleanly from step 30.8k for 3.5 more epochs with EVERY Innovation #1 fix:
      1. Exact 2D Stopping-Hazard `delta_end[M, dist]` on ALL feeds (fixes 3.5-4.0 logit truncation spike/dip!)
      2. Randomized-gated `p_rand_v2 * b_pos[compact_rank]` (ZERO prod relevance confounding!)
      3. Fixed `M<50` `p_rand_v2` (+181k randomized M<50 feeds restored into RAND_DOM & ExplorationStream!)
      4. Exact per-batch feed-mean (`/ w_feed.sum()`) + test-matched `w_M = clip((M/64)^0.25, 0.75, 1.50)`!
      5. Exact `1/IDCG(K)` + 239k Train Hindsight Soft Positives + O(B*P*M) within-cat `NDCG-Loss2++` (per TabM member!)
      6. Strong `gen11_super_teacher_fp16` (`0.40201`) with cosine-annealed `tw: 0.55 -> 0.22` in cooldown!
      7. Clean NorMuon + AdamW (`wd=0.0` on TabM adapters/domain/fbins/category; tiny edge_proj in AdamW!)
      8. Bit-exact `fp32` `f1..f5` (`ExactF32FastSplit`) + background prefetch thread for 95%+ L4 GPU usage!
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
    FastSplit,
    plan_bucket_batches,
    predict_split,
)
from avito.nextitem_ranker import gather_hist_items
from nextitem_v2_gpu import NextItemV2RoPERanker
from tools.v080.gpu.train_onetrans_v2_gpu import ExactF32FastSplit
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
    ap.add_argument("--resume", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--deconf-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--hindsight-rows", type=Path, default=None)
    ap.add_argument("--hs-weight", type=float, default=0.25)
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, required=True)
    ap.add_argument("--phi-npz", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--tw-start", type=float, default=0.55)
    ap.add_argument("--tw-end", type=float, default=0.22)
    ap.add_argument("--teacher-temp", type=float, default=1.02)
    ap.add_argument("--ndcg-w", type=float, default=0.12)
    ap.add_argument("--m-pow", type=float, default=0.25)
    ap.add_argument("--end-alpha", type=float, default=0.85)
    ap.add_argument("--pos-alpha", type=float, default=0.90)
    ap.add_argument("--next-w", type=float, default=0.06)
    ap.add_argument("--pos-w-start", type=float, default=0.25)
    ap.add_argument("--pos-w-end", type=float, default=0.08)
    ap.add_argument("--epochs", type=float, default=3.5)
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=20480)
    ap.add_argument("--max-feeds", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.30)
    ap.add_argument("--rand-cd-rate", type=float, default=0.04)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=9101)
    ap.add_argument("--mask-short-prand", action="store_true", help="Zero p_rand for M<50 to match pretrained NI2 RAND_DOM!")
    ap.add_argument("--use-idcg", action="store_true", help="Use 1/IDCG(K) instead of exact QSM y/K in loss_ck")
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

    ck = torch.load(a.resume, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    view_name = cfg["view_name"]
    tabm_k = int(cfg["tabm_k"])
    phi_knots = np.load(a.phi_npz)["phi_knots"].astype(np.float32) if a.phi_npz.exists() else None
    f32 = a.f32_dir if a.f32_dir.exists() else None
    g16 = a.g16_dir if ("g16" in view_name and a.g16_dir.exists()) else None

    deconf = np.load(a.deconf_npz)
    delta_end_g = torch.from_numpy(deconf["delta_end"].astype(np.float32)).to(dev)
    b_pos_g = torch.from_numpy(deconf["b_pos"].astype(np.float32)).to(dev)
    idcg_lut = make_idcg_lut(dev)
    print(f"[v090 DECONF] delta_end={tuple(delta_end_g.shape)} (end_a={a.end_alpha}) | b_pos={tuple(b_pos_g.shape)} (pos_a={a.pos_alpha})", flush=True)

    tr = ExactF32FastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")
    test = FastSplit("test", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="cpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if a.mask_short_prand:
        p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & ((tr.feed_sizes >= 50) if a.mask_short_prand else True))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)
    print(f"[p_rand] mask_short={a.mask_short_prand} rand_feeds(>0.5)={len(rand_feeds):,} (M<50: {int(((p_rand>0.5)&(tr.feed_sizes<50)).sum()):,})", flush=True)

    hs_mask_cpu = None
    if a.hindsight_rows is not None and a.hindsight_rows.exists() and a.hs_weight > 0.0:
        hs_rows = np.load(a.hindsight_rows)
        hs_mask_cpu = torch.zeros(tr.n_cand, dtype=torch.bool)
        hs_mask_cpu[torch.from_numpy(hs_rows.astype(np.int64))] = True
        print(f"[HINDSIGHT] Loaded {len(hs_rows):,} soft positives (hs_w={a.hs_weight})", flush=True)

    tr_hist_item = tr_hist_off = tr_hist_len = None
    if a.next_w > 0.0:
        tr_hist_item = np.load(a.nn_dir / "train/history__item_id.npy", mmap_mode="r")
        tr_hist_len = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
        tr_hist_off = np.r_[0, np.cumsum(tr_hist_len[:-1], dtype=np.int64)]

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
    model = NextItemV2RoPERanker(**cfg, phi_knots=phi_knots).to(dev)
    model.load_state_dict(ck["state"], strict=True)
    print(f"[NI2-v512-Omega] Loaded {a.resume} (prior step={ck.get('step')}) | params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    opts = build_clean_normuon_adamw(model, learning_rate=a.lr, weight_decay=0.02, found_lr_mult=a.found_lr_mult)
    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[SCHED] steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,} tw={a.tw_start}->{a.tw_end} ndcg_w={a.ndcg_w}", flush=True)

    _, _, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    long_v = val.feed_sizes > 160
    short_v = val.feed_sizes < 50
    rng = np.random.default_rng(a.seed)
    log = []
    best_ndcg = -1.0
    best_qsm = 999.0
    step = 0
    loss_acc = next_acc = ndcg_acc = 0.0
    n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = float(qsm_loss_np(vs, val.targets, val.feed_sizes, all_v))
        ql = float(qsm_loss_np(vs, val.targets, val.feed_sizes, late_v))
        rec = dict(
            tag=tag, step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5), ndcg_l=round(ndcg_acc / max(1, n_acc), 4),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6),
            m_lt50=round(float(nd[short_v].mean()), 6), m_gt160=round(float(nd[long_v].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        mark = ""
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]
            mark += " *ND"
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_split(model, test))
        if qa < best_qsm:
            best_qsm = qa
            mark += " *QSM"
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "best_qsm.pt")
        print(
            f"  [{tag:5s}] st={step:5d} ep={rec['ep']:.2f} | ALL={rec['val']:.5f} LA={rec['late']:.5f} "
            f"M<50={rec['m_lt50']:.5f} M>160={rec['m_gt160']:.5f} | Q={qa:.5f} Ql={ql:.5f} ({rec['mins']:.1f}m){mark}",
            flush=True,
        )
        (a.output / "log.json").write_text(json.dumps(log, indent=2))

    evaluate("init")
    model.train()

    def batch_stream():
        s_local = 0
        while s_local < total_steps:
            batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng)
            for bf in batches:
                if s_local >= total_steps:
                    break
                if sched.in_cooldown(s_local) and expl.should_replace():
                    bf = expl.next_batch()
                bf_arr = np.asarray(bf, dtype=np.int64)
                b = tr.gather(bf_arr, with_positions=True)
                t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
                hs_m = hs_mask_cpu[b["cand_row"].cpu()].to(dev, non_blocking=True) if hs_mask_cpu is not None else None
                h_items = gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev) if tr_hist_item is not None else None
                yield b, t_sc, hs_m, h_items
                s_local += 1

    # Background prefetch queue (size 3) to overlap CPU gather with GPU bf16 compute!
    q: queue.Queue = queue.Queue(maxsize=3)
    stop_ev = threading.Event()
    err_box: list[BaseException] = []

    def producer():
        try:
            for item in batch_stream():
                if stop_ev.is_set():
                    break
                q.put(item)
        except BaseException as e:
            err_box.append(e)
        finally:
            q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()

    while True:
        item = q.get()
        if item is None:
            break
        b, t_sc, hs_m, h_items = item
        base_lr = sched.lr(step)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = base_lr * g.get("lr_mult", 1.0)

        # Cosine-anneal teacher weight during cooldown: tw_start -> tw_end so model breaks ABOVE teacher ceiling!
        if step < sched.cooldown_start:
            tw_cur = a.tw_start
        else:
            frac = min(1.0, (step - sched.cooldown_start) / max(1, total_steps - sched.cooldown_start))
            tw_cur = a.tw_end + 0.5 * (a.tw_start - a.tw_end) * (1.0 + math.cos(math.pi * frac))

        dense = model.dense_features(b)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out = model(b, dense, with_position_scores=True, return_members=(tabm_k > 1), hist_item_for_aux=h_items)
        sc, psc, l_next = (out[0], out[1], out[2]) if h_items is not None else (out[0], out[1], None)

        mask = b["cand_mask"]
        tgt = b["target"]
        cat = b["cand_cat"]
        w_feed = compute_feed_weights(mask, tgt, m_pow=a.m_pow)
        # Exact 2-component deconfounded offset (ONLY on hard clicks, ZERO on KD!)
        deconf_off = compute_deconf_offset(
            b["position"], mask, b["domain_mix"][:, 1], delta_end_g, b_pos_g,
            end_alpha=a.end_alpha, pos_alpha=a.pos_alpha,
        )
        t_prob = torch.softmax((t_sc / a.teacher_temp).masked_fill(~mask, PADDING_LOGIT), dim=1) * mask.float()

        sc_ck = sc + deconf_off.unsqueeze(-1) if tabm_k > 1 else (sc + deconf_off)
        loss_ck = deconf_idcg_listwise_loss(sc_ck, tgt, mask, w_feed, idcg_lut, hs_m, a.hs_weight, use_idcg=a.use_idcg)
        loss_kd = mean_kd_loss(sc, t_prob, mask, w_feed)
        loss_nd = fast_within_cat_ndcg_loss2pp_members(sc_ck, tgt, mask, cat, w_feed, idcg_lut, same_cat_mult=2.0) if a.ndcg_w > 0.0 else sc.sum() * 0.0

        loss = (1.0 - tw_cur) * (loss_ck + a.ndcg_w * loss_nd) + tw_cur * loss_kd
        pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
        loss = loss + mean_prod_order_aux_loss(psc, b["position"], mask, b["domain_mix"][:, 0], w_feed, temp=10.0, weight=pw)
        if l_next is not None:
            loss = loss + a.next_w * l_next
            next_acc += float(l_next.item())

        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()

        loss_acc += float(loss.item())
        ndcg_acc += float(loss_nd.item())
        n_acc += 1
        step += 1

        if step == 20 or step % 400 == 0:
            el = time.time() - t0
            rate = step / max(el, 1e-3)
            print(f"  [NI2-Omega hb] st={step:5d}/{total_steps} ({100*step/total_steps:4.1f}%) | L={float(loss.item()):.4f} ck={float(loss_ck.item()):.3f} kd={float(loss_kd.item()):.3f} nd={float(loss_nd.item()):.3f} tw={tw_cur:.2f} | {rate:.2f} st/s eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

        if step % a.eval_every == 0:
            evaluate("eval")
            loss_acc = next_acc = ndcg_acc = 0.0; n_acc = 0
            model.train()

    stop_ev.set()
    th.join(timeout=5.0)
    if err_box:
        raise err_box[0]

    evaluate("final")
    np.save(a.output / "val_scores.npy", predict_split(model, val))
    np.save(a.output / "test_scores.npy", predict_split(model, test))
    torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[NI2-v512-Omega DONE] {a.output} in {(time.time()-t0)/60:.1f}m | best_ND={best_ndcg:.5f} best_QSM={best_qsm:.5f}", flush=True)


if __name__ == "__main__":
    main()
