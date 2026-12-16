#!/usr/bin/env python3
"""Clean WSD-Resume & Budget-Exact Runner for `NextItem-v2.5-RoPE-512` (imports directly from tools/v060/nextitem_v2_gpu.py!).

Allows seamless warm-start from any saved `best_qsm.pt` checkpoint (`--resume`) with exact remaining-step
WSD cooldown scheduling (`--epochs`, `--warmup-steps`, `--cooldown-frac`) and larger batch utilization
(`--max-cand 30720 --max-feeds 480`) without touching `tools/v060/`!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools/v060"))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.muon_opt import WSDSchedule, build_muon_adamw
from avito.muon_tabr_ranker import (
    PADDING_LOGIT,
    ExplorationStream,
    FastSplit,
    compute_dense_stats,
    equal_feed_listwise_loss,
    plan_bucket_batches,
    predict_split,
    prod_order_aux_loss,
)
from avito.nextitem_ranker import gather_hist_items
from mmap_fast_split import MmapFastSplit
from nextitem_v2_gpu import NextItemV2RoPERanker, compute_compact_rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", type=Path, required=True, help="Path to best_qsm.pt checkpoint to warm-start from")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--b-exam", type=Path, required=True)
    ap.add_argument("--exam-key", type=str, default="beta_mle", help="Key if --b-exam is an .npz file (e.g. exact_scroll_mle_v2.npz)")
    ap.add_argument("--exam-alpha", type=float, default=0.85)
    ap.add_argument("--exam-mode", choices=("all", "prod_only"), default="all")
    ap.add_argument("--use-raw-pos", action="store_true", help="Index b_exam directly by raw display pos (exact 2-col screen fold!) instead of compact_rank")
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--hfeat-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--g16-dir", type=Path, required=True)
    ap.add_argument("--phi-npz", type=Path, required=True)
    ap.add_argument("--p-rand", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--teacher-weight", type=float, default=0.52)
    ap.add_argument("--next-w", type=float, default=0.10)
    ap.add_argument("--epochs", type=float, default=2.7, help="Remaining epochs to train from resume checkpoint")
    ap.add_argument("--warmup-steps", type=int, default=400, help="Short LR re-warmup for fresh Muon momentum")
    ap.add_argument("--cooldown-frac", type=float, default=0.25)
    ap.add_argument("--max-cand", type=int, default=30720)
    ap.add_argument("--max-feeds", type=int, default=480)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--found-lr-mult", type=float, default=0.30)
    ap.add_argument("--pos-w-start", type=float, default=0.30)
    ap.add_argument("--pos-w-end", type=float, default=0.10)
    ap.add_argument("--pos-temp", type=float, default=10.0)
    ap.add_argument("--rand-cd-rate", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=3311)
    ap.add_argument("--storage", choices=("gpu", "cpu"), default="cpu")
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
    b_exam_g = None
    if a.b_exam.exists() and a.exam_alpha > 0.0:
        arr_b = np.load(a.b_exam)
        vec_b = arr_b[a.exam_key].astype(np.float32) if hasattr(arr_b, "files") else arr_b.astype(np.float32)
        b_exam_g = torch.from_numpy(vec_b).to(dev)
        print(f"[NI-v2.5 SCROLL-MLE] {a.b_exam} alpha={a.exam_alpha:.2f} mode={a.exam_mode} raw_pos={a.use_raw_pos} pos0={float(a.exam_alpha*b_exam_g[0]):+.3f}", flush=True)

    tr = MmapFastSplit("train", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage=a.storage)
    val = FastSplit("val", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")
    test = FastSplit("test", view_name, a.nn_dir, a.data_dir, a.hfeat_dir, f32, g16, dev, storage="gpu")

    p_rand = np.nan_to_num(np.load(a.p_rand).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    p_rand[tr.feed_sizes < 50] = 0.0
    tr.set_domain_mix(p_rand)
    rand_feeds = np.flatnonzero((p_rand > 0.5) & (tr.feed_sizes >= 50))
    expl = ExplorationStream(tr.feed_sizes, rand_feeds, a.rand_cd_rate, a.seed + 77, a.max_cand, a.max_feeds)

    tr_hist_item = tr_hist_off = tr_hist_len = None
    if a.next_w > 0.0:
        tr_hist_item = np.load(a.nn_dir / "train/history__item_id.npy", mmap_mode="r")
        tr_hist_len = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
        tr_hist_off = np.r_[0, np.cumsum(tr_hist_len[:-1], dtype=np.int64)]

    teacher = torch.from_numpy(np.asarray(np.load(a.teacher, mmap_mode="r"), dtype=np.float16)).to(tr.sdev)
    model = NextItemV2RoPERanker(**cfg, phi_knots=phi_knots).to(dev)
    model.load_state_dict(ck["state"], strict=True)
    print(f"[NI-v2.5 RESUME] Loaded {a.resume} (prior step={ck.get('step')}) | view={view_name} params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    opts = build_muon_adamw(model, learning_rate=a.lr, weight_decay=0.02, normuon=True)
    if a.found_lr_mult < 1.0:
        f_ids = {id(p) for p in model.foundation.parameters()}
        for o in opts:
            new_groups = []
            for g in o.param_groups:
                pf = [p for p in g["params"] if id(p) in f_ids]
                po = [p for p in g["params"] if id(p) not in f_ids]
                if po:
                    new_groups.append(dict(g, params=po, lr_mult=1.0))
                if pf:
                    new_groups.append(dict(g, params=pf, lr_mult=a.found_lr_mult))
            o.param_groups = new_groups

    all_feeds = np.arange(tr.n_feeds, dtype=np.int64)
    steps_per_ep = len(plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=False))
    total_steps = int(round(steps_per_ep * a.epochs))
    sched = WSDSchedule.from_fraction(total_steps, a.lr, a.warmup_steps, a.cooldown_frac)
    print(f"[NI-v2.5 RESUME] max_cand={a.max_cand} max_feeds={a.max_feeds} | steps/ep={steps_per_ep:,} total={total_steps:,} cooldown_from={sched.cooldown_start:,}", flush=True)

    fit_v, tune_v, late_v = val_splits(str(a.nn_dir))
    all_v = val.feed_sizes > 0
    rng = np.random.default_rng(a.seed)
    log = list(ck.get("log", []))
    best_ndcg = max([r["val"] for r in log], default=-1.0)
    best_qsm = min([r["qsm"] for r in log], default=999.0)
    step = 0
    loss_acc = next_acc = 0.0
    n_acc = 0

    def evaluate(tag: str):
        nonlocal best_ndcg, best_qsm
        vs = predict_split(model, val)
        nd = ndcg_by_group(val.targets, vs, val.feed_sizes, (None,))["ndcg"]
        qa = qsm_loss_np(vs, val.targets, val.feed_sizes, all_v)
        ql = qsm_loss_np(vs, val.targets, val.feed_sizes, late_v)
        co_v = np.r_[0, np.cumsum(val.feed_sizes, dtype=np.int64)]
        h1 = np.mean([val.targets[co_v[i] + int(np.argmax(vs[co_v[i]:co_v[i+1]]))] for i in range(len(val.feed_sizes))])
        rec = dict(
            step=step, ep=round(step / steps_per_ep, 2), lr=round(sched.lr(step), 6),
            loss=round(loss_acc / max(1, n_acc), 5), next_l=round(next_acc / max(1, n_acc), 4),
            val=round(float(nd.mean()), 6), late=round(float(nd[late_v].mean()), 6), h1=round(float(h1), 5),
            m30=round(float(nd[val.feed_sizes <= 30].mean()), 6), ll=round(float(nd[val.feed_sizes > 100].mean()), 6),
            qsm=round(qa, 5), qsm_late=round(ql, 5), mins=round((time.time() - t0) / 60.0, 1),
        )
        log.append(rec)
        print(
            f"  [{tag:5s}] step={step:6d} ep={rec['ep']:.2f} | val={rec['val']:.5f} late={rec['late']:.5f} H@1={rec['h1']:.5f} "
            f"| QSM={qa:.5f} Ql={ql:.5f} | L={rec['loss']:.4f} Lnext={rec['next_l']:.3f} ({rec['mins']:.1f}m)",
            flush=True,
        )
        if rec["val"] > best_ndcg:
            best_ndcg = rec["val"]
            np.save(a.output / "val_scores_best.npy", vs)
            np.save(a.output / "test_scores_best.npy", predict_split(model, test))
        if qa < best_qsm:
            best_qsm = qa
            np.save(a.output / "val_scores_qsm.npy", vs)
            np.save(a.output / "test_scores_qsm.npy", predict_split(model, test))
            torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "best_qsm.pt")
        (a.output / "log.json").write_text(json.dumps(log, indent=2))

    evaluate("init")
    model.train()
    while step < total_steps:
        batches = plan_bucket_batches(tr.feed_sizes, all_feeds, a.max_cand, a.max_feeds, shuffle=True, rng=rng)
        for bf in batches:
            if step >= total_steps:
                break
            if sched.in_cooldown(step) and expl.should_replace():
                bf = expl.next_batch()
            bf_arr = np.asarray(bf, dtype=np.int64)
            base_lr = sched.lr(step)
            for o in opts:
                for g in o.param_groups:
                    g["lr"] = base_lr * g.get("lr_mult", 1.0) * g.get("lr_scale", 1.0)

            b = tr.gather(bf_arr, with_positions=True)
            h_items = gather_hist_items(bf_arr, tr_hist_item, tr_hist_off, tr_hist_len, b["hist_mask"].shape[1], dev) if tr_hist_item is not None else None
            dense = model.dense_features(b)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                out = model(b, dense, with_position_scores=True, return_members=(tabm_k > 1), hist_item_for_aux=h_items)
            sc, psc, l_next = (out[0], out[1], out[2]) if h_items is not None else (out[0], out[1], None)

            exam_off = None
            if b_exam_g is not None:
                rk = b["position"].long().clamp(0, len(b_exam_g) - 1) if a.use_raw_pos else compute_compact_rank(b["position"], b["cand_mask"], len(b_exam_g) - 1)
                exam_off = a.exam_alpha * b_exam_g[rk]
                if a.exam_mode == "prod_only":
                    exam_off = exam_off * b["domain_mix"][:, 0:1]

            y_norm = b["target"] / b["target"].sum(1, keepdim=True).clamp_min(1.0)
            sc_ck = sc + exam_off.unsqueeze(-1) if (exam_off is not None and tabm_k > 1) else (sc + exam_off if exam_off is not None else sc)
            if tabm_k > 1:
                loss_ck = sum(equal_feed_listwise_loss(sc_ck[..., k], y_norm, b["cand_mask"], a.max_feeds) for k in range(tabm_k)) / float(tabm_k)
            else:
                loss_ck = equal_feed_listwise_loss(sc_ck, y_norm, b["cand_mask"], a.max_feeds)

            t_sc = teacher[b["cand_row"].to(teacher.device)].to(dev, non_blocking=True).float()
            t_prob = torch.softmax(t_sc.masked_fill(~b["cand_mask"], PADDING_LOGIT), dim=1) * b["cand_mask"]
            if tabm_k > 1:
                loss_kd = sum(equal_feed_listwise_loss(sc[..., k], t_prob, b["cand_mask"], a.max_feeds) for k in range(tabm_k)) / float(tabm_k)
            else:
                loss_kd = equal_feed_listwise_loss(sc, t_prob, b["cand_mask"], a.max_feeds)
            loss = (1.0 - a.teacher_weight) * loss_ck + a.teacher_weight * loss_kd

            pw = sched.pos_weight(step, a.pos_w_start, a.pos_w_end)
            loss = loss + prod_order_aux_loss(psc, b["position"], b["cand_mask"], b["domain_mix"][:, 0], a.pos_temp, pw, a.max_feeds)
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
            n_acc += 1
            step += 1
            if step == 20 or step % 500 == 0:
                el = time.time() - t0
                rate = step / max(el, 1e-3)
                print(f"  [NI-v2.5 hb] step {step:6d}/{total_steps} ({100*step/total_steps:4.1f}%) | loss={float(loss.item()):.4f} | {rate:.2f} step/s | eta={(total_steps-step)/max(rate,1e-6)/60:.1f}m", flush=True)

            if step % a.eval_every == 0:
                evaluate("eval")
                loss_acc = next_acc = 0.0; n_acc = 0
                model.train()

    evaluate("final")
    vs = predict_split(model, val)
    ts = predict_split(model, test)
    np.save(a.output / "val_scores.npy", vs)
    np.save(a.output / "test_scores.npy", ts)
    torch.save({"arch": "nextitem_v2_rope", "cfg": model.cfg, "state": model.state_dict(), "step": step, "log": log}, a.output / "last.pt")
    (a.output / "log.json").write_text(json.dumps(log, indent=2))
    print(f"[NI-v2.5 RESUME] DONE {a.output} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
