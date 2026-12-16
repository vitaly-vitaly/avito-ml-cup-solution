#!/usr/bin/env python3
"""High-speed parallel HTTP-chunked uploader for v080 Colab GPU (T4-HM) & TPU (V5E1) sessions.
Uses pure ColabHTTP (/api/contents/) + `colab exec` for SHA256 verify & unpack (zero `colab ssh` needed!).

Must be run with the google-colab-cli Python interpreter:
  $HOME/.local/share/uv/tools/google-colab-cli/bin/python tools/v080/sync_v080_to_colab.py -s <sess> --wave <name>

Waves:
  t1_code     : v080 + avito + tools scripts + exact_scroll_mle_v2.npz (~15 MB, ~5s!)
  t1_valtest  : Full val+test core + embeddings + f32 + hfeat + g16_v3 + behav256 + found512 + freshpack val/test + gen11 anchors (~3.5 GB)
  t1_tr292k   : train_292k tables (transgraph_v1 + freshpack train_292k + train_292k_pos.npy + s1_trees_v2) for TransGraph v24 / TabM v2 / CP_LG v21
  t2_train    : Full 3.15M train core + item_embeddings + f32 + hfeat + g16 for TPU V5E1 JAX SlateFormer / Pure Scroll-MLE v2
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from colab_cli.common import state

ROOT = Path(__file__).resolve().parents[2]
OUT80 = ROOT / "scratch/v080"
V070 = ROOT / "scratch/v070_assets"
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
COLAB_BIN = str(Path.home() / ".local/bin/colab")


def _existing(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out = []
    for s, d in pairs:
        if Path(s).exists():
            out.append((s, d))
        else:
            print(f"[sync] WARN missing optional: {s}", flush=True)
    return out


def get_bundles(wave: str) -> list[tuple[str, bool, list[tuple[str, str]]]]:
    if wave == "t1_code":
        return [
            ("v080_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools"), "tools"),
                (str(ROOT / "runs/v042/f5_physics.npz"), "runs/v042/f5_physics.npz"),
                (str(OUT80 / "exact_scroll_mle_v2.npz"), "v80/exact_scroll_mle_v2.npz"),
                (str(OUT80 / "exact_scroll_and_end_tables.npz"), "v80/exact_scroll_and_end_tables.npz"),
                (str(OUT80 / "stage2_anchors/val_folds42.npy"), "v80/stage2_anchors/val_folds42.npy"),
                (str(OUT80 / "stage2_anchors/val_hits.npy"), "v80/stage2_anchors/val_hits.npy"),
                (str(OUT80 / "stage2_anchors/val_neg.npy"), "v80/stage2_anchors/val_neg.npy"),
                (str(ROOT / "artifacts/random_feeds/train_adv.npy"), "artifacts/random_feeds/train_adv.npy"),
                ("/data/avito_v042/global16/feature_names.json", "data_ext/global16/feature_names.json"),
            ])),
        ]

    if wave == "t1_valtest":
        fp_vt = []
        fp_dir = OUT80 / "freshpack"
        if fp_dir.exists():
            for p in sorted(fp_dir.iterdir()):
                if p.is_file() and (p.name.startswith("val_") or p.name.startswith("test_") or p.suffix == ".json"):
                    fp_vt.append((str(p), f"v80/freshpack/{p.name}"))
        s2_vt = []
        s2_dir = OUT80 / "stage2_anchors"
        if s2_dir.exists():
            for p in sorted(s2_dir.iterdir()):
                if p.is_file() and ("gen11_fullval" in p.name or "gen11_final" in p.name or "gen115" in p.name or "v080_m10" in p.name):
                    s2_vt.append((str(p), f"v80/stage2_anchors/{p.name}"))
        cplg_vt = []
        for sub in ("cplg_v20b_scrollmle", "s1_trees_v2_scrollmle"):
            sd = OUT80 / sub
            if sd.exists():
                for p in sorted(sd.iterdir()):
                    if p.is_file() and p.suffix in (".npy", ".json"):
                        cplg_vt.append((str(p), f"v80/{sub}/{p.name}"))
        return [
            ("v080_vt_core", True, _existing([
                (str(ROOT / "artifacts/nn/val"), "artifacts/nn/val"),
                (str(ROOT / "artifacts/nn/test"), "artifacts/nn/test"),
                (str(ROOT / "data/competition/val/item_embeddings"), "data/competition/val/item_embeddings"),
                (str(ROOT / "data/competition/test/item_embeddings"), "data/competition/test/item_embeddings"),
                ("/data/avito_v042/f32/val_f1.npy", "data_ext/f32/val_f1.npy"),
                ("/data/avito_v042/f32/val_f2.npy", "data_ext/f32/val_f2.npy"),
                ("/data/avito_v042/f32/val_f3.npy", "data_ext/f32/val_f3.npy"),
                ("/data/avito_v042/f32/val_f4.npy", "data_ext/f32/val_f4.npy"),
                ("/data/avito_v042/f32/val_f5.npy", "data_ext/f32/val_f5.npy"),
                ("/data/avito_v042/f32/test_f1.npy", "data_ext/f32/test_f1.npy"),
                ("/data/avito_v042/f32/test_f2.npy", "data_ext/f32/test_f2.npy"),
                ("/data/avito_v042/f32/test_f3.npy", "data_ext/f32/test_f3.npy"),
                ("/data/avito_v042/f32/test_f4.npy", "data_ext/f32/test_f4.npy"),
                ("/data/avito_v042/f32/test_f5.npy", "data_ext/f32/test_f5.npy"),
                ("/data/avito_v042/global16/val_g16.npy", "data_ext/global16/val_g16.npy"),
                ("/data/avito_v042/global16/test_g16.npy", "data_ext/global16/test_g16.npy"),
                ("/data/avito_v049_cpu/hfeat/val", "data_ext/hfeat/val"),
                ("/data/avito_v049_cpu/hfeat/test", "data_ext/hfeat/test"),
                (str(V070 / "g16_v3_clean"), "v70/g16_v3_clean"),
                (str(V070 / "transgraph_v1/val_lgv3_48.npy"), "v70/transgraph_v1/val_lgv3_48.npy"),
                (str(V070 / "transgraph_v1/test_lgv3_48.npy"), "v70/transgraph_v1/test_lgv3_48.npy"),
                (str(V070 / "transgraph_v1/val_seq_active.npz"), "v70/transgraph_v1/val_seq_active.npz"),
                (str(V070 / "transgraph_v1/test_seq_active.npz"), "v70/transgraph_v1/test_seq_active.npz"),
                (str(OUT80 / "gpu_outputs/behav_metric_256"), "v80/outputs/behav_metric_256"),
                (str(OUT80 / "gpu_outputs/foundation_v2_512"), "v80/outputs/foundation_v2_512"),
                (str(OUT80 / "val_v080_gen11_gpu_fullval.npy"), "v80/val_v080_gen11_gpu_fullval.npy"),
                (str(OUT80 / "test_v080_gen11_gpu_fullval.npy"), "v80/test_v080_gen11_gpu_fullval.npy"),
                (str(OUT80 / "zero_val_leak_teacher_val_lupi.npy"), "v80/zero_val_leak_teacher_val_lupi.npy"),
                (str(OUT80 / "zero_val_leak_teacher_val_nocp.npy"), "v80/zero_val_leak_teacher_val_nocp.npy"),
            ] + s2_vt + cplg_vt)),
            ("v080_vt_freshpack", True, _existing(fp_vt)),
        ]

    if wave == "t1_v70_vt":
        return [
            ("v080_v70_vt", True, _existing([
                (str(V070 / "hgran20_v1/val_hgran20.npy"), "v70/hgran20_v1/val_hgran20.npy"),
                (str(V070 / "hgran20_v1/test_hgran20.npy"), "v70/hgran20_v1/test_hgran20.npy"),
                (str(V070 / "crowd_f15_v1/val_crowd8.npy"), "v70/crowd_f15_v1/val_crowd8.npy"),
                (str(V070 / "crowd_f15_v1/test_crowd8.npy"), "v70/crowd_f15_v1/test_crowd8.npy"),
            ])),
        ]

    if wave == "t1_tg24":
        tg_dir = V070 / "transgraph_v1"
        tg_items = [(str(p), f"v70/transgraph_v1/{p.name}") for p in sorted(tg_dir.iterdir()) if p.is_file()]
        return [
            ("v080_tg24_vt", True, _existing([
                (str(ROOT / "artifacts/nn/val"), "artifacts/nn/val"),
                (str(ROOT / "artifacts/nn/test"), "artifacts/nn/test"),
                (str(ROOT / "data/competition/val/item_embeddings"), "data/competition/val/item_embeddings"),
                (str(ROOT / "data/competition/test/item_embeddings"), "data/competition/test/item_embeddings"),
                ("/data/avito_v042/f32/val_f1.npy", "data_ext/f32/val_f1.npy"),
                ("/data/avito_v042/f32/val_f2.npy", "data_ext/f32/val_f2.npy"),
                ("/data/avito_v042/f32/val_f3.npy", "data_ext/f32/val_f3.npy"),
                ("/data/avito_v042/f32/val_f4.npy", "data_ext/f32/val_f4.npy"),
                ("/data/avito_v042/f32/val_f5.npy", "data_ext/f32/val_f5.npy"),
                ("/data/avito_v042/f32/test_f1.npy", "data_ext/f32/test_f1.npy"),
                ("/data/avito_v042/f32/test_f2.npy", "data_ext/f32/test_f2.npy"),
                ("/data/avito_v042/f32/test_f3.npy", "data_ext/f32/test_f3.npy"),
                ("/data/avito_v042/f32/test_f4.npy", "data_ext/f32/test_f4.npy"),
                ("/data/avito_v042/f32/test_f5.npy", "data_ext/f32/test_f5.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v80/outputs/behav_metric_256/behav_pure_encoder.pt"),
                (str(OUT80 / "train_292k_pos.npy"), "v80/train_292k_pos.npy"),
                (str(OUT80 / "stage2_anchors/val_v080_gen11_fullval_solo_nocp.npy"), "v80/stage2_anchors/val_v080_gen11_fullval_solo_nocp.npy"),
                (str(OUT80 / "stage2_anchors/test_v080_gen11_fullval_solo_nocp.npy"), "v80/stage2_anchors/test_v080_gen11_fullval_solo_nocp.npy"),
            ])),
            ("v080_tg24_tr292k", True, _existing(tg_items)),
        ]

    if wave == "t1_hfeat_fix":
        items = []
        for sp in ("val", "test"):
            for fn in ("ctx21.npy", "covis3.npy", "xp_imp_c50.npy"):
                p = f"/data/avito_v049_cpu/hfeat/{sp}/{fn}"
                items.append((p, f"data_ext/hfeat/{sp}/{fn}"))
        return [("v080_hfeat_v049_vt", True, _existing(items))]

    if wave == "t1_mt24_ftreg":
        v60_items = [
            (str(SCRATCH_OLD / "outputs/foundation_rope_584m/val_found12.npy"), "v60/outputs/foundation_rope_584m/val_found12.npy"),
            (str(SCRATCH_OLD / "outputs/foundation_rope_584m/test_found12.npy"), "v60/outputs/foundation_rope_584m/test_found12.npy"),
            (str(SCRATCH_OLD / "outputs/behav_metric/val_behav12.npy"), "v60/outputs/behav_metric/val_behav12.npy"),
            (str(SCRATCH_OLD / "outputs/behav_metric/test_behav12.npy"), "v60/outputs/behav_metric/test_behav12.npy"),
        ] + [
            (str(SCRATCH_OLD / f"v060_feats_fp16/{sp}_{fn}.npy"), f"v60/v060_feats_fp16/{sp}_{fn}.npy")
            for sp in ("val", "test") for fn in ("gold_ft23", "pos_coec10", "b2_evict", "blg7_fz")
        ] + [
            (str(ROOT / f"runs/v042/graph_svd64/{sp}_graph_svd64.npy"), f"runs/v042/graph_svd64/{sp}_graph_svd64.npy") for sp in ("val", "test")
        ] + [
            (str(ROOT / f"runs/v042/causal_292k_graph_ev/{sp}_gk_ev.npy"), f"runs/v042/causal_292k_graph_ev/{sp}_gk_ev.npy") for sp in ("val", "test")
        ] + [
            (str(OUT80 / "gpu_outputs/mt24_d320_full_g16_purescroll/best_qsm.pt"), "v80/ckpts/mt24_best_qsm.pt"),
            (str(OUT80 / "gpu_outputs/mt24_d320_full_g16_purescroll/swa.pt"), "v80/ckpts/mt24_swa.pt"),
            (str(SCRATCH_OLD / "outputs/gen9_ni2_full_g16/best_qsm.pt"), "v80/ckpts/gen9_ni2_full_qsm.pt"),
        ]
        return [("v080_mt24_ftreg_pack", True, _existing(v60_items))]

    if wave == "t1_tr292k":
        tg_dir = V070 / "transgraph_v1"
        tg_items = [(str(p), f"v70/transgraph_v1/{p.name}") for p in sorted(tg_dir.iterdir()) if p.is_file() and p.name.startswith("train_292k")]
        return [
            ("v080_tr292k_tg", True, _existing(tg_items + [
                (str(OUT80 / "train_292k_pos.npy"), "v80/train_292k_pos.npy"),
                (str(OUT80 / "train_292k_mt24_purescroll.npy"), "v80/train_292k_mt24_purescroll.npy"),
                (str(OUT80 / "freshpack/train_292k_hgran20.npy"), "v80/freshpack/train_292k_hgran20.npy"),
                (str(OUT80 / "freshpack/train_292k_hist_taste16.npy"), "v80/freshpack/train_292k_hist_taste16.npy"),
            ])),
        ]

    if wave == "t1_onetrans_ckpts":
        return [
            ("v080_onetrans_ckpts", True, _existing([
                (str(OUT80 / "gpu_outputs/foundation_v2_512/foundation_best.pt"), "v80/outputs/foundation_v2_512/foundation_best.pt"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v80/outputs/behav_metric_256/behav_pure_encoder.pt"),
            ])),
        ]

    if wave == "t1_meta_v6":
        return [
            ("v080_meta_v6_tr292k_extra", True, _existing([
                (str(OUT80 / "train_292k_pos.npy"), "v80/train_292k_pos.npy"),
                (str(OUT80 / "train_292k_mt24_purescroll.npy"), "v80/train_292k_mt24_purescroll.npy"),
                (str(OUT80 / "freshpack/train_292k_hgran20.npy"), "v80/freshpack/train_292k_hgran20.npy"),
                (str(OUT80 / "freshpack/train_292k_hist_taste16.npy"), "v80/freshpack/train_292k_hist_taste16.npy"),
            ])),
        ]

    if wave == "t2_train":
        tr_core = [
            "done.json", "feed_id.npy", "user_id.npy", "timestamp.npy", "h.npy", "m.npy",
            "user_embedding.npy",
            "history__item_id__embedding_idx.npy", "history__category_id.npy",
            "history__event_type.npy", "history__event_source.npy",
            "item_id__embedding_idx.npy", "category_id.npy", "target.npy", "pos.npy",
            "cl.npy", "st_ic.npy", "st_ip.npy", "st_ucc.npy", "st_ucp.npy",
            "sc_cc.npy", "sc_cp.npy", "sc_ucc.npy", "sc_ucp.npy",
            "pq_gap.npy", "pq_t1.npy", "pq_tx.npy", "pq_u.npy", "pq_win.npy",
        ]
        return [
            ("v080_t2_tr_nn", True, _existing(
                [(str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}") for fn in tr_core]
                + [(str(ROOT / "data/competition/train/item_embeddings/data.meta"), "data/competition/train/item_embeddings/data.meta")]
            )),
            ("v080_t2_tr_emb", False, _existing([
                (str(ROOT / "data/competition/train/item_embeddings/data.memmap"), "data/competition/train/item_embeddings/data.memmap"),
            ])),
            ("v080_t2_tr_f32", True, _existing([
                (f"/data/avito_v042/f32/train_f{k}.npy", f"data_ext/f32/train_f{k}.npy") for k in (1, 2, 3, 4, 5)
            ])),
            ("v080_t2_tr_g16", True, _existing([
                ("/data/avito_v042/global16/train_g16.npy", "data_ext/global16/train_g16.npy"),
            ])),
        ]

    if wave == "t1_gen115":
        s2_dir = OUT80 / "stage2_anchors"
        g115 = [(str(p), f"v80/stage2_anchors/{p.name}") for p in sorted(s2_dir.glob("*gen115*")) if p.is_file()]
        return [("v080_gen115", True, _existing(g115))]

    if wave == "t1_gen12_s2":
        s2_dir = OUT80 / "stage2_anchors"
        g12 = [(str(p), f"v80/stage2_anchors/{p.name}") for p in sorted(s2_dir.glob("*gen12_r1_withpop*")) if p.is_file()]
        g12.append((str(OUT80 / "gen12_zero_val_leak_teacher_lupi.npy"), "v80/gen12_zero_val_leak_teacher_lupi.npy"))
        return [("v080_gen12_s2", True, _existing(g12))]

    if wave == "t1_ni2_v512_ckpts":
        return [("v080_ni2_v512_ckpts", False, _existing([
            (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "v80/ckpts/ni2_v512_full_best_qsm.pt"),
            (str(OUT80 / "gpu_outputs/ni2_v512_pop/best_qsm.pt"), "v80/ckpts/ni2_v512_pop_best_qsm.pt"),
        ]))]

    if wave == "t1_cleankd":
        return [
            ("v080_cleankd_teacher", False, _existing([
                (str(OUT80 / "gen12_clean_super_teacher_fp16.npy"), "v80/gen12_clean_super_teacher_fp16.npy"),
            ])),
        ]

    if wave == "t2_train_id":
        return [
            ("v080_t2_tr_ids", True, _existing([
                (str(ROOT / "artifacts/nn/train/item_id.npy"), "artifacts/nn/train/item_id.npy"),
                (str(ROOT / "artifacts/nn/train/history__item_id.npy"), "artifacts/nn/train/history__item_id.npy"),
            ])),
        ]

    if wave == "t1_scrollmle_fp":
        return [
            ("v080_scrollmle_fp", True, _existing([
                (str(OUT80 / "freshpack/val_scrollmle_itemeb8.npy"), "v80/freshpack/val_scrollmle_itemeb8.npy"),
                (str(OUT80 / "freshpack/test_scrollmle_itemeb8.npy"), "v80/freshpack/test_scrollmle_itemeb8.npy"),
                (str(OUT80 / "freshpack/val_scrollmle_krig14.npy"), "v80/freshpack/val_scrollmle_krig14.npy"),
                (str(OUT80 / "freshpack/test_scrollmle_krig14.npy"), "v80/freshpack/test_scrollmle_krig14.npy"),
            ])),
        ]

    if wave == "t1_r2_tgv2":
        tg2_dir = OUT80 / "transgraph_v2"
        items = [(str(p), f"v80/transgraph_v2/{p.name}") for p in sorted(tg2_dir.iterdir()) if p.is_file() and p.suffix == ".npy"]
        return [("v080_r2_tgv2_npy", True, _existing(items))]

    if wave == "t1_r2_tgv2_seq":
        tg2_dir = OUT80 / "transgraph_v2"
        items = [(str(p), f"v80/transgraph_v2/{p.name}") for p in sorted(tg2_dir.iterdir()) if p.is_file() and p.suffix == ".npz"]
        return [("v080_r2_tgv2_seq", False, _existing(items))]

    if wave == "t1_r2_ckpts":
        return [
            ("v080_r2_ckpts", False, _existing([
                (str(OUT80 / "gpu_outputs/mt26_d384_6l_cleankd_full/best_qsm.pt"), "v80/ckpts/mt26_ckd_full_best_qsm.pt"),
                (str(OUT80 / "gpu_outputs/mt26_d384_6l_cleankd_full/swa.pt"), "v80/ckpts/mt26_ckd_full_swa.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_cleankd_full/best_qsm.pt"), "v80/ckpts/ni2_v512_ckd_full_best_qsm.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_cleankd_pop/best_qsm.pt"), "v80/ckpts/ni2_v512_ckd_pop_best_qsm.pt"),
                (str(OUT80 / "gen12_zero_val_leak_teacher_lupi.npy"), "v80/gen12_zero_val_leak_teacher_lupi.npy"),
            ])),
        ]

    if wave == "t1_r2_s2":
        s2_dir = OUT80 / "stage2_anchors"
        r2 = [(str(p), f"v80/stage2_anchors/{p.name}") for p in sorted(s2_dir.glob("*gen12_r2_*")) if p.is_file()]
        r2.append((str(OUT80 / "gen12_zero_val_leak_teacher_lupi.npy"), "v80/gen12_zero_val_leak_teacher_lupi.npy"))
        return [("v080_r2_s2", True, _existing(r2))]

    if wave == "t1_omega_pack":
        return [
            ("v080_omega_teacher", False, _existing([
                (str(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy"), "v80/gen11_super_teacher_fp16.npy"),
                (str(OUT80 / "gpu_outputs/mt26_d384_6l_cleankd_full/best_qsm.pt"), "v80/ckpts/mt26_ckd_full_best_qsm.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "v80/ckpts/ni2_v512_full_best_qsm.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_cleankd_full/best_qsm.pt"), "v80/ckpts/ni2_v512_ckd_full_best_qsm.pt"),
            ])),
        ]

    raise ValueError(f"Unknown wave: {wave}")


class ColabHTTP:
    def __init__(self, session_name: str):
        self.session_name = session_name
        self.lock = threading.Lock()
        self.sess = requests.Session()
        self.last_refresh = 0.0
        self._refresh(force=True)

    def _refresh(self, force: bool = False):
        if force:
            state._sessions = None
            state.sync_sessions()
        s = state.get_session(self.session_name)
        self.url = s.url.rstrip("/")
        self.token = s.token
        self.last_refresh = time.time()

    def _maybe_refresh(self):
        if time.time() - self.last_refresh > 900:
            with self.lock:
                if time.time() - self.last_refresh > 900:
                    self._refresh(force=True)

    def mkdir_p(self, rel_dir: str):
        parts = [p for p in rel_dir.strip("/").split("/") if p]
        cur = ""
        for p in parts:
            cur = f"{cur}/{p}" if cur else p
            for attempt in range(5):
                try:
                    self._maybe_refresh()
                    r = self.sess.put(
                        f"{self.url}/api/contents/{cur}",
                        params={"authuser": "0", "colab-runtime-proxy-token": self.token},
                        json={"type": "directory"},
                        timeout=60,
                    )
                    if r.status_code in (200, 201, 409):
                        break
                    if r.status_code in (401, 403, 404):
                        self._refresh(force=True)
                    r.raise_for_status()
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(3 * (attempt + 1))

    def exists(self, rel_path: str) -> bool:
        for attempt in range(5):
            try:
                self._maybe_refresh()
                r = self.sess.get(
                    f"{self.url}/api/contents/{rel_path.strip('/')}",
                    params={"authuser": "0", "colab-runtime-proxy-token": self.token, "content": "0"},
                    timeout=60,
                )
                if r.status_code in (200, 404):
                    return r.status_code == 200
                if r.status_code in (401, 403):
                    self._refresh(force=True)
            except Exception:
                if attempt == 4:
                    raise
            time.sleep(3 * (attempt + 1))
        return False

    def list_dir_sizes(self, rel_dir: str) -> dict[str, int]:
        for attempt in range(5):
            try:
                self._maybe_refresh()
                r = self.sess.get(
                    f"{self.url}/api/contents/{rel_dir.strip('/')}",
                    params={"authuser": "0", "colab-runtime-proxy-token": self.token, "content": "1"},
                    timeout=60,
                )
                if r.status_code == 404:
                    return {}
                if r.status_code == 200:
                    return {
                        item["name"]: int(item["size"])
                        for item in (r.json().get("content") or [])
                        if item.get("type") == "file" and item.get("name") and item.get("size") is not None
                    }
            except Exception:
                if attempt == 4:
                    raise
            time.sleep(3 * (attempt + 1))
        return {}

    def put_bytes(self, rel_path: str, raw: bytes):
        b64 = base64.b64encode(raw).decode("ascii")
        payload = {
            "name": rel_path.split("/")[-1],
            "path": rel_path.strip("/"),
            "type": "file",
            "format": "base64",
            "content": b64,
            "chunk": 1,
        }
        last_err = None
        for attempt in range(6):
            try:
                self._maybe_refresh()
                with self.lock:
                    url, tok = self.url, self.token
                r = requests.put(
                    f"{url}/api/contents/{rel_path.strip('/')}",
                    params={"authuser": "0", "colab-runtime-proxy-token": tok},
                    json=payload,
                    timeout=180,
                )
                if r.status_code in (200, 201):
                    return
                if r.status_code in (401, 403, 404):
                    with self.lock:
                        self._refresh(force=True)
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:
                last_err = str(e)
            time.sleep(min(30, 3 * (attempt + 1)))
        raise RuntimeError(f"Failed PUT {rel_path}: {last_err}")


def run_colab_exec_shell(session: str, shell_cmd: str, timeout_s: int = 300) -> str:
    py_code = f"""
import subprocess, sys
r = subprocess.run({shell_cmd!r}, shell=True, executable="/bin/bash", text=True, capture_output=True)
if r.stdout: print(r.stdout, end="")
if r.stderr: print(r.stderr, file=sys.stderr, end="")
if r.returncode != 0:
    raise RuntimeError(f"shell rc={{r.returncode}}")
"""
    for attempt in range(4):
        try:
            r = subprocess.run(
                [COLAB_BIN, "exec", "-s", session, "--timeout", str(timeout_s)],
                input=py_code,
                text=True,
                capture_output=True,
                timeout=timeout_s + 30,
            )
            if r.returncode == 0:
                return r.stdout
            err_txt = r.stderr + r.stdout
        except subprocess.TimeoutExpired:
            err_txt = f"TimeoutExpired after {timeout_s + 30}s"
        if any(k in err_txt for k in ("429", "503", "Connection was lost", "timed out", "Timeout")):
            print(f"[sync] colab exec retry {attempt+1}/4 on {session} ({err_txt[-120:].strip()})", flush=True)
            if attempt >= 1:
                subprocess.run([COLAB_BIN, "restart-kernel", "-s", session], capture_output=True)
            time.sleep(8)
            continue
        raise RuntimeError(f"colab exec failed (rc={r.returncode}): {r.stderr[-400:]} {r.stdout[-400:]}")
    raise RuntimeError("colab exec exhausted retries")


def upload_bundle(http: ColabHTTP, session: str, bundle_name: str, compress: bool, pairs: list[tuple[str, str]],
                  chunk_mb: int = 16, workers: int = 6, force: bool = False):
    done_marker = f"content/avito/.done_{bundle_name}"
    if not force and http.exists(done_marker):
        print(f"[sync] SKIP {bundle_name} (already done)", flush=True)
        return
    if not pairs:
        print(f"[sync] SKIP {bundle_name} (empty)", flush=True)
        return

    stage_rel = f"content/_stage_{bundle_name}"
    http.mkdir_p(stage_rel)
    existing_sizes = http.list_dir_sizes(stage_rel) if (not compress and len(pairs) == 1) else {}

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"stage_{bundle_name}_"))
    try:
        for src, rel in pairs:
            dst_link = tmp_dir / rel
            dst_link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.abspath(src), dst_link)

        tar_cmd = ["nice", "-n", "10", "tar", "-chf", "-", "--exclude=__pycache__", "--exclude=*.pyc", "-C", str(tmp_dir), "."]
        t0 = time.time()
        chunk_bytes = chunk_mb * 1024 * 1024
        print(f"[sync] Streaming '{bundle_name}' -> {session} ({len(pairs)} items, compress={compress}, workers={workers})...", flush=True)

        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if compress:
            comp_bin = shutil.which("pigz")
            comp_cmd = ["nice", "-n", "10", comp_bin, "-p", "4", "-1"] if comp_bin else ["nice", "-n", "10", "gzip", "-1"]
            p_comp = subprocess.Popen(comp_cmd, stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p_tar.stdout.close()
            stream = p_comp.stdout
        else:
            p_comp = None
            stream = p_tar.stdout

        sem = threading.BoundedSemaphore(workers + 2)
        errors = []
        uploaded_bytes = 0
        lock = threading.Lock()
        hasher = hashlib.sha256()

        def _worker(idx: int, buf: bytes):
            nonlocal uploaded_bytes
            try:
                http.put_bytes(f"{stage_rel}/p_{idx:05d}.bin", buf)
                with lock:
                    uploaded_bytes += len(buf)
                    dt = time.time() - t0
                    mb = uploaded_bytes / (1024 ** 2)
                    if idx % 10 == 0 or len(buf) < chunk_bytes:
                        print(f"  [{bundle_name}] part {idx:04d} | {mb:7.1f} MB in {dt:5.1f}s ({mb/max(0.1,dt):4.2f} MB/s)", flush=True)
            except Exception as e:
                with lock:
                    errors.append(e)
            finally:
                sem.release()

        idx = 0
        ka_stop = threading.Event()
        def _keepalive_loop():
            while not ka_stop.wait(240):
                try:
                    subprocess.run(
                        [COLAB_BIN, "exec", "-s", session, "--timeout", "30"],
                        input="print('sync_ka')\n", text=True, capture_output=True, timeout=45,
                    )
                except Exception:
                    pass
        ka_thr = threading.Thread(target=_keepalive_loop, daemon=True)
        ka_thr.start()
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = []
                while True:
                    buf = bytearray()
                    while len(buf) < chunk_bytes:
                        piece = stream.read(chunk_bytes - len(buf))
                        if not piece:
                            break
                        buf.extend(piece)
                    if not buf:
                        break
                    b = bytes(buf)
                    hasher.update(b)
                    pname = f"p_{idx:05d}.bin"
                    if idx >= 1 and existing_sizes.get(pname) == len(b):
                        idx += 1
                        continue
                    sem.acquire()
                    if errors:
                        raise errors[0]
                    futs.append(ex.submit(_worker, idx, b))
                    idx += 1
                for f in futs:
                    f.result()
                if errors:
                    raise errors[0]
        finally:
            ka_stop.set()

        if p_comp is not None:
            p_comp.wait()
            if p_comp.returncode != 0:
                raise RuntimeError(f"compressor failed: {p_comp.stderr.read().decode()}")
        p_tar.wait()
        if p_tar.returncode != 0:
            raise RuntimeError(f"tar failed: {p_tar.stderr.read().decode()}")

        sha = hasher.hexdigest()
        dt_up = time.time() - t0
        mb_tot = uploaded_bytes / (1024 ** 2)
        print(f"[sync] Uploaded {bundle_name}: {idx} parts, {mb_tot:.1f} MB in {dt_up:.1f}s ({mb_tot/max(0.1,dt_up):.2f} MB/s)", flush=True)

        unpack_pipe = "(pigz -d 2>/dev/null || gzip -d) | tar -xf - -C /content/avito" if compress else "tar -xf - -C /content/avito"
        remote_cmd = (
            f"set -e; mkdir -p /content/avito; "
            f"GOT=$(cat /content/_stage_{bundle_name}/p_*.bin | sha256sum | awk '{{print $1}}'); "
            f"if [ \"$GOT\" != \"{sha}\" ]; then echo \"SHA_MISMATCH got=$GOT want={sha}\"; exit 3; fi; "
            f"cat /content/_stage_{bundle_name}/p_*.bin | {unpack_pipe}; "
            f"rm -rf /content/_stage_{bundle_name}; "
            f"echo {sha} > /content/avito/.done_{bundle_name}; "
            f"echo UNPACK_OK_{bundle_name}"
        )
        out = run_colab_exec_shell(session, remote_cmd)
        print(f"[sync] Unpacked {bundle_name}: {out.strip()}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--wave", required=True, choices=["t1_code", "t1_valtest", "t1_v70_vt", "t1_tg24", "t1_tr292k", "t1_mt24_ftreg", "t1_hfeat_fix", "t1_gen115", "t1_gen12_s2", "t1_ni2_v512_ckpts", "t1_onetrans_ckpts", "t1_meta_v6", "t1_cleankd", "t1_scrollmle_fp", "t1_r2_tgv2", "t1_r2_tgv2_seq", "t1_r2_ckpts", "t1_omega_pack", "t2_train", "t2_train_id"])
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    http = ColabHTTP(a.session)
    t0 = time.time()
    for bname, comp, pairs in get_bundles(a.wave):
        upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=a.chunk_mb, workers=a.workers, force=a.force)
    print(f"[sync] === WAVE {a.wave} on {a.session} COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
