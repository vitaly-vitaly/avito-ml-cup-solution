#!/usr/bin/env python3
"""v090 targeted Colab uploader reusing ColabHTTP & upload_bundle from sync_v080_to_colab.py.

Run with google-colab-cli python:
  $HOME/.local/share/uv/tools/google-colab-cli/bin/python -u tools/v090/sync_v090_colab.py -s <sess> --wave <wave>

Waves:
  b_gold6         : Exact Dec-4 GOLD6 extras (v60, v70, runs/v042, traj_enc) + top-5 LIVE base ckpts + tools/v090
  c_mt20b_vt      : Minimal val/test files + gen11_super_teacher_fp16.npy + tools/v090 for MT20b on L4 #2
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.v080.sync_v080_to_colab import (
    OUT80, SCRATCH_OLD, V070, ColabHTTP, _existing, upload_bundle,
)

V45 = Path("/data/avito_v045")


def get_v090_bundles(wave: str):
    if wave == "b_gold6":
        return [
            ("v090_tools", True, _existing([
                (str(ROOT / "tools/v090"), "tools/v090"),
            ])),
            ("v090_gold6_feats", True, _existing([
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/val_found12.npy"), "v60/outputs/foundation_rope_584m/val_found12.npy"),
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/test_found12.npy"), "v60/outputs/foundation_rope_584m/test_found12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/val_behav12.npy"), "v60/outputs/behav_metric/val_behav12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/test_behav12.npy"), "v60/outputs/behav_metric/test_behav12.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/val_gold_ft23.npy"), "v60/v060_feats_fp16/val_gold_ft23.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/test_gold_ft23.npy"), "v60/v060_feats_fp16/test_gold_ft23.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/val_pos_coec10.npy"), "v60/v060_feats_fp16/val_pos_coec10.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/test_pos_coec10.npy"), "v60/v060_feats_fp16/test_pos_coec10.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/val_b2_evict.npy"), "v60/v060_feats_fp16/val_b2_evict.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/test_b2_evict.npy"), "v60/v060_feats_fp16/test_b2_evict.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/val_blg7_fz.npy"), "v60/v060_feats_fp16/val_blg7_fz.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16/test_blg7_fz.npy"), "v60/v060_feats_fp16/test_blg7_fz.npy"),
                (str(V070 / "crowd_f15_v1/val_crowd8.npy"), "v70/crowd_f15_v1/val_crowd8.npy"),
                (str(V070 / "crowd_f15_v1/test_crowd8.npy"), "v70/crowd_f15_v1/test_crowd8.npy"),
                (str(V070 / "hgran20_v1/val_hgran20.npy"), "v70/hgran20_v1/val_hgran20.npy"),
                (str(V070 / "hgran20_v1/test_hgran20.npy"), "v70/hgran20_v1/test_hgran20.npy"),
                (str(ROOT / "runs/v042/graph_svd64/val_graph_svd64.npy"), "runs/v042/graph_svd64/val_graph_svd64.npy"),
                (str(ROOT / "runs/v042/graph_svd64/test_graph_svd64.npy"), "runs/v042/graph_svd64/test_graph_svd64.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"),
                ("/data/avito_v045/hivaze_feats/traj_enc/val_pre.npy", "data_ext/hfeat/traj_enc/val_pre.npy"),
                ("/data/avito_v045/hivaze_feats/traj_enc/test_pre.npy", "data_ext/hfeat/traj_enc/test_pre.npy"),
            ])),
            ("v090_gold6_ckpts", False, _existing([
                (str(SCRATCH_OLD / "outputs/ni2_full_g4_e60/best_qsm.pt"), "ckpts/ni2_e60.pt"),
                (str(SCRATCH_OLD / "outputs/gen9_ni2_poplight/best_qsm.pt"), "ckpts/ni2_pop.pt"),
                (str(SCRATCH_OLD / "outputs/dcn_v2_g4_e60/best_qsm.pt"), "ckpts/dcn_e60.pt"),
                (str(SCRATCH_OLD / "outputs/slatepair_v2_g4_e52/best_qsm.pt"), "ckpts/slate_e52.pt"),
                (str(V45 / "MT18_edge_g16_pfdclean_s972/last.pt"), "ckpts/mt18.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "ckpts/ni2_v512_full.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_pop/best_qsm.pt"), "ckpts/ni2_v512_pop.pt"),
            ])),
        ]

    if wave == "c_mt20b_vt":
        return [
            ("v090_c_vt", True, _existing([
                (str(ROOT / "tools/v090"), "tools/v090"),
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
            ])),
            ("v090_c_teacher", False, _existing([
                (str(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy"), "v80/gen11_super_teacher_fp16.npy"),
            ])),
        ]

    if wave == "ft_omega_t4_lean":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        fp_vt = [
            (str(p), f"v80/freshpack/{p.name}")
            for p in sorted((OUT80 / "freshpack").iterdir())
            if p.is_file() and (p.name.startswith("val_") or p.name.startswith("test_")) and "scrollmle" not in p.name
        ]
        v60_vt = [
            (str(p), f"v60/v060_feats_fp16/{p.name}")
            for p in sorted((SCRATCH_OLD / "v060_feats_fp16").iterdir())
            if p.is_file() and (p.name.startswith("val_") or p.name.startswith("test_"))
        ]
        eb_vt = [
            (str(p), f"v80/v90_eb/{p.name}")
            for p in sorted((ROOT / "runs/v090/eb").iterdir())
            if p.is_file() and (p.name.startswith("val_") or p.name.startswith("test_"))
        ]
        return [
            ("v090_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_ft_extras_lean", False, _existing([
                (str(V070 / "g16_v3_clean"), "v70/g16_v3_clean"),
                (str(V070 / "crowd_f15_v1"), "v70/crowd_f15_v1"),
                (str(V070 / "hgran20_v1"), "v70/hgran20_v1"),
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/val_found12.npy"), "v60/outputs/foundation_rope_584m/val_found12.npy"),
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/test_found12.npy"), "v60/outputs/foundation_rope_584m/test_found12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/val_behav12.npy"), "v60/outputs/behav_metric/val_behav12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/test_behav12.npy"), "v60/outputs/behav_metric/test_behav12.npy"),
                (str(OUT80 / "gpu_outputs/foundation_v2_512/val_found12.npy"), "v80/outputs/foundation_v2_512/val_found12.npy"),
                (str(OUT80 / "gpu_outputs/foundation_v2_512/test_found12.npy"), "v80/outputs/foundation_v2_512/test_found12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/val_behav12.npy"), "v80/outputs/behav_metric_256/val_behav12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/test_behav12.npy"), "v80/outputs/behav_metric_256/test_behav12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v80/outputs/behav_metric_256/behav_pure_encoder.pt"),
                (str(OUT80 / "zero_val_leak_teacher_val_lupi.npy"), "v80/zero_val_leak_teacher_val_lupi.npy"),
            ] + fp_vt + v60_vt + eb_vt)),
            ("v090_ckpts", False, _existing([
                (str(ROOT / "runs/v090/gpu3/ni2_v512_omega_full_v2/best_qsm.pt"), "v90/outputs/ni2_v512_omega_full_v2/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu3/ni2_v512_omega_pop_v2/best_qsm.pt"), "v90/outputs/ni2_v512_omega_pop_v2/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu2/rankmixer_dcnv3_omega_full/best_qsm.pt"), "v90/outputs/rankmixer_dcnv3_omega_full/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu3/mt_ni_omega_v1_full/best_qsm.pt"), "v90/outputs/mt_ni_omega_v1_full/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo/pretrained_meta_v7.pt"), "v90/ckpts/pretrained_meta_v7.pt"),
                (str(SCRATCH_OLD / "outputs/ni2_full_g4_e60/best_qsm.pt"), "v90/ckpts/ni2_e60.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "v90/ckpts/ni2_v512_full.pt"),
            ])),
        ]

    if wave == "ft_omega_t4":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        return [
            ("v090_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_vt_core", False, _existing([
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
                (str(ROOT / "runs/v042/f5_physics.npz"), "runs/v042/f5_physics.npz"),
                (str(ROOT / "runs/v042/graph_svd64/val_graph_svd64.npy"), "runs/v042/graph_svd64/val_graph_svd64.npy"),
                (str(ROOT / "runs/v042/graph_svd64/test_graph_svd64.npy"), "runs/v042/graph_svd64/test_graph_svd64.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"),
                ("/data/avito_v045/hivaze_feats/traj_enc/val_pre.npy", "data_ext/hfeat/traj_enc/val_pre.npy"),
                ("/data/avito_v045/hivaze_feats/traj_enc/test_pre.npy", "data_ext/hfeat/traj_enc/test_pre.npy"),
            ])),
            ("v090_ft_extras", False, _existing([
                (str(V070 / "g16_v3_clean"), "v70/g16_v3_clean"),
                (str(V070 / "crowd_f15_v1"), "v70/crowd_f15_v1"),
                (str(V070 / "hgran20_v1"), "v70/hgran20_v1"),
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/val_found12.npy"), "v60/outputs/foundation_rope_584m/val_found12.npy"),
                (str(SCRATCH_OLD / "outputs/foundation_rope_584m/test_found12.npy"), "v60/outputs/foundation_rope_584m/test_found12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/val_behav12.npy"), "v60/outputs/behav_metric/val_behav12.npy"),
                (str(SCRATCH_OLD / "outputs/behav_metric/test_behav12.npy"), "v60/outputs/behav_metric/test_behav12.npy"),
                (str(SCRATCH_OLD / "v060_feats_fp16"), "v60/v060_feats_fp16"),
                (str(OUT80 / "freshpack"), "v80/freshpack"),
                (str(OUT80 / "gpu_outputs/foundation_v2_512/val_found12.npy"), "v80/outputs/foundation_v2_512/val_found12.npy"),
                (str(OUT80 / "gpu_outputs/foundation_v2_512/test_found12.npy"), "v80/outputs/foundation_v2_512/test_found12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/val_behav12.npy"), "v80/outputs/behav_metric_256/val_behav12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/test_behav12.npy"), "v80/outputs/behav_metric_256/test_behav12.npy"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v80/outputs/behav_metric_256/behav_pure_encoder.pt"),
                (str(OUT80 / "zero_val_leak_teacher_val_lupi.npy"), "v80/zero_val_leak_teacher_val_lupi.npy"),
                (str(ROOT / "runs/v090/eb"), "v80/v90_eb"),
            ])),
            ("v090_ckpts", False, _existing([
                (str(ROOT / "runs/v090/gpu3/ni2_v512_omega_full_v2/best_qsm.pt"), "v90/outputs/ni2_v512_omega_full_v2/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu3/ni2_v512_omega_pop_v2/best_qsm.pt"), "v90/outputs/ni2_v512_omega_pop_v2/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu2/rankmixer_dcnv3_omega_full/best_qsm.pt"), "v90/outputs/rankmixer_dcnv3_omega_full/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu3/mt_ni_omega_v1_full/best_qsm.pt"), "v90/outputs/mt_ni_omega_v1_full/best_qsm.pt"),
                (str(ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo/pretrained_meta_v7.pt"), "v90/ckpts/pretrained_meta_v7.pt"),
                (str(SCRATCH_OLD / "outputs/ni2_full_g4_e60/best_qsm.pt"), "v90/ckpts/ni2_e60.pt"),
                (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "v90/ckpts/ni2_v512_full.pt"),
            ])),
        ]

    if wave == "tabm_slate":
        return [
            ("v090_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ])),
            ("v090_tabm_slate", False, _existing([
                (str(ROOT / "runs/v090/tabm_slate_data"), "v90/tabm_slate_data"),
                (str(ROOT / "artifacts/nn/val/m.npy"), "artifacts/nn/val/m.npy"),
                (str(ROOT / "artifacts/nn/val/target.npy"), "artifacts/nn/val/target.npy"),
                (str(ROOT / "artifacts/nn/val/timestamp.npy"), "artifacts/nn/val/timestamp.npy"),
                (str(ROOT / "artifacts/nn/val/feed_id.npy"), "artifacts/nn/val/feed_id.npy"),
                (str(ROOT / "artifacts/nn/test/m.npy"), "artifacts/nn/test/m.npy"),
            ])),
        ]

    if wave == "t4_292k_neural":
        pk = ROOT / "runs/v090/t4_292k_pack"
        return [
            ("v090_t4_292k_assets", False, _existing([
                (str(OUT80 / "gpu_outputs/foundation_v2_512/foundation_best.pt"), "v90/ckpts/foundation_v2_512.pt"),
                (str(ROOT / "runs/v090/v090_deconf_tables.npz"), "v90/v090_deconf_tables.npz"),
                (str(pk / "train_p_rand_292k.npy"), "v90/t4_292k/train_p_rand_292k.npy"),
                (str(pk / "v090_god_teacher_292k_fp16.npy"), "v90/t4_292k/v090_god_teacher_292k_fp16.npy"),
                (str(pk / "nn/train"), "v90/t4_292k/nn/train"),
                (str(pk / "f32"), "v90/t4_292k/f32"),
                (str(pk / "global16"), "v90/t4_292k/global16"),
                (str(pk / "hfeat/train"), "v90/t4_292k/hfeat/train"),
            ])),
            ("v090_t4_292k_emb", False, _existing([
                (str(pk / "data/train/item_embeddings"), "v90/t4_292k/data/train/item_embeddings"),
            ])),
        ]

    if wave == "code_and_knn":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        return [
            ("v090_code_knn", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
                (str(ROOT / "runs/v090/eb/val_v090_veceb_knn18.npy"), "v80/v90_eb/val_v090_veceb_knn18.npy"),
                (str(ROOT / "runs/v090/eb/test_v090_veceb_knn18.npy"), "v80/v90_eb/test_v090_veceb_knn18.npy"),
            ] + top_py)),
        ]

    if wave == "meta_v8_assets":
        s2d = ROOT / "runs/v090/stage2_omega"
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        items = [
            (str(ROOT / "avito"), "avito"),
            (str(ROOT / "tools/v060"), "tools/v060"),
            (str(ROOT / "tools/v080"), "tools/v080"),
            (str(ROOT / "tools/v090"), "tools/v090"),
            (str(s2d / "val_folds42.npy"), "v90/meta_v8_s2/val_folds42.npy"),
        ] + top_py
        for fn in sorted(s2d.glob("*_wave2*_solo.npy")) + sorted(s2d.glob("*_wave2*_panel.npy")):
            items.append((str(fn), f"v90/meta_v8_s2/{fn.name}"))
        return [("v090_meta_v8_s2", False, _existing(items))]

    if wave == "code_only":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        return [
            ("v090_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
        ]

    if wave == "omega_l4_full":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        tr_core = [
            "done.json", "feed_id.npy", "user_id.npy", "timestamp.npy", "h.npy", "m.npy",
            "user_embedding.npy",
            "history__item_id.npy", "history__item_id__embedding_idx.npy", "history__category_id.npy",
            "history__event_type.npy", "history__event_source.npy",
            "item_id.npy", "item_id__embedding_idx.npy", "category_id.npy", "target.npy", "pos.npy",
            "cl.npy", "st_ic.npy", "st_ip.npy", "st_ucc.npy", "st_ucp.npy",
            "sc_cc.npy", "sc_cp.npy", "sc_ucc.npy", "sc_ucp.npy",
            "pq_gap.npy", "pq_t1.npy", "pq_tx.npy", "pq_u.npy", "pq_win.npy",
        ]
        return [
            ("v090_code", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_vt_core", False, _existing([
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
                (str(ROOT / "runs/v042/f5_physics.npz"), "runs/v042/f5_physics.npz"),
            ])),
            ("v090_l4_assets", False, _existing([
                (str(OUT80 / "gpu_outputs/foundation_v2_512/foundation_best.pt"), "v90/ckpts/foundation_v2_512.pt"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v90/ckpts/behav_pure_encoder.pt"),
                (str(ROOT / "runs/v090/v090_god_teacher_fp16.npy"), "v90/v090_god_teacher_fp16.npy"),
                (str(ROOT / "runs/v090/v090_deconf_tables.npz"), "v90/v090_deconf_tables.npz"),
                (str(ROOT / "runs/v090/train_p_rand_v2.npy"), "v90/train_p_rand_v2.npy"),
                (str(ROOT / "runs/v090/train_hindsight_pos_rows.npy"), "v90/train_hindsight_pos_rows.npy"),
                (str(ROOT / "runs/v090/gpu3/mt_ni_omega_v1_full/best_qsm.pt"), "v90/ckpts/mt_ni_omega_v1_full_st9k.pt"),
            ])),
            ("v090_l4_tr_nn", False, _existing(
                [(str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}") for fn in tr_core]
                + [(str(ROOT / "data/competition/train/item_embeddings/data.meta"), "data/competition/train/item_embeddings/data.meta")]
            )),
            ("v090_l4_tr_emb", False, _existing([
                (str(ROOT / "data/competition/train/item_embeddings/data.memmap"), "data/competition/train/item_embeddings/data.memmap"),
            ])),
            ("v090_l4_tr_f32", False, _existing([
                (f"/data/avito_v042/f32/train_f{k}.npy", f"data_ext/f32/train_f{k}.npy") for k in (1, 2, 3, 4, 5)
            ])),
            ("v090_l4_tr_g16", False, _existing([
                ("/data/avito_v042/global16/train_g16.npy", "data_ext/global16/train_g16.npy"),
            ])),
        ]

    if wave == "meta_v5_direct":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        pack_dir = ROOT / "runs/v090/meta_v5_pack"
        pack_files = [(str(p), f"v90/meta_v5_pack/{p.name}") for p in sorted(pack_dir.glob("*.npy"))]
        return [
            ("v090_code_m5", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_vt_emb_m5", False, _existing([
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
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v90/ckpts/behav_pure_encoder.pt"),
            ])),
            ("v090_meta_v5_pack", False, _existing(pack_files)),
        ]

    if wave == "meta_v5b_pack_only":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        pack_dir = ROOT / "runs/v090/meta_v5_pack"
        pack_files = [(str(p), f"v90/meta_v5_pack/{p.name}") for p in sorted(pack_dir.glob("*.npy"))]
        return [
            ("v090_code_m5b", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_meta_v5b_pack", False, _existing(pack_files)),
        ]

    if wave == "meta_v5c_delta":
        pack_dir = ROOT / "runs/v090/meta_v5_pack"
        return [
            ("v090_code_m5c", True, _existing([
                (str(ROOT / "tools/v090/train_meta_v5c_whitecat_gpu.py"), "tools/v090/train_meta_v5c_whitecat_gpu.py"),
                (str(ROOT / "tools/v090/run_meta_v5c_whitecat.sh"), "tools/v090/run_meta_v5c_whitecat.sh"),
            ])),
            ("v090_pc122_m5c", False, _existing([
                (str(pack_dir / "val_pure_content_v2_122.npy"), "v90/meta_v5_pack/val_pure_content_v2_122.npy"),
                (str(pack_dir / "test_pure_content_v2_122.npy"), "v90/meta_v5_pack/test_pure_content_v2_122.npy"),
            ])),
        ]

    if wave == "rawhist_l4_full":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        m5_dir = ROOT / "runs/v090/meta_v5_pack"
        rh_dir = ROOT / "runs/v090/rawhist_128k_pack"
        rh_files = [(str(p), f"v90/rawhist_128k_pack/{p.name}") for p in sorted(rh_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_l4", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_vt_l4", False, _existing([
                (str(ROOT / "artifacts/nn/val"), "artifacts/nn/val"),
                (str(ROOT / "artifacts/nn/test"), "artifacts/nn/test"),
                (str(ROOT / "data/competition/val/item_embeddings"), "data/competition/val/item_embeddings"),
                (str(ROOT / "data/competition/test/item_embeddings"), "data/competition/test/item_embeddings"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v90/ckpts/behav_pure_encoder.pt"),
                (str(m5_dir / "val_live.npy"), "v90/meta_v5_pack/val_live.npy"),
                (str(m5_dir / "val_live_fwd.npy"), "v90/meta_v5_pack/val_live_fwd.npy"),
                (str(m5_dir / "test_live.npy"), "v90/meta_v5_pack/test_live.npy"),
                (str(m5_dir / "val_ls2_cp.npy"), "v90/meta_v5_pack/val_ls2_cp.npy"),
                (str(m5_dir / "test_ls2_cp.npy"), "v90/meta_v5_pack/test_ls2_cp.npy"),
                (str(ROOT / "runs/v090/rawhist_whitecat_128k/rh_wc_128k_d128_s42/best_state.pt"), "v90/outputs/rawhist_whitecat_128k/rh_wc_128k_d128_s42/best_state.pt"),
            ])),
            ("v090_rh128k_l4", False, _existing(rh_files)),
        ]

    if wave == "meta_v5d_zvl16":
        pack_dir = ROOT / "runs/v090/meta_v5_pack"
        return [
            ("v090_code_m5d", True, _existing([
                (str(ROOT / "tools/v090/run_meta_v5d_zvl16_t4c.sh"), "tools/v090/run_meta_v5d_zvl16_t4c.sh"),
            ])),
            ("v090_zvl16_m5d", False, _existing([
                (str(pack_dir / "val_zvl16_stack.npy"), "v90/meta_v5_pack/val_zvl16_stack.npy"),
                (str(pack_dir / "test_zvl16_stack.npy"), "v90/meta_v5_pack/test_zvl16_stack.npy"),
            ])),
        ]

    if wave == "rawhist_shortmid_150k":
        sm_dir = ROOT / "runs/v090/rawhist_shortmid_150k_pack"
        sm_files = [(str(p), f"v90/rawhist_shortmid_150k_pack/{p.name}") for p in sorted(sm_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_sm150k", True, _existing([
                (str(ROOT / "tools/v090/train_rawhist_shortmid_dual_gpu.py"), "tools/v090/train_rawhist_shortmid_dual_gpu.py"),
                (str(ROOT / "tools/v090/run_l4a_shortmid_dual.sh"), "tools/v090/run_l4a_shortmid_dual.sh"),
            ])),
            ("v090_pack_sm150k", False, _existing(sm_files)),
        ]

    if wave == "t4a_set_dcnv3_292k":
        tm_dir = ROOT / "runs/v090/tabm_292k_pack"
        tm_files = [(str(p), f"v90/tabm_292k_pack/{p.name}") for p in sorted(tm_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_t4a", True, _existing([
                (str(ROOT / "tools/v090/train_tabm_click100_292k_gpu.py"), "tools/v090/train_tabm_click100_292k_gpu.py"),
                (str(ROOT / "tools/v090/train_set_dcnv3_plr_292k_gpu.py"), "tools/v090/train_set_dcnv3_plr_292k_gpu.py"),
                (str(ROOT / "tools/v090/run_t4a_set_dcnv3.sh"), "tools/v090/run_t4a_set_dcnv3.sh"),
            ])),
            ("v090_nn_cat_t4a", True, _existing([
                (str(ROOT / "artifacts/nn/val/m.npy"), "artifacts/nn/val/m.npy"),
                (str(ROOT / "artifacts/nn/val/category_id.npy"), "artifacts/nn/val/category_id.npy"),
                (str(ROOT / "artifacts/nn/test/m.npy"), "artifacts/nn/test/m.npy"),
                (str(ROOT / "artifacts/nn/test/category_id.npy"), "artifacts/nn/test/category_id.npy"),
            ])),
            ("v090_tabm_292k_t4a", False, _existing(tm_files)),
        ]

    if wave == "t4a_meta_v5e_omega":
        top_py = [(str(p), f"tools/{p.name}") for p in sorted((ROOT / "tools").glob("*.py"))]
        m5 = ROOT / "runs/v090/meta_v5_pack"
        return [
            ("v090_code_m5e", True, _existing([
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools/v060"), "tools/v060"),
                (str(ROOT / "tools/v070"), "tools/v070"),
                (str(ROOT / "tools/v080"), "tools/v080"),
                (str(ROOT / "tools/v090"), "tools/v090"),
            ] + top_py)),
            ("v090_vt_m5e", False, _existing([
                (str(ROOT / "artifacts/nn/val"), "artifacts/nn/val"),
                (str(ROOT / "artifacts/nn/test"), "artifacts/nn/test"),
                (str(ROOT / "data/competition/val/item_embeddings"), "data/competition/val/item_embeddings"),
                (str(ROOT / "data/competition/test/item_embeddings"), "data/competition/test/item_embeddings"),
                (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v90/ckpts/behav_pure_encoder.pt"),
            ])),
            ("v090_pack_m5e", False, _existing([
                (str(m5 / "val_live.npy"), "v90/meta_v5_pack/val_live.npy"),
                (str(m5 / "val_live_fwd.npy"), "v90/meta_v5_pack/val_live_fwd.npy"),
                (str(m5 / "test_live.npy"), "v90/meta_v5_pack/test_live.npy"),
                (str(m5 / "val_ls2_cp.npy"), "v90/meta_v5_pack/val_ls2_cp.npy"),
                (str(m5 / "test_ls2_cp.npy"), "v90/meta_v5_pack/test_ls2_cp.npy"),
                (str(m5 / "val_fctx10.npy"), "v90/meta_v5_pack/val_fctx10.npy"),
                (str(m5 / "test_fctx10.npy"), "v90/meta_v5_pack/test_fctx10.npy"),
                (str(m5 / "val_pure_content_v2_122.npy"), "v90/meta_v5_pack/val_pure_content_v2_122.npy"),
                (str(m5 / "test_pure_content_v2_122.npy"), "v90/meta_v5_pack/test_pure_content_v2_122.npy"),
                (str(m5 / "val_zvl_wave4_omega.npy"), "v90/meta_v5_pack/val_zvl_wave4_omega.npy"),
                (str(m5 / "test_zvl_wave4_omega.npy"), "v90/meta_v5_pack/test_zvl_wave4_omega.npy"),
            ])),
        ]

    if wave == "l4a_278k_ultrapure":
        u_dir = ROOT / "runs/v090/rawhist_278k_ultrapure_pack"
        u_files = [(str(p), f"v90/rawhist_278k_ultrapure_pack/{p.name}") for p in sorted(u_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_u278k", True, _existing([
                (str(ROOT / "tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py"), "tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py"),
                (str(ROOT / "tools/v090/train_rawhist_shortmid_dual_gpu.py"), "tools/v090/train_rawhist_shortmid_dual_gpu.py"),
                (str(ROOT / "tools/v090/run_l4a_278k_ultrapure.sh"), "tools/v090/run_l4a_278k_ultrapure.sh"),
            ])),
            ("v090_pack_u278k", False, _existing(u_files)),
        ]

    if wave == "t4a_meta_v6_delta":
        m5 = ROOT / "runs/v090/meta_v5_pack"
        eb = ROOT / "runs/v090/eb"
        return [
            ("v090_code_m6", True, _existing([
                (str(ROOT / "tools/v090/train_meta_v5c_whitecat_gpu.py"), "tools/v090/train_meta_v5c_whitecat_gpu.py"),
                (str(ROOT / "tools/v090/run_t4a_meta_v6_fullfeed.sh"), "tools/v090/run_t4a_meta_v6_fullfeed.sh"),
                (str(ROOT / "tools/v090/run_t4a_meta_v5f_496k_omega.sh"), "tools/v090/run_t4a_meta_v5f_496k_omega.sh"),
                (str(ROOT / "tools/v090/run_t4a_wave6_chain.sh"), "tools/v090/run_t4a_wave6_chain.sh"),
            ])),
            ("v090_pack_m6_delta", False, _existing([
                (str(m5 / "val_zvl_wave4_omega.npy"), "v90/meta_v5_pack/val_zvl_wave4_omega.npy"),
                (str(m5 / "test_zvl_wave4_omega.npy"), "v90/meta_v5_pack/test_zvl_wave4_omega.npy"),
                (str(eb / "val_weighted_cos8.npy"), "v90/meta_v5_pack/val_weighted_cos8.npy"),
                (str(eb / "test_weighted_cos8.npy"), "v90/meta_v5_pack/test_weighted_cos8.npy"),
            ])),
        ]

    if wave == "t4a_tabm_278k":
        tm_dir = ROOT / "runs/v090/tabm_278k_ultrapure_pack"
        tm_files = [(str(p), f"v90/tabm_278k_ultrapure_pack/{p.name}") for p in sorted(tm_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_t278k", True, _existing([
                (str(ROOT / "tools/v090/train_set_dcnv3_plr_292k_gpu.py"), "tools/v090/train_set_dcnv3_plr_292k_gpu.py"),
                (str(ROOT / "tools/v090/train_tabm_click100_292k_gpu.py"), "tools/v090/train_tabm_click100_292k_gpu.py"),
                (str(ROOT / "tools/v090/run_t4a_278k_tabneural.sh"), "tools/v090/run_t4a_278k_tabneural.sh"),
            ])),
            ("v090_pack_t278k", False, _existing(tm_files)),
        ]

    if wave == "l4a_ft_dual_allm":
        return [
            ("v090_code_ft_dual", True, _existing([
                (str(ROOT / "tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py"), "tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py"),
                (str(ROOT / "tools/v090/run_l4a_ft_dual_allm.sh"), "tools/v090/run_l4a_ft_dual_allm.sh"),
            ])),
        ]

    if wave == "l4a_496k_mega":
        u_dir = ROOT / "runs/v090/rawhist_496k_pack"
        u_files = [(str(p), f"v90/rawhist_496k_pack/{p.name}") for p in sorted(u_dir.iterdir()) if p.is_file()]
        return [
            ("v090_code_496k", True, _existing([
                (str(ROOT / "tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py"), "tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py"),
                (str(ROOT / "tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py"), "tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py"),
                (str(ROOT / "tools/v090/run_l4a_496k_sddcn_mega.sh"), "tools/v090/run_l4a_496k_sddcn_mega.sh"),
            ])),
            ("v090_pack_496k", False, _existing(u_files)),
        ]

    if wave == "l4a_496k_tx_mega":
        return [
            ("v090_code_496k_tx", True, _existing([
                (str(ROOT / "tools/v090/train_rawhist_shortmid_dual_gpu.py"), "tools/v090/train_rawhist_shortmid_dual_gpu.py"),
                (str(ROOT / "tools/v090/run_l4a_496k_tx_mega.sh"), "tools/v090/run_l4a_496k_tx_mega.sh"),
            ])),
        ]

    if wave == "t4a_meta_v5g_grand":
        m5 = ROOT / "runs/v090/meta_v5_pack"
        return [
            ("v090_code_m5g", True, _existing([
                (str(ROOT / "tools/v090/train_meta_v5c_whitecat_gpu.py"), "tools/v090/train_meta_v5c_whitecat_gpu.py"),
                (str(ROOT / "tools/v090/run_t4a_meta_v5g_grand.sh"), "tools/v090/run_t4a_meta_v5g_grand.sh"),
            ])),
            ("v090_pack_m5g_zvl", False, _existing([
                (str(m5 / "val_zvl_wave4_omega.npy"), "v90/meta_v5_pack/val_zvl_wave4_omega.npy"),
                (str(m5 / "test_zvl_wave4_omega.npy"), "v90/meta_v5_pack/test_zvl_wave4_omega.npy"),
            ])),
        ]

    if wave == "t4a_meta_v5h_ultra":
        m5 = ROOT / "runs/v090/meta_v5_pack"
        return [
            ("v090_code_m5h", True, _existing([
                (str(ROOT / "tools/v090/train_meta_v5c_whitecat_gpu.py"), "tools/v090/train_meta_v5c_whitecat_gpu.py"),
                (str(ROOT / "tools/v090/run_t4a_meta_v5h_ultra.sh"), "tools/v090/run_t4a_meta_v5h_ultra.sh"),
            ])),
            ("v090_pack_m5h_zvl", False, _existing([
                (str(m5 / "val_zvl_v5h_ultra.npy"), "v90/meta_v5_pack/val_zvl_v5h_ultra.npy"),
                (str(m5 / "test_zvl_v5h_ultra.npy"), "v90/meta_v5_pack/test_zvl_v5h_ultra.npy"),
            ])),
        ]

    raise ValueError(f"Unknown wave: {wave}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--wave", required=True, choices=["b_gold6", "c_mt20b_vt", "ft_omega_t4", "ft_omega_t4_lean", "code_and_knn", "t4_292k_neural", "meta_v8_assets", "tabm_slate", "code_only", "omega_l4_full", "meta_v5_direct", "meta_v5b_pack_only", "meta_v5c_delta", "rawhist_l4_full", "meta_v5d_zvl16", "rawhist_shortmid_150k", "t4a_set_dcnv3_292k", "t4a_meta_v5e_omega", "l4a_278k_ultrapure", "t4a_meta_v6_delta", "t4a_tabm_278k", "l4a_ft_dual_allm", "l4a_496k_mega", "l4a_496k_tx_mega", "t4a_meta_v5g_grand", "t4a_meta_v5h_ultra"])
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    http = ColabHTTP(a.session)
    t0 = time.time()
    for bname, comp, pairs in get_v090_bundles(a.wave):
        upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=a.chunk_mb, workers=a.workers, force=a.force)
    print(f"[v090_sync] === WAVE {a.wave} on {a.session} COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
