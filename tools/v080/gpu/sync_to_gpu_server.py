#!/usr/bin/env python3
"""v080 2-Stage SSH/rsync Sync Bundler for Dedicated GPU Server!

Usage:
  # Stage A (~18 GB, ~2-3 min): Starts Wave-1 GPU IMMEDIATELY (`TransGraph v2.3` + `FT_reg_GOLD6` on all 8 ckpts + `K=256` Stage-3!)
  python tools/v080/gpu/sync_to_gpu_server.py --host user@gpu-ip --port 22 --remote-dir /workspace/avito --stage A

  # Stage B (~80 GB, background stream during Wave-1): Full 3.15M train + 583.6M histories + train embeddings for Wave-2 (`OneTrans-v2`, `Foundation-584M-v2`, `BehavMetric-256`, `GPU-GBDT-3.15M`)!
  python tools/v080/gpu/sync_to_gpu_server.py --host user@gpu-ip --port 22 --remote-dir /workspace/avito --stage B

  # Code-only fast resync (~1 sec):
  python tools/v080/gpu/sync_to_gpu_server.py --host user@gpu-ip --port 22 --remote-dir /workspace/avito --stage code

  # Dry-run size audit (zero network calls):
  python tools/v080/gpu/sync_to_gpu_server.py --stage A --dry-run
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"


def get_items(stage: str) -> list[tuple[Path, str]]:
    code_items = [
        (ROOT / "avito", "avito"),
        (ROOT / "tools", "tools"),
        (ROOT / "configs", "configs"),
        (ROOT / "runs/v042/f5_physics.npz", "runs/v042/f5_physics.npz"),
        (ROOT / "artifacts/nn/clusters.pt", "artifacts/nn/clusters.pt"),
        (ROOT / "artifacts/random_feeds/train_adv.npy", "artifacts/random_feeds/train_adv.npy"),
    ]
    if stage == "code":
        return code_items

    if stage == "foundation":
        return code_items + [
            (ROOT / "artifacts/nn/train", "artifacts/nn/train"),
            (ROOT / "artifacts/nn/val", "artifacts/nn/val"),
            (ROOT / "artifacts/nn/test", "artifacts/nn/test"),
            (ROOT / "data/competition/train/item_embeddings", "data/competition/train/item_embeddings"),
            (ROOT / "data/competition/val/item_embeddings", "data/competition/val/item_embeddings"),
            (ROOT / "data/competition/test/item_embeddings", "data/competition/test/item_embeddings"),
        ]

    if stage == "A":
        return code_items + [
            # Val & Test NN + Embeddings + F32 + G16 old/v3 + HFEAT
            (ROOT / "artifacts/nn/val", "artifacts/nn/val"),
            (ROOT / "artifacts/nn/test", "artifacts/nn/test"),
            (ROOT / "data/competition/val/item_embeddings", "data/competition/val/item_embeddings"),
            (ROOT / "data/competition/test/item_embeddings", "data/competition/test/item_embeddings"),
            (Path("/data/avito_v042/f32/val_f1.npy"), "data_ext/f32/val_f1.npy"),
            (Path("/data/avito_v042/f32/val_f2.npy"), "data_ext/f32/val_f2.npy"),
            (Path("/data/avito_v042/f32/val_f3.npy"), "data_ext/f32/val_f3.npy"),
            (Path("/data/avito_v042/f32/val_f4.npy"), "data_ext/f32/val_f4.npy"),
            (Path("/data/avito_v042/f32/val_f5.npy"), "data_ext/f32/val_f5.npy"),
            (Path("/data/avito_v042/f32/test_f1.npy"), "data_ext/f32/test_f1.npy"),
            (Path("/data/avito_v042/f32/test_f2.npy"), "data_ext/f32/test_f2.npy"),
            (Path("/data/avito_v042/f32/test_f3.npy"), "data_ext/f32/test_f3.npy"),
            (Path("/data/avito_v042/f32/test_f4.npy"), "data_ext/f32/test_f4.npy"),
            (Path("/data/avito_v042/f32/test_f5.npy"), "data_ext/f32/test_f5.npy"),
            (Path("/data/avito_v042/global16/val_g16.npy"), "data_ext/global16/val_g16.npy"),
            (Path("/data/avito_v042/global16/test_g16.npy"), "data_ext/global16/test_g16.npy"),
            (Path("/data/avito_v042/global16/feature_names.json"), "data_ext/global16/feature_names.json"),
            (Path("/data/avito_v049_cpu/hfeat/val"), "data_ext/hfeat/val"),
            (Path("/data/avito_v049_cpu/hfeat/test"), "data_ext/hfeat/test"),
            (Path("/data/avito_v045/hivaze_feats/traj_enc"), "data_ext/hfeat/traj_enc"),
            (ROOT / "runs/v042/graph_svd64", "runs/v042/graph_svd64"),
            (ROOT / "runs/v042/causal_292k_graph_ev/val_gk_ev.npy", "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"),
            (ROOT / "runs/v042/causal_292k_graph_ev/test_gk_ev.npy", "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"),
            (ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy", "runs/v042/causal_292k_graph_ev/feeds_292k.npy"),
            # All 8 verified flagship checkpoints + Foundation + BehavMetric
            (SCR60 / "outputs/foundation_rope_584m/foundation_best.pt", "v60/outputs/foundation_rope_584m/foundation_best.pt"),
            (SCR60 / "outputs/behav_metric/behav_pure_encoder.pt", "v60/outputs/behav_metric/behav_pure_encoder.pt"),
            (SCR60 / "outputs/ni2_full_g4_e60/best_qsm.pt", "ckpts/ni2_e60.pt"),
            (SCR60 / "outputs/gen9_ni2_poplight/best_qsm.pt", "ckpts/ni2_pop.pt"),
            (SCR60 / "outputs/dcn_v2_g4_e60/best_qsm.pt", "ckpts/dcn_e60.pt"),
            (SCR60 / "outputs/dcn_v2_full_g16/best_qsm.pt", "ckpts/dcn_w1.pt"),
            (SCR60 / "outputs/slatepair_v2_g4_e52/best_qsm.pt", "ckpts/slate_e52.pt"),
            (SCR60 / "outputs/sim_qsm_g4_e34/best_qsm.pt", "ckpts/sim_e34.pt"),
            (Path("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt"), "ckpts/mt18.pt"),
            (Path("/data/avito_v045/MT17_edge_luo_g16_clean_s971/last.pt"), "ckpts/mt17.pt"),
            # v060 + v070 + v080 FreshPack v1-v6 + TransGraph compact dataset
            (SCR60 / "outputs/foundation_rope_584m/val_found12.npy", "v60/outputs/foundation_rope_584m/val_found12.npy"),
            (SCR60 / "outputs/foundation_rope_584m/test_found12.npy", "v60/outputs/foundation_rope_584m/test_found12.npy"),
            (SCR60 / "outputs/behav_metric/val_behav12.npy", "v60/outputs/behav_metric/val_behav12.npy"),
            (SCR60 / "outputs/behav_metric/test_behav12.npy", "v60/outputs/behav_metric/test_behav12.npy"),
            (SCR60 / "v060_feats_fp16", "v60/v060_feats_fp16"),
            (SCR60 / "clean_anchors", "v60/clean_anchors"),
            (SCR60 / "b_exam_curve.npy", "v60/b_exam_curve.npy"),
            (SCR70 / "g16_v3_clean/val_g16.npy", "v70/g16_v3_clean/val_g16.npy"),
            (SCR70 / "g16_v3_clean/test_g16.npy", "v70/g16_v3_clean/test_g16.npy"),
            (SCR70 / "g16_v3_clean/val_xp_imp_c50_ref.npy", "v70/g16_v3_clean/val_xp_imp_c50_ref.npy"),
            (SCR70 / "g16_v3_clean/test_xp_imp_c50_ref.npy", "v70/g16_v3_clean/test_xp_imp_c50_ref.npy"),
            (SCR70 / "crowd_f15_v1", "v70/crowd_f15_v1"),
            (SCR70 / "hgran20_v1", "v70/hgran20_v1"),
            (SCR70 / "transgraph_v1", "v70/transgraph_v1"),
            (OUT80 / "freshpack", "v80/freshpack"),
            (OUT80 / "zero_val_leak_teacher_val_lupi.npy", "v80/zero_val_leak_teacher_val_lupi.npy"),
            (OUT80 / "zero_val_leak_teacher_val_nocp.npy", "v80/zero_val_leak_teacher_val_nocp.npy"),
        ]

    if stage == "B":
        return [
            # Full 3.15M train + 583.6M histories + train embeddings + clean g16_v3 train + teacher!
            (ROOT / "artifacts/nn/train", "artifacts/nn/train"),
            (ROOT / "data/competition/train/item_embeddings", "data/competition/train/item_embeddings"),
            (Path("/data/avito_v042/f32/train_f1.npy"), "data_ext/f32/train_f1.npy"),
            (Path("/data/avito_v042/f32/train_f2.npy"), "data_ext/f32/train_f2.npy"),
            (Path("/data/avito_v042/f32/train_f3.npy"), "data_ext/f32/train_f3.npy"),
            (Path("/data/avito_v042/f32/train_f4.npy"), "data_ext/f32/train_f4.npy"),
            (Path("/data/avito_v042/f32/train_f5.npy"), "data_ext/f32/train_f5.npy"),
            (Path("/data/avito_v042/global16/train_g16.npy"), "data_ext/global16/train_g16.npy"),
            (SCR60 / "outputs/clean_mt18_teacher_fp16.npy", "v60/outputs/clean_mt18_teacher_fp16.npy"),
            (SCR70 / "b_exam_2d.npy", "v70/b_exam_2d.npy"),
        ]

    if stage == "wave2":
        return [
            (OUT80 / "exact_scroll_mle_v2.npz", "v80/exact_scroll_mle_v2.npz"),
            (OUT80 / "train_292k_pos.npy", "v80/train_292k_pos.npy"),
            (OUT80 / "train_292k_gen11_prior.npy", "v80/train_292k_gen11_prior.npy"),
            (OUT80 / "stage2_anchors/val_v080_gen11_r1_solo_nocp.npy", "v80/stage2_anchors/val_v080_gen11_r1_solo_nocp.npy"),
            (OUT80 / "stage2_anchors/test_v080_gen11_r1_solo_nocp.npy", "v80/stage2_anchors/test_v080_gen11_r1_solo_nocp.npy"),
            (OUT80 / "stage2_anchors/test_v080_gen11_final_hyb_solo.npy", "v80/stage2_anchors/test_v080_gen11_final_hyb_solo.npy"),
            (OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy", "v80/outputs/gen11_super_teacher_fp16.npy"),
            (OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt", "v80/outputs/ni2_v512_full/best_qsm.pt"),
            (OUT80 / "gpu_outputs/ni2_v512_pop/best_qsm.pt", "v80/outputs/ni2_v512_pop/best_qsm.pt"),
            (OUT80 / "gpu_outputs/foundation_v2_512/foundation_best.pt", "v80/outputs/foundation_v2_512/foundation_best.pt"),
            (OUT80 / "gpu_outputs/foundation_v2_512/val_found12.npy", "v80/outputs/foundation_v2_512/val_found12.npy"),
            (OUT80 / "gpu_outputs/foundation_v2_512/test_found12.npy", "v80/outputs/foundation_v2_512/test_found12.npy"),
            (OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt", "v80/outputs/behav_metric_256/behav_pure_encoder.pt"),
            (OUT80 / "gpu_outputs/behav_metric_256/val_behav12.npy", "v80/outputs/behav_metric_256/val_behav12.npy"),
            (OUT80 / "gpu_outputs/behav_metric_256/test_behav12.npy", "v80/outputs/behav_metric_256/test_behav12.npy"),
        ]

    if stage == "round2_cleankd":
        return code_items + [
            (ROOT / "artifacts/nn/val", "artifacts/nn/val"),
            (ROOT / "artifacts/nn/test", "artifacts/nn/test"),
            (ROOT / "artifacts/nn/train", "artifacts/nn/train"),
            (ROOT / "data/competition/val/item_embeddings", "data/competition/val/item_embeddings"),
            (ROOT / "data/competition/test/item_embeddings", "data/competition/test/item_embeddings"),
            (ROOT / "data/competition/train/item_embeddings", "data/competition/train/item_embeddings"),
            (Path("/data/avito_v042/f32"), "data_ext/f32"),
            (Path("/data/avito_v042/global16/val_g16.npy"), "data_ext/global16/val_g16.npy"),
            (Path("/data/avito_v042/global16/test_g16.npy"), "data_ext/global16/test_g16.npy"),
            (Path("/data/avito_v042/global16/train_g16.npy"), "data_ext/global16/train_g16.npy"),
            (Path("/data/avito_v042/global16/feature_names.json"), "data_ext/global16/feature_names.json"),
            (Path("/data/avito_v049_cpu/hfeat/val"), "data_ext/hfeat/val"),
            (Path("/data/avito_v049_cpu/hfeat/test"), "data_ext/hfeat/test"),
            (OUT80 / "exact_scroll_mle_v2.npz", "v80/exact_scroll_mle_v2.npz"),
            (OUT80 / "gen12_clean_super_teacher_fp16.npy", "v80/gen12_clean_super_teacher_fp16.npy"),
            (OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt", "v80/ckpts/ni2_v512_full_best_qsm.pt"),
            (OUT80 / "gpu_outputs/ni2_v512_pop/best_qsm.pt", "v80/ckpts/ni2_v512_pop_best_qsm.pt"),
        ]
    raise ValueError(f"Unknown stage {stage}")


def dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    tot = 0
    for root, _, files in os.walk(p):
        for fn in files:
            try:
                tot += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "B", "code", "foundation", "wave2", "round2_cleankd"], required=True)
    ap.add_argument("--host", default="", help="user@gpu-host")
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--key", default="", help="Optional SSH key path")
    ap.add_argument("--remote-dir", default="/workspace/avito")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    items = get_items(a.stage)
    tot_b = 0
    present = []
    for src, dst in items:
        if not src.exists():
            print(f"  [MISS] {src}")
            continue
        sz = dir_size_bytes(src)
        tot_b += sz
        present.append((src, dst, sz))
        if a.dry_run:
            print(f"  {sz/1e9:6.2f} GB | {src} -> {dst}")
    print(f"\n[STAGE {a.stage}] {len(present)}/{len(items)} items present | TOTAL = {tot_b/1e9:.2f} GB", flush=True)
    if a.dry_run:
        return
    assert a.host, "--host user@ip is required unless --dry-run!"

    ssh_cmd = f"ssh -p {a.port} -o StrictHostKeyChecking=no" + (f" -i {a.key}" if a.key else "")
    # Pre-create all remote parent directories in one SSH call
    dirs = sorted({f"{a.remote_dir}/{Path(dst).parent}" if src.is_file() else f"{a.remote_dir}/{dst}" for src, dst, _ in present})
    subprocess.check_call(ssh_cmd.split() + [a.host, "mkdir -p " + " ".join(dirs)])

    for src, dst, sz in present:
        src_str = str(src) + ("/" if src.is_dir() else "")
        dst_str = f"{a.host}:{a.remote_dir}/{dst}" + ("/" if src.is_dir() else "")
        print(f"  [rsync {sz/1e9:5.2f} GB] {dst} ...", flush=True)
        cmd = ["rsync", "-rltDh", "--no-o", "--no-g", "--no-p", "--info=progress2", "--partial", "-e", ssh_cmd, src_str, dst_str]
        subprocess.check_call(cmd)
    print(f"\n[DONE STAGE {a.stage} SYNC -> {a.host}:{a.remote_dir}]", flush=True)


if __name__ == "__main__":
    main()
