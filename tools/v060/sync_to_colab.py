#!/usr/bin/env python3
"""High-speed parallel HTTP-chunked uploader from local server to Colab GPU runtime.

Uses Colab's official Jupyter Contents API (`PUT /api/contents/...`) with 4 parallel
HTTP threads uploading 16 MB compressed chunks (zero SSH slot contention, zero HTTP 429!),
then unpacks cleanly on Colab via one quick `colab ssh` command.

Must be run with the `google-colab-cli` Python interpreter:
  $HOME/.local/share/uv/tools/google-colab-cli/bin/python sync_to_colab.py -s <sess> --wave 0
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from colab_cli.common import state

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
KEY = str(Path.home() / ".ssh/id_ed25519_colab")
REMOTE_BASE = "/content/avito"


def get_wave_bundles(wave: int) -> list[tuple[str, bool, list[tuple[str, str]]]]:
    """Return list of (bundle_name, compress_bool, [(local_path, rel_path_under_content_avito), ...])."""
    if wave == 0:
        code_files = [
            (str(p), f"gpu_v060/{p.name}")
            for p in sorted(SCRATCH.iterdir())
            if p.is_file() and (p.suffix in (".py", ".sh", ".cpp") or p.name == "b_exam_curve.npy")
        ]
        found_pt = SCRATCH / "outputs/foundation_rope_584m/foundation_best.pt"
        behav_pt = SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt"
        extra_pts = []
        if found_pt.exists():
            extra_pts.append((str(found_pt), "runs/v060/foundation_rope_584m/foundation_best.pt"))
        if behav_pt.exists():
            extra_pts.append((str(behav_pt), "runs/v060/behav_metric/behav_pure_encoder.pt"))
        return [
            ("w0_code_meta", True, [
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools"), "tools"),
                (str(ROOT / "artifacts/nn/clusters.pt"), "artifacts/nn/clusters.pt"),
                (str(ROOT / "runs/v042/f5_physics.npz"), "runs/v042/f5_physics.npz"),
                (str(ROOT / "artifacts/random_feeds/train_adv.npy"), "artifacts/random_feeds/train_adv.npy"),
                ("/data/avito_v042/global16/feature_names.json", "global16/feature_names.json"),
                ("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt", "ckpts/MT18_last.pt"),
                ("/data/avito_v045/MT17_edge_luo_g16_clean_s971/last.pt", "ckpts/MT17_last.pt"),
                ("/data/avito_v044/MR3_MegaV2_d384/best_qsm.pt", "ckpts/MR3_best_qsm.pt"),
                ("/data/avito_v044/DIR2_DeepInt_G16/best_qsm.pt", "ckpts/DIR2_best_qsm.pt"),
            ] + code_files + extra_pts),
            ("w0_val_test_core", True, [
                (str(ROOT / "artifacts/nn/val"), "artifacts/nn/val"),
                (str(ROOT / "artifacts/nn/test"), "artifacts/nn/test"),
                (str(ROOT / "data/competition/val/item_embeddings"), "data/competition/val/item_embeddings"),
                (str(ROOT / "data/competition/test/item_embeddings"), "data/competition/test/item_embeddings"),
                ("/data/avito_v042/f32/val_f1.npy", "f32/val_f1.npy"),
                ("/data/avito_v042/f32/val_f2.npy", "f32/val_f2.npy"),
                ("/data/avito_v042/f32/val_f3.npy", "f32/val_f3.npy"),
                ("/data/avito_v042/f32/val_f4.npy", "f32/val_f4.npy"),
                ("/data/avito_v042/f32/val_f5.npy", "f32/val_f5.npy"),
                ("/data/avito_v042/f32/test_f1.npy", "f32/test_f1.npy"),
                ("/data/avito_v042/f32/test_f2.npy", "f32/test_f2.npy"),
                ("/data/avito_v042/f32/test_f3.npy", "f32/test_f3.npy"),
                ("/data/avito_v042/f32/test_f4.npy", "f32/test_f4.npy"),
                ("/data/avito_v042/f32/test_f5.npy", "f32/test_f5.npy"),
                ("/data/avito_v042/global16/val_g16.npy", "global16/val_g16.npy"),
                ("/data/avito_v042/global16/test_g16.npy", "global16/test_g16.npy"),
            ]),
            ("w0_val_test_feats", True, [
                ("/data/avito_v045/hivaze_feats/val", "hivaze_feats/val"),
                ("/data/avito_v045/hivaze_feats/test", "hivaze_feats/test"),
                ("/data/avito_v045/hivaze_feats/traj_enc", "hivaze_feats/traj_enc"),
                ("/data/avito_v049_cpu/live_graph/val_lg36.npy", "live_feats/val_lg36.npy"),
                ("/data/avito_v049_cpu/live_graph/test_lg36.npy", "live_feats/test_lg36.npy"),
                ("/data/avito_v049_cpu/semantic_live/val_sem24.npy", "live_feats/val_sem24.npy"),
                ("/data/avito_v049_cpu/semantic_live/test_sem24.npy", "live_feats/test_sem24.npy"),
                (str(ROOT / "runs/v042/graph_svd64"), "runs/v042/graph_svd64"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"),
            ] + [
                pair for pair in [
                    (str(SCRATCH / "outputs/foundation_rope_584m/val_found12.npy"), "gpu_v060/outputs/foundation_rope_584m/val_found12.npy"),
                    (str(SCRATCH / "outputs/foundation_rope_584m/test_found12.npy"), "gpu_v060/outputs/foundation_rope_584m/test_found12.npy"),
                    (str(SCRATCH / "outputs/behav_metric/val_behav12.npy"), "gpu_v060/outputs/behav_metric/val_behav12.npy"),
                    (str(SCRATCH / "outputs/behav_metric/test_behav12.npy"), "gpu_v060/outputs/behav_metric/test_behav12.npy"),
                    (str(SCRATCH / "clean_anchors/test_v060m1_final.npy"), "gpu_v060/priv_teacher_test_v060m1.npy"),
                ] if Path(pair[0]).exists()
            ]),
        ]

    if wave == 1:
        tr_hist = [
            "done.json", "feed_id.npy", "user_id.npy", "timestamp.npy", "h.npy", "m.npy",
            "user_embedding.npy",
            "history__item_id.npy", "history__item_id__embedding_idx.npy",
            "history__category_id.npy", "history__event_type.npy", "history__event_source.npy",
            "item_id.npy", "item_id__embedding_idx.npy", "category_id.npy", "target.npy", "pos.npy",
        ]
        return [
            ("w1_train_hist_ids", True, [
                (str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}")
                for fn in tr_hist
            ] + [
                (str(ROOT / "data/competition/train/item_embeddings/data.meta"), "data/competition/train/item_embeddings/data.meta"),
            ]),
            ("w1_train_item_emb", False, [
                (str(ROOT / "data/competition/train/item_embeddings/data.memmap"), "data/competition/train/item_embeddings/data.memmap"),
            ]),
        ]

    if wave == 2:
        tr_rest = [
            "cl.npy", "f1.npy", "f2.npy", "f3.npy", "f4.npy", "f5.npy",
            "pp_t1.npy", "pp_tx.npy", "pp_u.npy",
            "pq_gap.npy", "pq_t1.npy", "pq_tx.npy", "pq_u.npy", "pq_win.npy",
            "sc_cc.npy", "sc_cp.npy", "sc_ucc.npy", "sc_ucp.npy",
            "st_ic.npy", "st_ip.npy", "st_ucc.npy", "st_ucp.npy",
        ]
        return [
            ("w2_train_nn_rest", True, [
                (str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}")
                for fn in tr_rest
            ]),
            ("w2_train_f32", True, [
                (f"/data/avito_v042/f32/train_f{k}.npy", f"f32/train_f{k}.npy")
                for k in (1, 2, 3, 4, 5)
            ]),
            ("w2_train_g16", True, [
                ("/data/avito_v042/global16/train_g16.npy", "global16/train_g16.npy"),
            ]),
        ]

    if wave == 3:
        return [
            ("w3_v060_feats_fp16", True, [
                (str(SCRATCH / "v060_feats_fp16"), "v060_feats_fp16"),
            ]),
        ]

    if wave == 4:
        # Locally cached clean MT18 teacher (saves 25 min on EVERY Wave-2/3 VM!)
        pairs = []
        mt18_t = SCRATCH / "outputs/clean_mt18_teacher_fp16.npy"
        if mt18_t.exists():
            pairs.append((str(mt18_t), "hivaze_feats/train/clean_mt18_teacher_fp16.npy"))
        return [("w4_cached_teacher", True, pairs)] if pairs else []

    if wave == 5:
        # Ultra-light Gen-10 FT_reg_GOLD4 + Top-64 Meta v3 pack (ZERO train data! ~30s upload!)
        pairs = []
        for fn in ("val_gold_ft23.npy", "test_gold_ft23.npy", "val_pos_coec10.npy", "test_pos_coec10.npy",
                   "val_b2_evict.npy", "test_b2_evict.npy", "val_blg7_fz.npy", "test_blg7_fz.npy"):
            p = SCRATCH / "v060_feats_fp16" / fn
            if p.exists():
                pairs.append((str(p), f"v060_feats_fp16/{fn}"))
        for name in ("ni2_full_g4_e60", "gen9_ni2_poplight", "slatepair_v2_g4_e52",
                     "dcn_v2_full_g16", "dcn_v2_g4_e60", "sim_qsm_g4_e34"):
            p = SCRATCH / "outputs" / name / "best_qsm.pt"
            if p.exists():
                pairs.append((str(p), f"ckpts/{name}_best_qsm.pt"))
        return [("w5_gen10_ckpts_gold23", True, pairs)] if pairs else []

    if wave == 6:
        # Ultra-fast Stage-3 Top-64 Meta v3 bundle (final anchor + 26-col panel + 10-col fctx + scripts! ~20s upload!)
        pairs = []
        for fn in ("val_gen10_final_solo.npy", "test_gen10_final_solo.npy",
                   "val_gen10_final_panel.npy", "test_gen10_final_panel.npy",
                   "val_gen10_final_fctx.npy", "test_gen10_final_fctx.npy"):
            p = SCRATCH / "clean_anchors" / fn
            if p.exists():
                pairs.append((str(p), f"clean_anchors/{fn}"))
        for fn in ("run_gpu_n5_meta_v3.sh", "run_gpu_n6_meta_v3.sh", "train_top64_meta_v3_gpu.py"):
            p = SCRATCH / fn
            if p.exists():
                pairs.append((str(p), f"gpu_v060/{fn}"))
        return [("w6_gen10_final_meta_v3", True, pairs)] if pairs else []

    if wave == 20:
        # Poplight-only wave 2: skips the 12 GB w2_train_g16 bundle (saves ~25 min upload!)
        tr_rest = [
            "cl.npy", "f1.npy", "f2.npy", "f3.npy", "f4.npy", "f5.npy",
            "pp_t1.npy", "pp_tx.npy", "pp_u.npy",
            "pq_gap.npy", "pq_t1.npy", "pq_tx.npy", "pq_u.npy", "pq_win.npy",
            "sc_cc.npy", "sc_cp.npy", "sc_ucc.npy", "sc_ucp.npy",
            "st_ic.npy", "st_ip.npy", "st_ucc.npy", "st_ucp.npy",
        ]
        return [
            ("w2_train_nn_rest", True, [
                (str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}")
                for fn in tr_rest
            ]),
            ("w2_train_f32", True, [
                (f"/data/avito_v042/f32/train_f{k}.npy", f"f32/train_f{k}.npy")
                for k in (1, 2, 3, 4, 5)
            ]),
        ]

    raise ValueError(f"Unknown wave {wave}")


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
                    data = r.json()
                    out = {}
                    for item in data.get("content") or []:
                        if item.get("type") == "file" and item.get("name") and item.get("size") is not None:
                            out[item["name"]] = int(item["size"])
                    return out
            except Exception:
                if attempt == 4:
                    raise
            time.sleep(3 * (attempt + 1))
        return {}

    def put_bytes(self, rel_path: str, raw: bytes):
        b64 = base64.b64encode(raw).decode("ascii")
        name = rel_path.split("/")[-1]
        payload = {
            "name": name,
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


def run_colab_ssh(session: str, remote_cmd: str):
    for attempt in range(5):
        r = subprocess.run(
            ["colab", "ssh", "-s", session, "-i", KEY, "--", remote_cmd],
            capture_output=True, text=True,
        )
        if r.returncode == 0:
            return r.stdout
        if "429" in (r.stderr + r.stdout):
            time.sleep(5)
            continue
        raise RuntimeError(f"colab ssh failed (rc={r.returncode}): {r.stderr[-400:]} {r.stdout[-400:]}")
    raise RuntimeError(f"colab ssh exhausted retries: {r.stderr[-400:]}")


def upload_bundle(http: ColabHTTP, session: str, bundle_name: str, compress: bool, pairs: list[tuple[str, str]],
                  chunk_mb: int = 16, workers: int = 4, force: bool = False):
    done_marker = f"content/avito/.done_{bundle_name}"
    if not force and http.exists(done_marker):
        print(f"[sync] SKIP {bundle_name} (already done on Colab)", flush=True)
        return

    for src, _ in pairs:
        if not Path(src).exists():
            raise FileNotFoundError(f"Missing local source: {src}")

    stage_rel = f"content/_stage_{bundle_name}"
    http.mkdir_p(stage_rel)
    existing_sizes = http.list_dir_sizes(stage_rel) if (not compress and len(pairs) == 1) else {}
    if existing_sizes:
        print(f"[sync] Found {len(existing_sizes)} existing staged parts in {stage_rel} (resuming idx>=1 matching size!)", flush=True)

    # Create lightweight symlink staging dir (0 bytes copied!) so tar preserves exact relative paths
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"stage_{bundle_name}_"))
    try:
        for src, rel in pairs:
            dst_link = tmp_dir / rel
            dst_link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.abspath(src), dst_link)

        # Build tar (dereference symlinks via -h) optionally piped through pigz -1
        tar_cmd = ["tar", "-chf", "-", "--exclude=__pycache__", "--exclude=*.pyc", "-C", str(tmp_dir), "."]
        t0 = time.time()
        chunk_bytes = chunk_mb * 1024 * 1024
        print(f"[sync] Streaming bundle '{bundle_name}' (compress={compress}, chunk={chunk_mb}MB, workers={workers})...", flush=True)

        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if compress:
            comp_bin = shutil.which("pigz") or "gzip"
            p_comp = subprocess.Popen([comp_bin, "-1"], stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p_tar.stdout.close()
            stream = p_comp.stdout
        else:
            p_comp = None
            stream = p_tar.stdout

        sem = threading.BoundedSemaphore(workers + 2)
        errors = []
        uploaded_bytes = 0
        skipped_parts = 0
        lock = threading.Lock()
        hasher = hashlib.sha256()

        def _worker(idx: int, buf: bytes):
            nonlocal uploaded_bytes
            try:
                http.put_bytes(f"{stage_rel}/p_{idx:05d}.bin", buf)
                with lock:
                    uploaded_bytes += len(buf)
                    dt = time.time() - t0
                    mb = uploaded_bytes / (1024**2)
                    if idx % 5 == 0 or len(buf) < chunk_bytes:
                        print(f"  [{bundle_name}] part {idx:04d} | {mb:7.1f} MB sent in {dt:6.1f}s ({mb/max(0.1,dt):4.2f} MB/s wire)", flush=True)
            except Exception as e:
                with lock:
                    errors.append(e)
            finally:
                sem.release()

        idx = 0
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
                    skipped_parts += 1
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
        if skipped_parts:
            print(f"[sync] Resumed {bundle_name}: skipped {skipped_parts} already-uploaded parts!", flush=True)

        if p_comp is not None:
            p_comp.wait()
            if p_comp.returncode != 0:
                raise RuntimeError(f"compressor failed: {p_comp.stderr.read().decode()}")
        p_tar.wait()
        if p_tar.returncode != 0:
            raise RuntimeError(f"tar failed: {p_tar.stderr.read().decode()}")

        sha = hasher.hexdigest()
        dt_up = time.time() - t0
        mb_tot = uploaded_bytes / (1024**2)
        print(f"[sync] Uploaded {bundle_name}: {idx} parts, {mb_tot:.1f} MB wire in {dt_up:.1f}s ({mb_tot/max(0.1,dt_up):.2f} MB/s) sha={sha[:12]}", flush=True)

        # Verify SHA + unpack atomically on Colab + cleanup staging chunks!
        unpack_pipe = "pigz -d | tar -xf - -C /content/avito" if compress else "tar -xf - -C /content/avito"
        remote_cmd = (
            f"set -e; mkdir -p /content/avito; "
            f"GOT=$(cat /content/_stage_{bundle_name}/p_*.bin | sha256sum | awk '{{print $1}}'); "
            f"if [ \"$GOT\" != \"{sha}\" ]; then echo \"SHA_MISMATCH got=$GOT want={sha}\"; exit 3; fi; "
            f"cat /content/_stage_{bundle_name}/p_*.bin | {unpack_pipe}; "
            f"rm -rf /content/_stage_{bundle_name}; "
            f"echo {sha} > /content/avito/.done_{bundle_name}; "
            f"echo UNPACK_OK_{bundle_name}"
        )
        t1 = time.time()
        out = run_colab_ssh(session, remote_cmd)
        print(f"[sync] Unpacked {bundle_name} in {time.time()-t1:.1f}s: {out.strip()}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def start_kernel_keepalive(session: str, interval_s: int = 180) -> threading.Event:
    stop_ev = threading.Event()
    def _ping():
        while not stop_ev.is_set():
            try:
                subprocess.run(
                    ["colab", "exec", "-s", session, "--timeout", "30"],
                    input="import time; print('sync_ka', int(time.time()))\n",
                    text=True, capture_output=True, timeout=45,
                )
            except Exception:
                pass
            stop_ev.wait(interval_s)
    t = threading.Thread(target=_ping, daemon=True)
    t.start()
    return stop_ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--wave", type=int, required=True, choices=[0, 1, 2, 3, 4, 5, 6, 20])
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    stop_ka = start_kernel_keepalive(a.session, interval_s=180)
    try:
        http = ColabHTTP(a.session)
        bundles = get_wave_bundles(a.wave)
        t0 = time.time()
        for bname, comp, pairs in bundles:
            upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=a.chunk_mb, workers=a.workers, force=a.force)
        print(f"[sync] === WAVE {a.wave} ALL COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    finally:
        stop_ka.set()


if __name__ == "__main__":
    main()
