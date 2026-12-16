#!/usr/bin/env python3
"""High-speed parallel HTTP-chunked uploader for v070 breakthrough waves (strictly <=6 local pigz threads!).

Must be run with the google-colab-cli Python interpreter:
  $HOME/.local/share/uv/tools/google-colab-cli/bin/python sync_v070_to_colab.py -s <sess> --wave <name>

Waves:
  w1_tg      : Ultra-fast Wave-1 pack (code + val/test core + g16_v3_clean + v060_feats_fp16 + 7 Gen-9/10 ckpts +
               foundation/behav ckpts + compact transgraph_v1 dataset!). Zero 9.8GB full train emb needed!
  w2_core    : Full 3.15M train core for Wave-2 (PFD-v3 + OneTrans-Unified + GBDT-Super-45M)
  w2_g16     : 12GB train_g16.npy (needed only for Full-view OneTrans / PFD-v3 / GBDT-Super-45M; skip for Poplight!)
  w2_code    : Fast re-sync of v070 scripts only (~2 seconds!)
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
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
V070 = ROOT / "scratch/v070_assets"
KEY = str(Path.home() / ".ssh/id_ed25519_colab")


def _existing(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    return [(s, d) for s, d in pairs if Path(s).exists()]


def get_bundles(wave: str) -> list[tuple[str, bool, list[tuple[str, str]]]]:
    v070_code = [
        (str(p), f"v070/{p.name}")
        for p in sorted(V070.iterdir())
        if p.is_file() and p.suffix in (".py", ".sh", ".cpp", ".npy", ".npz")
    ]
    old_code = [
        (str(p), f"gpu_v060/{p.name}")
        for p in sorted(SCRATCH_OLD.iterdir())
        if p.is_file() and (p.suffix in (".py", ".sh", ".cpp") or p.name == "b_exam_curve.npy")
    ]

    if wave == "w2_code":
        return [("v070_scripts_only", True, v070_code)]

    if wave == "w1_tg":
        ckpts = _existing([
            (str(SCRATCH_OLD / "outputs/foundation_rope_584m/foundation_best.pt"), "runs/v060/foundation_rope_584m/foundation_best.pt"),
            (str(SCRATCH_OLD / "outputs/behav_metric/behav_pure_encoder.pt"), "runs/v060/behav_metric/behav_pure_encoder.pt"),
            (str(SCRATCH_OLD / "outputs/ni2_full_g4_e60/best_qsm.pt"), "ckpts/ni2_full_g4_e60_best_qsm.pt"),
            (str(SCRATCH_OLD / "outputs/gen9_ni2_poplight/best_qsm.pt"), "ckpts/gen9_ni2_poplight_best_qsm.pt"),
            (str(SCRATCH_OLD / "outputs/slatepair_v2_g4_e52/best_qsm.pt"), "ckpts/slatepair_v2_g4_e52_best_qsm.pt"),
            (str(SCRATCH_OLD / "outputs/dcn_v2_full_g16/best_qsm.pt"), "ckpts/dcn_v2_full_g16_best_qsm.pt"),
            (str(SCRATCH_OLD / "outputs/dcn_v2_g4_e60/best_qsm.pt"), "ckpts/dcn_v2_g4_e60_best_qsm.pt"),
            (str(SCRATCH_OLD / "outputs/sim_qsm_g4_e34/best_qsm.pt"), "ckpts/sim_qsm_g4_e34_best_qsm.pt"),
            ("/data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt", "ckpts/MT18_last.pt"),
            ("/data/avito_v045/MT17_edge_luo_g16_clean_s971/last.pt", "ckpts/MT17_last.pt"),
        ])
        extra_v060 = _existing([
            (str(SCRATCH_OLD / "outputs/foundation_rope_584m/val_found12.npy"), "gpu_v060/outputs/foundation_rope_584m/val_found12.npy"),
            (str(SCRATCH_OLD / "outputs/foundation_rope_584m/test_found12.npy"), "gpu_v060/outputs/foundation_rope_584m/test_found12.npy"),
            (str(SCRATCH_OLD / "outputs/behav_metric/val_behav12.npy"), "gpu_v060/outputs/behav_metric/val_behav12.npy"),
            (str(SCRATCH_OLD / "outputs/behav_metric/test_behav12.npy"), "gpu_v060/outputs/behav_metric/test_behav12.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/val_gold_ft23.npy"), "v060_feats_fp16/val_gold_ft23.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/test_gold_ft23.npy"), "v060_feats_fp16/test_gold_ft23.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/val_pos_coec10.npy"), "v060_feats_fp16/val_pos_coec10.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/test_pos_coec10.npy"), "v060_feats_fp16/test_pos_coec10.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/val_b2_evict.npy"), "v060_feats_fp16/val_b2_evict.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/test_b2_evict.npy"), "v060_feats_fp16/test_b2_evict.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/val_blg7_fz.npy"), "v060_feats_fp16/val_blg7_fz.npy"),
            (str(SCRATCH_OLD / "v060_feats_fp16/test_blg7_fz.npy"), "v060_feats_fp16/test_blg7_fz.npy"),
            (str(SCRATCH_OLD / "clean_anchors/val_gen10_final_solo.npy"), "clean_anchors/val_gen10_final_solo.npy"),
            (str(SCRATCH_OLD / "clean_anchors/test_gen10_final_solo.npy"), "clean_anchors/test_gen10_final_solo.npy"),
        ])
        return [
            ("v070_w1_code_ckpts", True, [
                (str(ROOT / "avito"), "avito"),
                (str(ROOT / "tools"), "tools"),
                (str(ROOT / "artifacts/nn/clusters.pt"), "artifacts/nn/clusters.pt"),
                (str(ROOT / "runs/v042/f5_physics.npz"), "runs/v042/f5_physics.npz"),
                (str(ROOT / "artifacts/random_feeds/train_adv.npy"), "artifacts/random_feeds/train_adv.npy"),
                ("/data/avito_v042/global16/feature_names.json", "global16/feature_names.json"),
            ] + v070_code + old_code + ckpts),
            ("v070_w1_val_test", True, [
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
                (str(V070 / "g16_v3_clean/val_g16.npy"), "g16_v3_clean/val_g16.npy"),
                (str(V070 / "g16_v3_clean/test_g16.npy"), "g16_v3_clean/test_g16.npy"),
                (str(V070 / "g16_v3_clean/val_xp_imp_c50_ref.npy"), "g16_v3_clean/val_xp_imp_c50_ref.npy"),
                (str(V070 / "g16_v3_clean/test_xp_imp_c50_ref.npy"), "g16_v3_clean/test_xp_imp_c50_ref.npy"),
                ("/data/avito_v045/hivaze_feats/val", "hivaze_feats/val"),
                ("/data/avito_v045/hivaze_feats/test", "hivaze_feats/test"),
                ("/data/avito_v045/hivaze_feats/traj_enc", "hivaze_feats/traj_enc"),
                (str(ROOT / "runs/v042/graph_svd64"), "runs/v042/graph_svd64"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/val_gk_ev.npy"),
                (str(ROOT / "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"), "runs/v042/causal_292k_graph_ev/test_gk_ev.npy"),
            ] + extra_v060),
            ("v070_w1_transgraph_data", True, [
                (str(V070 / "transgraph_v1"), "v070/transgraph_v1"),
                (str(V070 / "crowd_f15_v1"), "crowd_f15_v1"),
            ]),
        ]

    if wave == "w2_core":
        tr_hist = [
            "done.json", "feed_id.npy", "user_id.npy", "timestamp.npy", "h.npy", "m.npy",
            "user_embedding.npy",
            "history__item_id.npy", "history__item_id__embedding_idx.npy",
            "history__category_id.npy", "history__event_type.npy", "history__event_source.npy",
            "item_id.npy", "item_id__embedding_idx.npy", "category_id.npy", "target.npy", "pos.npy",
        ]
        tr_rest = [
            "cl.npy", "f1.npy", "f2.npy", "f3.npy", "f4.npy", "f5.npy",
            "pp_t1.npy", "pp_tx.npy", "pp_u.npy",
            "pq_gap.npy", "pq_t1.npy", "pq_tx.npy", "pq_u.npy", "pq_win.npy",
            "sc_cc.npy", "sc_cp.npy", "sc_ucc.npy", "sc_ucp.npy",
            "st_ic.npy", "st_ip.npy", "st_ucc.npy", "st_ucp.npy",
        ]
        return [
            ("v070_w2_tr_hist", True, [
                (str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}") for fn in tr_hist
            ] + [
                (str(ROOT / "data/competition/train/item_embeddings/data.meta"), "data/competition/train/item_embeddings/data.meta"),
            ]),
            ("v070_w2_tr_emb", False, [
                (str(ROOT / "data/competition/train/item_embeddings/data.memmap"), "data/competition/train/item_embeddings/data.memmap"),
            ]),
            ("v070_w2_tr_rest", True, [
                (str(ROOT / f"artifacts/nn/train/{fn}"), f"artifacts/nn/train/{fn}") for fn in tr_rest
            ]),
            ("v070_w2_tr_f32", True, [
                (f"/data/avito_v042/f32/train_f{k}.npy", f"f32/train_f{k}.npy") for k in (1, 2, 3, 4, 5)
            ]),
            ("v070_w2_tr_hfeat", True, [
                ("/data/avito_v045/hivaze_feats/train/covis3.npy", "hivaze_feats/train/covis3.npy"),
                ("/data/avito_v045/hivaze_feats/train/ctx21.npy", "hivaze_feats/train/ctx21.npy"),
                ("/data/avito_v045/hivaze_feats/train/xp_imp_c50.npy", "hivaze_feats/train/xp_imp_c50.npy"),
            ]),
        ]

    if wave == "w2_g16":
        return [
            ("v070_w2_tr_g16", True, [
                ("/data/avito_v042/global16/train_g16.npy", "global16/train_g16.npy"),
            ]),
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
    raise RuntimeError("colab ssh exhausted retries")


def upload_bundle(http: ColabHTTP, session: str, bundle_name: str, compress: bool, pairs: list[tuple[str, str]],
                  chunk_mb: int = 16, workers: int = 6, force: bool = False):
    done_marker = f"content/avito/.done_{bundle_name}"
    if not force and http.exists(done_marker):
        print(f"[sync] SKIP {bundle_name} (already done)", flush=True)
        return
    for src, _ in pairs:
        if not Path(src).exists():
            raise FileNotFoundError(f"Missing local source: {src}")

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
        print(f"[sync] Streaming '{bundle_name}' ({len(pairs)} items, compress={compress}, pigz<=6t, workers={workers})...", flush=True)

        p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if compress:
            comp_bin = shutil.which("pigz")
            comp_cmd = ["nice", "-n", "10", comp_bin, "-p", "6", "-1"] if comp_bin else ["nice", "-n", "10", "gzip", "-1"]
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
        out = run_colab_ssh(session, remote_cmd)
        print(f"[sync] Unpacked {bundle_name}: {out.strip()}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def start_kernel_keepalive(session: str, interval_s: int = 180) -> threading.Event:
    stop_ev = threading.Event()
    def _ping():
        while not stop_ev.is_set():
            try:
                subprocess.run(
                    ["colab", "exec", "-s", session, "--timeout", "30"],
                    input="import time; print('v070_ka', int(time.time()))\n",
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
    ap.add_argument("--wave", required=True, choices=["w1_tg", "w2_core", "w2_g16", "w2_code"])
    ap.add_argument("--chunk-mb", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    stop_ka = start_kernel_keepalive(a.session, interval_s=180)
    try:
        http = ColabHTTP(a.session)
        t0 = time.time()
        for bname, comp, pairs in get_bundles(a.wave):
            upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=a.chunk_mb, workers=a.workers, force=a.force)
        print(f"[sync] === WAVE {a.wave} COMPLETE in {time.time()-t0:.1f}s ===", flush=True)
    finally:
        stop_ka.set()


if __name__ == "__main__":
    main()
