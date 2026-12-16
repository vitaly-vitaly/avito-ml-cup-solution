#!/usr/bin/env python3
"""1-Second Pure-HTTP X-Ray Inspector for ALL Active Colab Sessions (ZERO kernel blocking!)."""
import base64
import requests
from colab_cli.common import state

TARGETS = [
    ("avito_t4_hm", ["content/avito/meta_v5.log", "content/avito/v80/outputs/meta_v5_k128_ndcg_solo"]),
    ("avito_t4_hm_2", ["content/avito/tg24.log", "content/avito/v80/outputs/tgv24_scrollmle_r2"]),
    ("avito_l4", ["content/avito/l4_meta_v5.log", "content/avito/v80/outputs/meta_v5_l4_k256_solo"]),
    ("avito_l4_2", ["content/avito/l4_2_onetrans_v3.log", "content/avito/tools"]),
    ("avito_tpu_v5e", ["content/avito/jax_sf_v5.log", "content/avito/v80/outputs/jax_sf_v5_full_ndcg15"]),
]

state._sessions = None
state.sync_sessions()
for name, paths in TARGETS:
    try:
        s = state.get_session(name)
    except Exception:
        print(f"\n=== {name}: NOT ACTIVE ===")
        continue
    base = s.url.rstrip("/")
    print(f"\n=== {name} ===")
    for p in paths:
        try:
            r = requests.get(
                f"{base}/api/contents/{p}",
                params={"authuser": "0", "colab-runtime-proxy-token": s.token, "content": "1"},
                timeout=20,
            )
            if not r.ok:
                print(f"  {p}: HTTP {r.status_code}")
                continue
            j = r.json()
            if j["type"] == "directory":
                items = [f"{x.get('name')}({(x.get('size') or 0)//1024}K)" for x in j["content"]]
                print(f"  DIR {p} ({len(items)}): {items[:14]}")
            else:
                txt = j["content"] if j["format"] == "text" else base64.b64decode(j["content"]).decode("utf-8", "replace")
                lines = txt.strip().splitlines()[-10:]
                print(f"  FILE {p} (last {len(lines)} lines):")
                for ln in lines:
                    print("    ", ln)
        except Exception as e:
            print(f"  {p}: ERR {e}")
