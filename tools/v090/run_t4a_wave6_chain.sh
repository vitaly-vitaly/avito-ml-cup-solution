#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

echo "=== [CHAIN 1/2] Meta-v6-FULLFEED (m5e_allm + m6_wcat_tx_fwcp0 + m6_pair_tx_fwcp0, ALL 14,423 feeds!) ==="
bash /content/avito/tools/v090/run_t4a_meta_v6_fullfeed.sh

echo "=== [CHAIN 2/2] 278K Ultra-Pure Deep Tabular Neural (SetDCNv3-PLR-278K + TabM-PLR-278K) ==="
bash /content/avito/tools/v090/run_t4a_278k_tabneural.sh

echo "ALL_T4A_WAVE6_CHAIN_DONE"
