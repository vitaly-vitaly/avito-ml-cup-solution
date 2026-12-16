#!/usr/bin/env bash
set -uo pipefail
cd /workspace/avito
exec 9>/tmp/avito-next-event-pilot.lock
flock -n 9 || exit 2
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10
export OPENBLAS_NUM_THREADS=1
mkdir -p runs/seq/next_event
: > runs/next_event_pilot_status.tsv
rm -f runs/next_event_pilot_done.txt
for spec in E0:none E1:next-event E2:supervised; do
    IFS=: read -r name mode <<< "$spec"
    if [ -f "runs/seq/next_event/$name/log.json" ]; then
        python - "$name" "$mode" <<'PY'
import hashlib,json,pathlib,sys
root=pathlib.Path('runs/seq/next_event')/sys.argv[1]
x=json.loads((root/'log.json').read_text())
expected={'mode':sys.argv[2],'warmup_steps':'2000','adapt_steps':'1200','seed':'83','budget':'700','max_feeds':'8','batch_size':'32','context_length':'64','lr':'3e-05'}
if x['source_sha256']!=hashlib.sha256(pathlib.Path('avito/next_event_pilot.py').read_bytes()).hexdigest():
    raise SystemExit('Existing pilot result uses different code')
if any(x['args'].get(k)!=v for k,v in expected.items()) or not (root/'model.pt').exists() or not (root/'val_scores.npy').exists():
    raise SystemExit('Existing pilot result differs from the fixed protocol or is incomplete')
PY
        if [ "$?" -ne 0 ]; then
            exit 3
        fi
        printf '%s\t%s\talready_complete\n' "$name" "$mode" >> runs/next_event_pilot_status.tsv
        continue
    fi
    timeout --kill-after=30 1200 python -m avito.next_event_pilot \
        --output "runs/seq/next_event/$name" --init runs/seq/dual_init/L1.pt --mode "$mode" \
        --warmup-steps 2000 --adapt-steps 1200 --lr 3e-5 --budget 700 --max-feeds 8 \
        --batch-size 32 --context-length 64 --cuda-fraction 0.015 --threads 2 --workers 2 --seed 83 \
        > "runs/seq/next_event/$name.log" 2>&1
    code=$?
    printf '%s\t%s\t%s\n' "$name" "$mode" "$code" >> runs/next_event_pilot_status.tsv
    if [ "$code" -ne 0 ]; then
        break
    fi
done
date -u +%FT%TZ > runs/next_event_pilot_done.txt
