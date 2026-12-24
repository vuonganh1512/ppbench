#!/usr/bin/env bash
# OPTIONAL GPU extension (not used for the results in the paper).
# End-to-end run. Assumes >= 2 GPUs and internet for the corpus download.
set -euo pipefail
MODEL="${MODEL:-S}"
MB="${MB:-2}"
MICROBATCHES="${MICROBATCHES:-4,8,16,32}"
DTYPE="${DTYPE:-fp16}"
OUT="${OUT:-results}"
FIG="${FIG:-figures}"

echo "=== 0. environment ==="
python scripts/01_env_check.py

echo; echo "=== 0b. self-test ==="
python scripts/00_selftest.py

echo; echo "=== 1. per-pass timings (1 GPU) ==="
python scripts/02_profile_passes.py --models "$MODEL" \
    --micro-batch-sizes "1,$MB" --dtype "$DTYPE" --repeats 30 --out "$OUT"

echo; echo "=== 2. preflight (2 steps per schedule) ==="
python -m ppbench.runner --spawn --preflight --model "$MODEL" \
    --micro-batch-size 1 --dtype "$DTYPE" --out "$OUT" --tag preflight

echo; echo "=== 3. schedule sweep ==="
python -m ppbench.runner --spawn --model "$MODEL" --micro-batch-size "$MB" \
    --microbatches "$MICROBATCHES" --dtype "$DTYPE" --steps 20 --warmup 5 \
    --out "$OUT"

echo; echo "=== 4. analysis ==="
python scripts/03_analyze.py --results "$OUT" --figures "$FIG"
echo; cat "$OUT/summary.md"
