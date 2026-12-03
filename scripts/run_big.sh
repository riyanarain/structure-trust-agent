#!/usr/bin/env bash
# Tier 1: every result that needs only cheap, no-tools model calls, on all proteins with scoreable domain pairs.
# Resumable: finished results are skipped and repeated model calls come from the cache.
# Usage (key already exported in this shell):  MODEL=gemini-3.8-flash OUT=runs/big bash scripts/run_big.sh
set -euo pipefail
MODEL=${MODEL:-gemini-3.8-flash}
OUT=${OUT:-runs/big}
CFG=${CFG:-config_fs.json}

echo "== baselines and evidence conditions =="
strustagent --config "$CFG" run --out "$OUT" --model "$MODEL" --require-pairs \
  --methods plddt_threshold pae_threshold notools:text notools:image notools:both

echo "== image designs =="
strustagent --config "$CFG" run --out "$OUT" --model "$MODEL" --require-pairs \
  --methods notools:struct notools:matrix notools:imgprof notools:imgpae notools:imgcontact

echo "== sequence-only baseline (with and without the ESM tool) =="
strustagent --config config_esm.json run --out "$OUT" --model "$MODEL" --require-pairs --methods notools:seq fixed:seq

echo "== perception probe =="
strustagent --config "$CFG" probe --out "${OUT}_probe" --model "$MODEL" --require-pairs

echo "== done =="
strustagent --config "$CFG" evaluate --runs "$OUT" | head -30
strustagent probe-eval --out "${OUT}_probe"
