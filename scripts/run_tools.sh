#!/usr/bin/env bash
# Tier 2: the tool experiments on the same proteins. Slower, because Foldseek runs for every protein.
# Usage:  MODEL=gemini-3.8-flash OUT=runs/big bash scripts/run_tools.sh
set -euo pipefail
MODEL=${MODEL:-gemini-3.8-flash}
OUT=${OUT:-runs/big}
CFG=${CFG:-config_fs.json}

echo "== all three tools forced, text and both =="
strustagent --config "$CFG" run --out "$OUT" --model "$MODEL" --require-pairs --methods fixed:text fixed:both fixed:image

echo "== single-tool ablation, text evidence =="
for t in region pair esm; do
  strustagent --config "config_only_${t}.json" run --out "${OUT}_only_${t}" --model "$MODEL" --require-pairs --methods fixed:text
done

echo "== done =="
strustagent --config "$CFG" evaluate --runs "$OUT" | head -30
