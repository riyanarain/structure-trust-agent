#!/usr/bin/env bash
# Everything that will be reported, on all proteins with scoreable domain pairs in data/proteins.
# Order: cheap experiments first, then the second model, then the slow tool experiments, then the free analysis.
# Resumable. Usage (key already exported in this shell):  caffeinate -dims bash scripts/run_all.sh
set -uo pipefail
MODEL=${MODEL:-gemini-3.8-flash}
LITE=${LITE:-gemini-3.5-flash-lite}
OUT=${OUT:-runs/big}
CFG=${CFG:-config_fs.json}
mkdir -p results

echo "##### 1. cheap experiments ($MODEL)"
MODEL=$MODEL OUT=$OUT CFG=$CFG bash scripts/run_big.sh 2>&1 | tee results/log_big.txt

echo "##### 2. second model ($LITE)"
strustagent --config "$CFG" run --out "${OUT}_lite" --model "$LITE" --require-pairs \
  --methods plddt_threshold pae_threshold notools:text notools:image notools:both 2>&1 | tee results/log_lite.txt

echo "##### 3. tool experiments ($MODEL)"
MODEL=$MODEL OUT=$OUT CFG=$CFG bash scripts/run_tools.sh 2>&1 | tee results/log_tools.txt

echo "##### 4. analysis (no model calls)"
strustagent --config "$CFG" evaluate --runs "$OUT" > results/evaluate_main.txt 2>&1
strustagent --config "$CFG" evaluate --runs "${OUT}_lite" > results/evaluate_lite.txt 2>&1
strustagent calibration --runs "$OUT" --conds image text both --ref text > results/calibration_main.txt 2>&1
strustagent calibration --runs "${OUT}_lite" --conds image text both --ref text > results/calibration_lite.txt 2>&1
strustagent stratify --runs "$OUT" --a image --b text > results/stratify_image_text.txt 2>&1
strustagent stratify --runs "$OUT" --a both --b text > results/stratify_both_text.txt 2>&1
strustagent compare "$OUT#notools:image" "$OUT#notools:struct" "$OUT#notools:matrix" "$OUT#notools:imgprof" "$OUT#notools:imgpae" "$OUT#notools:imgcontact" > results/image_designs.txt 2>&1
strustagent compare "$OUT#fixed:text" "${OUT}_only_region#fixed:text" "${OUT}_only_pair#fixed:text" "${OUT}_only_esm#fixed:text" "$OUT#notools:text" > results/single_tool.txt 2>&1
strustagent probe-eval --out "${OUT}_probe" > results/probe.txt 2>&1
strustagent inspect > results/dataset.txt 2>&1
echo "##### finished. Outputs are in results/"
ls -la results
