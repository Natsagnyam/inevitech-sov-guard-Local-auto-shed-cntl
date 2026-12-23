#!/usr/bin/env bash
set -euo pipefail

cd ~/inevitech-sov-guard/bench/cuda
nvcc -O3 -arch=sm_52 -lineinfo lag_vs_relu_roundtrip.cu -o lag_vs_relu_roundtrip

QUANS=(0.15 0.25 0.5 0.75 0.85)
SUMMARY_TMP="$(mktemp)"
trap 'rm -f "$SUMMARY_TMP"' EXIT

run_block() {
    local block_name="$1"
    local stage="$2"

    echo "=== ${block_name}: curve = s${stage} ===" >> lag_log.txt
    echo ">>> ${block_name} (curve = s${stage})"

    for q in "${QUANS[@]}"; do
        local out
        out="$(./lag_vs_relu_roundtrip "$stage" "$q")"
        echo "$out"

        local relu gelu lag3
        relu="$(awk '/ReLU[[:space:]]*:/ {print $3}' <<< "$out")"
        gelu="$(awk '/GELU[[:space:]]*:/ {print $3}' <<< "$out")"
        lag3="$(awk '/Lag3[[:space:]]*:/ {print $3}' <<< "$out")"

        printf "%-8s %-4s %-8s %-10s %-10s %-10s\n" \
            "$block_name" "s${stage}" "$q" "$relu" "$gelu" "$lag3" >> "$SUMMARY_TMP"
    done
}

run_block "Block1" 1
run_block "Block2" 2
run_block "Block3" 3

echo ""
echo "Block  Curve  my_quan  ReLU(ms)   GELU(ms)   Lag3(ms)"
cat "$SUMMARY_TMP"
