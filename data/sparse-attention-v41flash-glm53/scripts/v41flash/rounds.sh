#!/usr/bin/env bash
# Timing rounds on one GPU: one process per side and round; the order flips each round.
#   align/rounds.sh GPU BASE_TREE CAND_TREE FIRST LAST FLIP ROW...     FLIP: 0 starts with base, 1 with cand
set -uo pipefail
A=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
GPU=$1; BASE=$2; CAND=$3; FIRST=$4; LAST=$5; FLIP=$6; shift 6
OUT=${ALIGN_OUT:-time}
mkdir -p "$A/out/$OUT"
for round in $(seq "$FIRST" "$LAST"); do
  if (( (round + FLIP) % 2 )); then order="base cand"; else order="cand base"; fi
  for side in $order; do
    tree=$BASE; [ "$side" = cand ] && tree=$CAND
    "$A/side.sh" "$GPU" "$tree" python3 /align/bench.py time "/align/out/$OUT/$side-g$GPU-$round.json" "$side" "$((100 + round))" "$@" \
      > "$A/out/$OUT/$side-g$GPU-$round.log" 2>&1
    echo "$(date -u +%T) gpu $GPU round $round $side rc=$? rows=$(grep -c ': fwd ' "$A/out/$OUT/$side-g$GPU-$round.log")"
  done
done
echo "$(date -u +%T) gpu $GPU done"
