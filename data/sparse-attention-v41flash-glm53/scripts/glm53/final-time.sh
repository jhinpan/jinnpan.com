#!/usr/bin/env bash
# Final timing on one GPU: ROUNDS passes over the kernel directories, glm53 at every length; the order flips.
#   final/time.sh GPU OP ROUNDS NAME[:force] ...     kernel: final/NAME/kernel (or /work/controls/NAME/kernel for
#   start and triton); ":force" times a kernel that fails the check (the zero-tail starting kernel)
set -uo pipefail
F=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
GPU=$1; OP=$2; ROUNDS=$3; shift 3
for round in $(seq 1 "$ROUNDS"); do
  names=("$@"); (( round % 2 == GPU % 2 )) && names=($(printf '%s\n' "$@" | tac))
  for spec in "${names[@]}"; do
    name=${spec%%:*}; force=""; [ "$spec" != "$name" ] && force=--force-time
    case "$name" in start|triton) K=/work/controls/$name/kernel ;; *) K=/work/final/$name/kernel ;; esac
    "$F/dev.sh" "$GPU" python3 task/tools/run.py bench "$OP" --kernel-dir "$K" --no-rules $force --workloads glm53 \
      --seqlens all --seed $((500 + round)) --log-dir "/work/final/out/time-$OP/$name-g$GPU-$round" > "$F/out/time-$OP-$name-g$GPU-$round.log" 2>&1
    echo "$(date -u +%T) gpu $GPU round $round $OP $name rc=$?"
  done
done
