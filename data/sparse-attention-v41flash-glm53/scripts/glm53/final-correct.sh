#!/usr/bin/env bash
# Final correctness suites of one kernel directory, on one GPU.
#   final/correct.sh GPU OP NAME        kernel: final/NAME/kernel; results: final/out/NAME-OP/<suite>/result.json
set -uo pipefail
F=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
GPU=$1; OP=$2; NAME=$3
K=/work/final/$NAME/kernel; O=/work/final/out/$NAME-$OP
tool="python3 task/tools/run.py check $OP --kernel-dir $K"
"$F/dev.sh" "$GPU" bash -c "$tool --seed 4242 --seqlens all --log-dir $O/all-new-seed"
"$F/dev.sh" "$GPU" bash -c "$tool --seed 4243 --seqlens 1000 5000 12000 48000 100000 --no-rules --log-dir $O/other-lengths"
for k in 512 1000 1280; do
  TASK_INDEX_TOPK=$k "$F/dev.sh" "$GPU" bash -c "$tool --seed 4244 --workloads glm53 glm53-sink --seqlens 1024 8192 65536 --no-rules --log-dir $O/topk-$k"
done
TASK_ZERO_TAIL=1 "$F/dev.sh" "$GPU" bash -c "$tool --seed 4245 --seqlens 1024 8192 32768 --no-rules --log-dir $O/zero-tail"
