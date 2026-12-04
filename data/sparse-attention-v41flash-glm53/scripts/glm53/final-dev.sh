#!/usr/bin/env bash
# The operator's container for the final evaluation: the task tool of final/task (the kit's tool plus the
# TASK_INDEX_TOPK control), one GPU, no agent.
#   final/dev.sh GPU CMD...        TASK_* variables of the calling shell go into the container
set -euo pipefail
F=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); GLM=$(dirname "$F"); DSA=$(dirname "$GLM")
GPU=$1; shift
exec flock "/tmp/gpu-$GPU.lock" docker run --rm -i --name "neon-glm-final-$$" --user "$(id -u):$(id -g)" --ulimit core=0 \
  -e HOME=/tmp/h -e USER=neon -e PYTHONPATH=build/python_packages:. -e "HIP_VISIBLE_DEVICES=$GPU" \
  -e "TASK_ZERO_TAIL=${TASK_ZERO_TAIL:-}" -e "TASK_INDEX_TOPK=${TASK_INDEX_TOPK:-2048}" \
  --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -v "$GLM/arms/dev/root:/work/root" -v "$F/task:/work/root/task" -v "$F:/work/final" -v "$GLM/controls:/work/controls:ro" \
  -w /work/root rocm/sgl-dev:v0.5.22-rocm724-mi35x-20261029 "$@"
