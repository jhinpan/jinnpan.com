#!/usr/bin/env bash
# One container with one GPU and a Primus-Turbo tree as the package under test.
#   align/side.sh GPU TREE CMD...          TREE: a directory with primus_turbo/ (build artifacts included)
# Environment: PT_FLYDSL (default: the FlyDSL 0.5.4 build). HOME is new in every container: no JIT cache survives.
set -euo pipefail
A=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); DSA=$(dirname "$A"); ROOT=$(dirname "$DSA")
GPU=$1; TREE=$(readlink -f "$2"); shift 2
FLYDSL=${PT_FLYDSL:-$ROOT/h4/template-agy/build/python_packages}
exec flock "/tmp/gpu-$GPU.lock" docker run --rm -i --name "neon-align-$$" --user "$(id -u):$(id -g)" --ulimit core=0 \
  -e HOME=/tmp/h -e USER=neon -e PYTHONPATH=/work/root:/flydsl -e "HIP_VISIBLE_DEVICES=$GPU" -e "ALIGN_ITER_CAP=${ALIGN_ITER_CAP:-20}" \
  --device=/dev/kfd --device=/dev/dri --group-add "$(getent group video | cut -d: -f3)" \
  --group-add "$(getent group render | cut -d: -f3)" --security-opt seccomp=unconfined \
  -v "$TREE:/work/root:ro" -v "$DSA/opt/kit/task/tools:/tool:ro" -v "$A:/align" -v "$FLYDSL:/flydsl:ro" \
  -w /align/out rocm/sgl-dev:v0.5.22-rocm724-mi35x-20261029 "$@"
