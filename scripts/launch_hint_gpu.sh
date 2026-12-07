#!/usr/bin/env bash
set -Eeuo pipefail
cd -- "$(dirname -- "$0")/.."
locks="${LOCK_DIR:-/tmp}"
exec 8>>"$locks/${GPU}.lock"
flock -n 8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
out="${OUT:-run}"; mkdir -p "$out"; trap 'printf "%s\n" "$?" > "$out/exit"' EXIT
"${PYTHON:-python}" hint_rollout_stream.py "$out" "$@"
