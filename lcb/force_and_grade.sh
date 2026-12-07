#!/usr/bin/env bash
# force_and_grade.sh <tag> <model dir>: after generation and grading finish, force answers for truncated rollouts and grade them
cd -- "$(dirname -- "$0")"
TAG=$1; MODEL=$2
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
PY=${PYTHON:-python}
until grep -q "^all done" launch_$TAG.log; do sleep 120; done
echo "forcing $(date)"
$PY force.py run-$TAG --problems data/problems.jsonl --model "$MODEL" || { echo "force failed"; exit 1; }
$PY grade.py run-$TAG-forced --tests data/tests --workers 24 || { echo "grade failed"; exit 1; }
echo "force done $(date)"
