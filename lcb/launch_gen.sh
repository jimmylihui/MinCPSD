#!/usr/bin/env bash
# launch_gen.sh <tag> <model dir>: 4 rollouts per problem on all 1055 problems, one shard per GPU, then grade
cd -- "$(dirname -- "$0")"
TAG=$1; MODEL=$2
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=${PYTHON:-python}
for g in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$g $PY gen.py run-$TAG --problems data/problems.jsonl --model "$MODEL" --shard $g --shards 3 > run-$TAG-gen$g.log 2>&1 &
done
wait
echo "generation finished $(date)"
$PY grade.py run-$TAG --tests data/tests > run-$TAG-grade.log 2>&1
echo "all done $(date)"
