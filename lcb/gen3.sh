#!/usr/bin/env bash
# gen3.sh <run dir> <problems.jsonl> <model dir> <tests dir>: 4 rollouts per problem on 3 GPUs, then grade
cd -- "$(dirname -- "$0")"
RUN=$1; PROB=$2; MODEL=$3; TESTS=$4
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
PY=${PYTHON:-python}
for try in 1 2 3; do
  for g in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$g $PY gen.py $RUN --problems $PROB --model "$MODEL" --shard $g --shards 3 >> $RUN-gen$g.log 2>&1 &
  done
  wait
  n=$(cat $RUN/rollouts_*.jsonl 2>/dev/null | wc -l); want=$(( 4 * $(wc -l < $PROB) ))
  [ "$n" = "$want" ] && break
  echo "  $RUN: $n of $want rollouts after try $try"; sleep 60
done
$PY grade.py $RUN --tests $TESTS --workers 24 > $RUN-grade.log 2>&1
echo "$RUN: $(cat $RUN/rollouts_*.jsonl | wc -l) rollouts graded $(date)"
