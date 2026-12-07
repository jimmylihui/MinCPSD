#!/usr/bin/env bash
# Ablation (no contrastive calibration): the same guidance, rollout seeds and schedule as MinCPSD round 1, but the target is
# the frozen base with the guidance, without the placebo term.
# usage: run_no_calibration.sh <tag> <base_model_dir> <round dir, e.g. data/mr/qwen8-r1> <gpu>
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn
PY="${PYTHON:-python}"; T=$1; BASE=$2; D=$3; G=$4
wait1() { while [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 30; done; }
wait1
M=models-win/$T; mkdir -p $M; N=$(cat $D/n_train)
echo "=== $T: $N problems ($(date))"
for e in 1 2 3 4; do
  t0=$(date +%s); RO=$M/roll_e$e.jsonl; SRC="$BASE"; [ $e -gt 1 ] && SRC="$PWD/$M/merged"
  for try in $(seq 6); do
    [ -f $RO ] && [ "$(wc -l < $RO)" = "$N" ] && break
    wait1; CUDA_VISIBLE_DEVICES=$G $PY sample_var.py "$SRC" $D/stage1.jsonl $RO --seed $((1000*e+7)) --eager >> $RO.log 2>&1 || sleep 120
  done
  [ "$(wc -l < $RO)" = "$N" ] || { echo "sampling failed at epoch $e"; exit 1; }
  t1=$(date +%s)
  for try in $(seq 6); do
    [ -f $M/e$e.done ] && break
    wait1; CUDA_VISIBLE_DEVICES=$G $PY mr_epoch.py $M --base "$BASE" --data $D/stage1.jsonl --rollouts $RO --epoch $e >> $M/train.log 2>&1 && touch $M/e$e.done || sleep 120
  done
  [ -f $M/e$e.done ] || { echo "training failed at epoch $e"; exit 1; }
  echo "$T epoch $e: sampling $((t1-t0))s, training $(( $(date +%s)-t1 ))s | $(grep "\"epoch\"" $M/train.log | tail -1 | cut -c1-200)"
done
echo "$T trained $(date)"
for try in 1 2 3; do
  wait1; MODEL="$PWD/$M/merged" OUT=run-var-eval-$T GPU=$G bash scripts/launch_hint_gpu.sh --corpus data/var/evalall.jsonl --samples 4 --prefill > run-var-eval-$T.log 2>&1
  [ "$(wc -l < run-var-eval-$T/rollouts.jsonl)" = 396 ] && break; sleep 120
done
$PY eval/score_dir.py run-var-eval-$T | grep -v solved
wait1; bash scripts/eval_rest109.sh $G $T "$PWD/$M/merged"
wait1; bash scripts/force_eval.sh $T "$PWD/$M/merged" data/var/evalall.jsonl run-var-eval-$T/rollouts.jsonl
wait1; bash scripts/force_eval.sh $T-rest "$PWD/$M/merged" data/bench/rest109.jsonl run-rest-$T/rollouts.jsonl
echo "$T evaluated $(date)"
