#!/usr/bin/env bash
# Any model on the 109 benchmark problems Qwen3-4B base solves at least once (data/bench/rest109.jsonl), 4 unguided rollouts.
# usage: eval_rest109.sh <gpu> <name> <model_dir>
cd -- "$(dirname -- "$0")/.."
GPU=$1; T=$2; M=$3; O=run-rest-$T
[ -f $O/done ] && exit 0
echo "=== $T on GPU $GPU ($(date))"
for try in 1 2 3; do
  MODEL="$M" OUT=$O GPU=$GPU bash scripts/launch_hint_gpu.sh --corpus data/bench/rest109.jsonl --samples 4 --prefill > $O.log 2>&1
  [ "$(wc -l < $O/rollouts.jsonl)" = 436 ] && { touch $O/done; break; }; sleep 120
done
[ -f $O/done ] && echo "evaluated $T $(date)" || echo "failed $T"
