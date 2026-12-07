#!/usr/bin/env bash
# Forced answering after an evaluation: force_eval.sh <tag> <model dir or "base"> <eval corpus> <eval rollouts>
# Truncated rollouts get </think> appended (or, if cut off inside the answer, are simply continued), 1500 new tokens, same model.
cd -- "$(dirname -- "$0")/.."
T=$1; M=$2; C=$3; R=$4; O=run-forceeval-$T; PY="${PYTHON:-python}"; [ "$M" = base ] && M=""
mkdir -p data/force; $PY eval/force_any.py build $C $R data/force/eval-$T.jsonl
N=$(wc -l < data/force/eval-$T.jsonl)
if [ "$N" -gt 0 ] && [ ! -f $O/done ]; then
  while :; do
    for GPU in 0 1; do
      [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ] && continue
      MODEL="$M" OUT=$O GPU=$GPU bash scripts/launch_hint_gpu.sh --corpus data/force/eval-$T.jsonl --samples 1 --prefill --max-tokens 1500 --active 16 > $O.log 2>&1
      [ -f $O/rollouts.jsonl ] && [ "$(wc -l < $O/rollouts.jsonl)" = "$N" ] && { touch $O/done; break 2; }
    done
    sleep 120
  done
fi
echo "== forced $T ($N truncated) $(date)"; $PY eval/force_any.py score $R $O/rollouts.jsonl
