#!/usr/bin/env bash
# run_baseline.sh <gpu> <method> <arm> [<method> <arm> ...]: train a baseline (sft | sol = OPSD with the full solution) on an arm's
# problems, then 4 rollouts per LiveCodeBench v6 problem and forced answers for the truncated ones; jobs run one after another
# OPSD clamps each token KL at 0.05 (the default XFLAGS); XFLAGS="" trains without clipping, XFLAGS="--purified" trains Purified OPSD.
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_VISIBLE_DEVICES=$1; shift
PY="${PYTHON:-python}"; BASEM=${BASEM:?}; PRE=${PRE-}
while [ $# -gt 0 ]; do
  METH=$1; ARM=$2; shift 2; T=$PRE$ARM-$METH; D=data/lcb/$ARM-base; M=models-win/lcb-$T; mkdir -p $M
  echo "=== $T base $BASEM ($(date))"
  if [ $METH = sft ]; then
    [ -f $M/train.done ] || { $PY sft_code_x.py $M --base "$BASEM" --data $D/sft.jsonl --epochs 4 --acc 4 > $M/train.log 2>&1 && touch $M/train.done; }
    [ -f $M/train.done ] || { echo "$T training failed"; continue; }
    echo "$T: $(grep '"epoch"' $M/train.log | tr '\n' ' ' | cut -c1-400)"
  else
    N=$(grep -c '|A"' $D/sol_stage1.jsonl); ok=1
    for e in 1 2 3 4; do
      t0=$(date +%s); RO=$M/roll_e$e.jsonl; SRC="$BASEM"; [ $e -gt 1 ] && SRC="$PWD/$M/merged"
      for try in 1 2 3 4; do
        [ -f $RO ] && [ "$(wc -l < $RO)" = "$N" ] && break
        $PY sample_var.py "$SRC" $D/sol_stage1.jsonl $RO --seed $((1000*e+7)) --eager >> $RO.log 2>&1 || sleep 120
      done
      [ "$(wc -l < $RO)" = "$N" ] || { echo "$T sampling failed at epoch $e"; ok=0; break; }
      t1=$(date +%s)
      for try in 1 2 3 4; do
        [ -f $M/e$e.done ] && break
        $PY mr_epoch_code.py $M --base "$BASEM" --data $D/sol_stage1.jsonl --rollouts $RO --epoch $e ${XFLAGS---token-clip 0.05} >> $M/train.log 2>&1 && touch $M/e$e.done || sleep 120
      done
      [ -f $M/e$e.done ] || { echo "$T training failed at epoch $e"; ok=0; break; }
      echo "$T epoch $e: sampling $((t1-t0))s, training $(( $(date +%s)-t1 ))s | $(grep '"epoch"' $M/train.log | tail -1 | cut -c1-230)"
    done
    [ $ok = 1 ] || continue
  fi
  echo "$T trained $(date)"
  for try in 1 2 3; do
    $PY lcb/gen.py lcb/run-$T --problems data/lcb/v6.jsonl --model "$PWD/$M/merged" >> lcb/run-$T-gen.log 2>&1
    [ "$(cat lcb/run-$T/rollouts_*.jsonl 2>/dev/null | wc -l)" = 700 ] && break; sleep 60
  done
  echo "$T rollouts $(cat lcb/run-$T/rollouts_*.jsonl | wc -l) $(date)"
  ( cd lcb && $PY force.py run-$T --problems ../data/lcb/v6.jsonl --model "$PWD/../$M/merged" >> run-$T-force.log 2>&1 )
  echo "$T done forced $(cat lcb/run-$T-forced/rollouts_0.jsonl 2>/dev/null | wc -l) $(date)"
done
echo "queue finished $(date)"
