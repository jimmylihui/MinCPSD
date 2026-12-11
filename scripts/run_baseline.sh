#!/usr/bin/env bash
# One baseline (sft = SFT on the teacher's solutions, sol = OPSD with the full solution) on one GPU, with forced answering
# in every evaluation. Training: 4 epochs on the 58 variants; evaluation on the 58 variants + 41 originals, then on the
# 109 benchmark problems Qwen3-4B base solves at least once (data/bench/rest109.jsonl).
# OPSD clamps each token KL at 0.05 (the default XFLAGS); XFLAGS="" trains without clipping, XFLAGS="--purified" trains Purified OPSD.
# usage: run_baseline.sh <sft|sol> <tag> <base_model_dir> <gpu> [<log to wait for "all done" in>]
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn
KIND=$1; TAG=$2; BASEM=$3; GPU=$4; PY="${PYTHON:-python}"
[ -n "$5" ] && until grep -q "^all done" $5; do sleep 120; done
free() { while [ "$(nvidia-smi -i $GPU --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 2000 ]; do sleep 60; done; }
ev() { # ev <out dir> <merged model> <corpus> <expected rows>
  local O=$1
  for try in 1 2 3; do
    [ -f $O/done ] && break; free
    rm -rf $O; mkdir -p $O; touch $O/FORCE_ANSWER
    MODEL="$2" OUT=$O GPU=$GPU bash scripts/launch_hint_gpu.sh --corpus $3 --samples 4 --prefill > $O.log 2>&1
    [ "$(wc -l < $O/rollouts.jsonl)" = $4 ] && touch $O/done || sleep 120
  done
  [ -f $O/done ] || { echo "evaluation $O failed"; exit 1; }
  echo "evaluated $O $(date)"; }
echo "=== $TAG $KIND baseline on GPU $GPU ($(date))"
if [ $KIND = sft ]; then
  M=models-win/$TAG-sft58; mkdir -p $M
  if [ ! -f $M/merged/config.json ]; then
    free; CUDA_VISIBLE_DEVICES=$GPU $PY sft_var_xm.py $M --base "$BASEM" --data data/var/sft58.jsonl --epochs 4 --acc 4 > $M/train.log 2>&1 || { echo "SFT training failed"; exit 1; }
  fi
  echo "SFT trained | $(grep '"epoch": 4' $M/train.log | cut -c1-120)"
else
  M=models-win/$TAG-sol58; D=data/var/var_sol_stage1.jsonl; mkdir -p $M
  for e in 1 2 3 4; do
    t0=$(date +%s); RO=$M/roll_e$e.jsonl; SRC="$BASEM"; [ $e -gt 1 ] && SRC="$PWD/$M/merged"
    for try in $(seq 12); do
      [ -f $RO ] && [ "$(wc -l < $RO)" = 58 ] && break
      free; CUDA_VISIBLE_DEVICES=$GPU $PY sample_var.py "$SRC" $D $RO --seed $((1000*e+7)) --eager >> $RO.log 2>&1 || sleep 240
    done
    [ "$(wc -l < $RO)" = 58 ] || { echo "OPSD sampling failed at epoch $e"; exit 1; }
    t1=$(date +%s)
    for try in $(seq 12); do
      [ -f $M/e$e.done ] && break
      free; CUDA_VISIBLE_DEVICES=$GPU $PY mr_epoch.py $M --base "$BASEM" --data $D --rollouts $RO --epoch $e ${XFLAGS---token-clip 0.05} >> $M/train.log 2>&1 && touch $M/e$e.done || sleep 240
    done
    [ -f $M/e$e.done ] || { echo "OPSD training failed at epoch $e"; exit 1; }
    echo "OPSD epoch $e: sampling $((t1-t0))s, training $(( $(date +%s)-t1 ))s | $(grep '"epoch"' $M/train.log | tail -1 | cut -c1-200)"
  done
fi
N=$TAG-$KIND"58"
ev run-var-eval-$N "$PWD/$M/merged" data/var/evalall.jsonl 396
$PY eval/score_dir.py run-var-eval-$N | grep -v solved
ev run-rest-$N "$PWD/$M/merged" data/bench/rest109.jsonl 436
echo "all done $(date)"
