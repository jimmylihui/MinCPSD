#!/usr/bin/env bash
# Rounds 2..N of MinCPSD (run_mincpsd_round1.sh did round 1):
# every variant the previous student does not solve 4/4 is diagnosed on a wrong rollout -> guidance verified with the
# previous student -> same-problem placebo -> 4 epochs (previous student = frozen self-teacher) -> evaluation.
# After each round: forced answers for its evaluation, and the 109 other benchmark problems with forced answering.
# usage: [WAIT="<file>:<pattern> ..."] run_mincpsd_rounds.sh <tag> "<gpus>" <first_round >= 2> <last_round>
cd -- "$(dirname -- "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_WORKER_MULTIPROC_METHOD=spawn
TAG=$1; read -ra GPUS <<< "$2"; GPU1=${GPUS[0]}; FIRST=$3; LAST=$4
PY="${PYTHON:-python}"
for w in $WAIT; do until grep -q "${w#*:}" "${w%%:*}" 2>/dev/null; do sleep 60; done; done
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY (teacher access through OpenRouter)}"; luna() { "$@"; }
used() { nvidia-smi -i $1 --query-gpu=memory.used --format=csv,noheader,nounits; }
freegpus() { local g; for g in "${GPUS[@]}"; do while [ "$(used $g)" -gt 2000 ]; do sleep 60; done; done; echo "${GPUS[*]}"; }
gen() { # gen <model> <corpus> <name> [flags]: 4 rollouts per row -> run-mr-<name>/rollouts.jsonl, resumable
  local model=$1 corpus=$2 name=$3 t rem G j; shift 3; mkdir -p run-mr-$name
  for try in $(seq 40); do
    read -ra G <<< "$(freegpus)"
    read t rem <<< "$($PY mr_tools.py todo $corpus run-mr-$name ${#G[@]})"
    [ "$rem" = 0 ] && { $PY mr_tools.py merge run-mr-$name; return 0; }
    echo "  gen $name attempt $t: $rem rows on GPUs ${G[*]} ($(date +%H:%M))"
    for j in "${!G[@]}"; do
      [ -s run-mr-$name/att${t}_$j.jsonl ] && MODEL="$model" OUT=run-mr-$name/att${t}_$j GPU=${G[$j]} bash scripts/launch_hint_gpu.sh \
        --corpus run-mr-$name/att${t}_$j.jsonl --samples 4 "$@" > run-mr-$name/att${t}_$j.log 2>&1 &
    done; wait; sleep 120
  done; return 1; }
one() { while [ "$(used $GPU1)" -gt 2000 ]; do sleep 60; done; echo $GPU1; }

for R in $(seq $FIRST $LAST); do
  P=$((R-1)); PREV="$PWD/models-win/$TAG-r$P/merged"; PREVROLL=run-var-eval-$TAG-r$P/rollouts.jsonl
  D=data/mr/$TAG-r$R; M=models-win/$TAG-r$R; N1=$TAG-r$R; mkdir -p $D $M
  [ -f run-rest-$N1/done ] && continue
  if [ ! -f run-var-eval-$N1/done ]; then
  echo "=== $TAG round $R: previous student $PREV ($(date))"
  [ -f $D/cases.json ] || $PY mr_tools.py select $PREVROLL data/var/variant_guidance.json data/var/evalall.jsonl $D notall || exit 1
  if [ ! -f $D/stage1.jsonl ]; then
    luna $PY mr_diagnose_free.py $D/cases.json $D/diag.jsonl | tail -1 || { echo "diagnosis failed"; exit 1; }
    $PY mr_tools.py corpus $D
    gen "$PREV" $D/corpus_v1.jsonl $N1-g1 || { echo "guided rollouts failed"; exit 1; }
    for k in 1 2; do luna $PY judge_follow.py $D/corpus_v1.jsonl run-mr-$N1-g1/rollouts.jsonl $D/judge_v1.jsonl | tail -1; done
    $PY mr_tools.py accept $D 1
    if [ -s $D/revise_v1.txt ]; then
      luna $PY revise_beliefs_free.py $D/cases.json $D/corpus_v1.jsonl run-mr-$N1-g1/rollouts.jsonl $D/revised_v2.jsonl $D/corpus_v2.jsonl $D/revise_v1.txt | tail -1
      if [ -s $D/corpus_v2.jsonl ]; then
        gen "$PREV" $D/corpus_v2.jsonl $N1-g2 || { echo "guided rollouts (revision) failed"; exit 1; }
        for k in 1 2; do luna $PY judge_follow.py $D/corpus_v2.jsonl run-mr-$N1-g2/rollouts.jsonl $D/judge_v2.jsonl | tail -1; done
        $PY mr_tools.py accept $D 2
      fi
    fi
    $PY mr_tools.py stage1 $D || exit 1
  fi
  if [ ! -f $D/wrong.done ]; then
    for k in 1 2 3; do [ -f $D/wrong.done ] || luna $PY same_placebo.py $D | tail -2; done
    [ -f $D/wrong.done ] || { echo "same-problem placebo failed"; exit 1; }
  fi
  N=$(cat $D/n_train)
  for e in 1 2 3 4; do
    t0=$(date +%s); RO=$M/roll_e$e.jsonl; SRC="$PREV"; [ $e -gt 1 ] && SRC="$PWD/$M/merged"
    for try in $(seq 12); do
      [ -f $RO ] && [ "$(wc -l < $RO)" = "$N" ] && break
      g=$(one); CUDA_VISIBLE_DEVICES=$g $PY sample_var.py "$SRC" $D/stage1.jsonl $RO --seed $((1000*e+7)) --eager >> $RO.log 2>&1 || sleep 240
    done
    [ "$(wc -l < $RO)" = "$N" ] || { echo "sampling failed at round $R epoch $e"; exit 1; }
    t1=$(date +%s)
    for try in $(seq 12); do
      [ -f $M/e$e.done ] && break
      g=$(one); CUDA_VISIBLE_DEVICES=$g $PY mr_epoch.py $M --base "$PREV" --data $D/stage1.jsonl --rollouts $RO --epoch $e --calibrated >> $M/train.log 2>&1 && touch $M/e$e.done || sleep 240
    done
    [ -f $M/e$e.done ] || { echo "training failed at round $R epoch $e"; exit 1; }
    echo "round $R epoch $e: sampling $((t1-t0))s, training $(( $(date +%s)-t1 ))s | $(grep '"epoch"' $M/train.log | tail -1 | cut -c1-230)"
  done
  echo "round $R trained $(date)"
  gen "$PWD/$M/merged" data/var/evalall.jsonl $N1-eval --prefill || { echo "evaluation failed"; exit 1; }
  mkdir -p run-var-eval-$N1; cp run-mr-$N1-eval/rollouts.jsonl run-var-eval-$N1/rollouts.jsonl
  $PY eval/score_dir.py run-var-eval-$N1 | grep -v solved; touch run-var-eval-$N1/done
  echo "round $R evaluated $(date)"
  fi
  freegpus > /dev/null
  bash scripts/force_eval.sh $N1 "$PWD/$M/merged" data/var/evalall.jsonl run-var-eval-$N1/rollouts.jsonl
  mkdir -p run-mr-$N1-rest; touch run-mr-$N1-rest/FORCE_ANSWER
  gen "$PWD/$M/merged" data/bench/rest109.jsonl $N1-rest --prefill || { echo "rest109 evaluation failed"; exit 1; }
  mkdir -p run-rest-$N1; cp run-mr-$N1-rest/rollouts.jsonl run-rest-$N1/rollouts.jsonl; touch run-rest-$N1/done
  echo "round $R rest109: $(grep -c '"match_gold": true' run-rest-$N1/rollouts.jsonl) of $(wc -l < run-rest-$N1/rollouts.jsonl) correct with forced answering ($(date))"
done
echo "all rounds done $(date)"
