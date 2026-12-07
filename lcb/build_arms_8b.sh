#!/usr/bin/env bash
# MinCPSD data for Qwen3-8B, same rules as the 4B arms: arm1 = v1-v5 problems 8B solves 0/4, arm2 = v6 variants 8B does not solve 4/4.
cd -- "$(dirname -- "$0")"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY (teacher access through OpenRouter)}"
PY=${PYTHON:-python}
M8="${BASE_8B:?path to Qwen3-8B}"
mkdir -p q8
$PY cpipe.py cases q8/arm1 data/problems.jsonl run-q8-base data/refsol.jsonl all || exit 1
$PY cpipe.py cases q8/arm2 data/var6/problems.jsonl run-q8-base data/var6/ref.jsonl notall || exit 1
for a in arm1 arm2; do for k in 1 2; do $PY cpipe.py diag q8/$a; done; $PY cpipe.py corpus q8/$a; done
cat q8/arm1/corpus_g.jsonl q8/arm2/corpus_g.jsonl > data/mixg8.jsonl
bash gen3.sh run-q8-mixg data/mixg8.jsonl "$M8" tests_all
for a in arm1 arm2; do
  for k in 1 2; do $PY cpipe.py judge q8/$a run-q8-mixg; done
  for k in 1 2; do $PY cpipe.py placebo q8/$a run-q8-mixg; done
  $PY cpipe.py stage q8/$a
done
echo "q8 arms ready $(date)"
