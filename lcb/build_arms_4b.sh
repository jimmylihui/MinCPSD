#!/usr/bin/env bash
# Data for the two training arms: arm1 = v1-v5 failures, arm2 = variants of the v6 failures (as in the math experiments).
cd -- "$(dirname -- "$0")"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY (teacher access through OpenRouter)}"
PY=${PYTHON:-python}
BASE="${BASE_4B:?path to Qwen3-4B}"
until grep -q "^refsol done" refsol.log; do sleep 60; done
$PY cpipe.py variants data/refsol.jsonl data/problems.jsonl data/var6 || exit 1
$PY cpipe.py variants data/refsol.jsonl data/problems.jsonl data/var6 || exit 1     # second pass retries the failed ones
mkdir -p tests_all; ln -sf $PWD/data/tests/*.json tests_all/ 2>/dev/null; for f in data/var6/tests/*.json; do ln -sf "$PWD/$f" tests_all/; done
$PY cpipe.py cases arm1 data/problems.jsonl run-base4 data/refsol.jsonl all || exit 1
for k in 1 2; do $PY cpipe.py diag arm1; done
$PY cpipe.py corpus arm1
cat arm1/corpus_g.jsonl data/var6/problems.jsonl > data/mix1.jsonl        # arm1 guided rollouts + base rollouts on the variants
bash gen3.sh run-mix1 data/mix1.jsonl "$BASE" tests_all
$PY cpipe.py cases arm2 data/var6/problems.jsonl run-mix1 data/var6/ref.jsonl notall || exit 1
for k in 1 2; do $PY cpipe.py diag arm2; done
$PY cpipe.py corpus arm2
bash gen3.sh run-mix2 arm2/corpus_g.jsonl "$BASE" tests_all
for a in "arm1 run-mix1" "arm2 run-mix2"; do set -- $a
  for k in 1 2; do $PY cpipe.py judge $1 $2; done
  for k in 1 2; do $PY cpipe.py placebo $1 $2; done
  $PY cpipe.py stage $1
done
echo "arms ready $(date)"
