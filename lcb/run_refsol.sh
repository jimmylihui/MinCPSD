#!/usr/bin/env bash
cd -- "$(dirname -- "$0")"
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY (teacher access through OpenRouter)}"
${PYTHON:-python} refsol.py run-base4 data/problems.jsonl data/tests data/refsol.jsonl
echo "refsol done $(date)"
