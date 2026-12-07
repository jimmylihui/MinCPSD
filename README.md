# MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

---
## Overview

**MinCPSD (Minimal Contrastive OPSD)** distills a closed reasoning model, which returns neither token probabilities nor its chain of thought, into an open student that already thinks step by step.

- The black-box teacher only **diagnoses**. It reads one failed chain of the student, finds where the reasoning derails (the earliest wrong step of a *calculation error*, or the earliest commitment of an *approach error*), and writes a few sentences of non-spoiling **guidance**.
- A frozen copy of the student is the **self-teacher**. Its target on the student's own unguided rollouts is

  ```
  target logits = z(x) + z(x, g) − z(x, g′)
  ```

  where `g` is the guidance and `g′` is a **placebo** note on the same problem that continues the student's mistaken direction. The contrast keeps the semantic effect of the guidance and removes the shift caused by having a note in the prompt.
- The loss is the token-mean KL(student ‖ target) over every generated token of each rollout.

Student: Qwen3-4B and Qwen3-8B with thinking enabled. Teacher: GPT-6 Luna through its text interface.


## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The experiments ran with Python 3.12, PyTorch 2.9.0, Transformers 4.57.6, PEFT 0.18.1 and vLLM 0.13.0 on two A100 80GB GPUs.

Set these before running the launch scripts:

```bash
export OPENROUTER_API_KEY=...        # teacher access; only the diagnosis steps call the teacher
export BASE_4B=/path/to/Qwen3-4B     # local model directories
export BASE_8B=/path/to/Qwen3-8B
export PYTHON=python                 # interpreter used by the scripts
```


## Repository Structure

```
├── mr_epoch.py               # core: one epoch of self-distillation (--calibrated = MinCPSD; without it, OPSD / no-calibration)
├── mr_epoch_code.py          # the same epoch for code problems
├── sample_var.py             # one unguided rollout per training problem from the current student
├── mr_diagnose_free.py       # teacher: diagnose one failed chain and write guidance
├── judge_follow.py           # teacher: does a guided rollout follow the guidance (adherence check)
├── revise_beliefs_free.py    # teacher: rewrite guidance that no rollout follows
├── same_placebo.py           # teacher: same-problem placebo note
├── mr_tools.py               # case selection, corpora, acceptance, stage1.jsonl (A plain, B guidance, C placebo)
├── hint_rollout_stream.py    # vLLM rollouts with or without a note, graded as they finish
├── hint_uplift.py            # prompt template for the note and the leak pattern
├── sft_var_xm.py             # SFT baseline (math)
├── sft_code_x.py             # SFT baseline (code)
├── merge_adapter.py          # merge a LoRA adapter into the base weights
├── common/                   # shared prompt, answer extraction and grading helpers
├── scripts/
│   ├── run_mincpsd_round1.sh     # round 1: base evaluation, diagnosis, verification, placebo, 4 epochs, evaluation
│   ├── run_mincpsd_rounds.sh     # rounds 2..N from the previous student
│   ├── run_baseline.sh           # SFT or OPSD (full solution) baseline
│   ├── run_no_calibration.sh     # ablation: guidance without the placebo term
│   ├── eval_rest109.sh           # retention on the 109 problems the base model solves
│   ├── force_eval.sh             # forced answering for truncated rollouts
│   └── launch_hint_gpu.sh        # one rollout job on one GPU
├── eval/
│   ├── score_dir.py          # pass@4 of an evaluation directory
│   ├── force_any.py          # build and score forced-answer continuations
│   ├── halluc.py             # share of rollouts that refer to absent context
│   ├── rest_score.py, t1_forced.py, t1_pass4.py   # per-benchmark tables
├── lcb/                      # LiveCodeBench: data preparation, rollouts, grading, training launchers
│   ├── prep.py, gen.py, grade.py, force.py
│   ├── luna.py, refsol.py, diagnose.py, var_idea.py, cpipe.py, base_data.py
│   ├── run_mincpsd.sh, run_baseline.sh
│   └── build_arms_4b.sh, build_arms_8b.sh, gen3.sh, launch_gen.sh, run_refsol.sh, force_and_grade.sh
└── data/
    ├── bench/rest109.jsonl       # 109 AIME/HMMT problems Qwen3-4B base solves at least once
    ├── var/                      # 58 training variants + 41 originals, guidance, baseline data
    ├── mr/<tag>-r<round>/        # stage1.jsonl of every round (r1s, samen-r2, samen-r3: Qwen3-4B; qwen8-r1..r3: Qwen3-8B)
    └── lcb/                      # v6 problems and the training files of both sources
```


## Quick Start

All commands run from the repository root. Trained weights go to `models-win/<tag>-r<round>/merged` and evaluations to `run-var-eval-*`, `run-rest-*` and `run-forceeval-*`.

**MinCPSD, round 1** (teacher diagnosis, guidance check, placebo, four epochs, evaluation):

```bash
bash scripts/run_mincpsd_round1.sh qwen8 $BASE_8B "0 1"
```

**Further rounds** (here rounds 2 and 3):

```bash
bash scripts/run_mincpsd_rounds.sh qwen8 "0 1" 2 3
```

**Baselines** (`sft` = SFT on the teacher's solutions, `sol` = OPSD with the full solution):

```bash
bash scripts/run_baseline.sh sft qwen8 $BASE_8B 0
bash scripts/run_baseline.sh sol qwen8 $BASE_8B 0
```

**Ablation without contrastive calibration** (same guidance, seeds and schedule as round 1):

```bash
bash scripts/run_no_calibration.sh nocal8-r1 $BASE_8B data/mr/qwen8-r1 0
```

To train from the released guidance without calling the teacher, run the epoch loop of `scripts/run_no_calibration.sh` with `--calibrated` added to the `mr_epoch.py` call; `data/mr/*/stage1.jsonl` already holds the guidance and the placebo of every round.

**LiveCodeBench** (`PRE=q8-` selects the Qwen3-8B training files; leave it unset for Qwen3-4B):

```bash
BASEM=$BASE_4B bash lcb/run_mincpsd.sh 0 arm1 arm2
BASEM=$BASE_4B bash lcb/run_baseline.sh 0 sft arm1 sol arm1 sft arm2 sol arm2
```

`arm1` trains on failed problems of releases v1–v5 and `arm2` on teacher-written variants of failed v6 problems. Rollouts are graded with `lcb/grade.py <run> --tests <tests dir>` after `lcb/prep.py` has decoded the LiveCodeBench tests.


## Results

All numbers are pass@4 with forced answering after one round, unless stated. Each run uses one seed.

### Math (AIME 2024–2026, HMMT 2025)

Problems solved, split by whether Qwen3-4B base fails all four runs (41 hard) or solves at least one (109).

| Model | Method | Hard (41) | Solved (109) |
|---|---|---|---|
| Qwen3-4B | Base | 2 | 109 |
| | SFT | 3 | 2 |
| | OPSD | 0 | 69 |
| | **MinCPSD** | **13** | 101 |
| Qwen3-8B | Base | 6 | 104 |
| | SFT | 0 | 7 |
| | OPSD | 4 | 89 |
| | **MinCPSD** | **14** | **106** |

Three rounds, hard problems solved (of 41):

| Model | Base | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| Qwen3-4B | 2 | 13 | 11 | 17 |
| Qwen3-8B | 6 | 14 | 20 | 15 |

### Failure modes (600 rollouts on the 150 source problems)

| | Refers to absent context | Reaches the 30,000-token limit |
|---|---|---|
| Qwen3-4B OPSD | 93.0% | 68.3% |
| Qwen3-4B no contrastive calibration | 39.7% | 23.7% |
| Qwen3-4B MinCPSD | 0.2% | 9.7% |
| Qwen3-8B OPSD | 85.0% | 54.2% |
| Qwen3-8B no contrastive calibration | 0.5% | 21.3% |
| Qwen3-8B MinCPSD | 0.0% | 16.3% |

### No contrastive calibration

| Model | Method | Hard (41) | Solved (109) |
|---|---|---|---|
| Qwen3-4B | No contrastive calibration | 7 | 100 |
| | MinCPSD | 13 | 101 |
| Qwen3-8B | No contrastive calibration | 13 | 104 |
| | MinCPSD | 14 | 106 |

### LiveCodeBench v6 (175 problems)

Problems solved, split by whether Qwen3-4B base fails all four runs (79) or solves at least one (96).

| Model | Method | v1–v5: hard (79) | v1–v5: solved (96) | variants: hard (79) | variants: solved (96) |
|---|---|---|---|---|---|
| Qwen3-4B | Base | 0 | 96 | 0 | 96 |
| | SFT | 0 | 25 | 1 | 31 |
| | OPSD | 3 | 84 | 8 | 83 |
| | **MinCPSD** | **8** | 91 | **12** | 93 |
| Qwen3-8B | Base | **12** | **91** | 12 | 91 |
| | SFT | 1 | 39 | 0 | 42 |
| | OPSD | 6 | 82 | 11 | 82 |
| | **MinCPSD** | 10 | 89 | **20** | **92** |

> **Evaluation settings:** temperature 0.6, top-p 0.95, top-k 20, thinking enabled, 4 samples per problem, limit 30,000 tokens. A rollout that reaches the limit gets `</think>` appended and continues for at most 1,500 tokens (3,000 for code), which is what "forced answering" means above.

> **Training settings:** LoRA rank 32, alpha 64, learning rate 1e-4, 4 epochs. Each epoch samples one unguided rollout per training problem from the current student and then takes one pass over them.


## Notes

- The launch scripts are the ones used for the paper, with machine paths and the key file replaced by the environment variables above. They wait for a free GPU (`nvidia-smi` memory below 2 GB) and resume after interruption.
- `data/` holds the problems, the teacher's guidance and placebo notes, and the baseline training files. Model weights and raw rollouts are not included.
- The variants in `data/var` are rewritten from the 41 hard problems, and the LiveCodeBench variants from failed v6 problems. Their gains measure transfer from a rewritten problem to its source.
