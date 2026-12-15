# MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

<p align="center">
Jiahui Li<sup>*1</sup>, Chenxu Zhang<sup>*2</sup>, Jin Lu<sup>1</sup>, Fei Dou<sup>1</sup><br>
<sup>1</sup>University of Georgia, <sup>2</sup>Imperial College London<br>
<sup>*</sup>Equal contribution
</p>

<p align="center">
<a href="https://arxiv.org/abs/2612.17933">Paper (arXiv:2612.17933)</a> · <a href="https://arxiv.org/pdf/2612.17933">PDF</a> · <a href="https://huggingface.co/datasets/Jiahuili/MinCPSD">Training data (Hugging Face)</a>
</p>

<p align="center">
<img src="assets/trace_landscape.png" width="55%">
</p>

<p align="center"><em>Contours show the likelihood of a trace under the base model. OPSD targets a distant correct trace, while MinCPSD edits one step of the model's own failed trace.</em></p>

## Abstract

The strongest reasoning models are served as black boxes that expose neither token probabilities nor their chains of thought, so distilling them usually means fine-tuning a student on text it did not generate. For a student that already thinks step by step, off-policy imitation disrupts its reasoning process, whereas on-policy self-distillation (OPSD) conditions on a full solution that lies far from the student's own failed attempt. We propose **MinCPSD**, which turns the black-box teacher into a trajectory-level diagnostician. Reading a failed student chain, the teacher locates where reasoning derails (the earliest wrong step for a calculation error, or the earliest commitment to a dead-end approach for an approach error) and writes a few sentences of non-spoiling guidance. A frozen copy of the student conditioned on this guidance, calibrated against a same-problem placebo note to strip prompt-induced shifts, serves as the self-teacher on unguided rollouts. On AIME and HMMT problems where Qwen3-4B with thinking fails all four unforced runs, one round raises pass@4 from 2 (via forced answering) to 13 of 41 (6 to 14 for Qwen3-8B), while SFT collapses and full-solution OPSD reaches 5 (11); further rounds reach up to 17 and 20 of 41, and MinCPSD leads in three of four LiveCodeBench settings.

## A thinking student fails in two ways

We look at problems the student fails in all four runs. Its chains of thought show two recurring error types. In a **calculation error** the key idea is present and one step of the execution is wrong; the teacher writes a *corrective belief* for the earliest wrong step. In an **approach error** the needed idea never appears; the teacher locates the paragraph where the student commits to a direction and writes the missing *key idea*.

<p align="center">
<img src="assets/error_types.png" width="95%">
</p>

## The teacher only diagnoses; the student teaches itself

The black-box teacher reads one failed chain and writes a few sentences of guidance `g`. The base model is sampled with `g` in its prompt, and `g` is revised when no rollout follows it. Training then never calls the teacher: a frozen copy of the student is evaluated on the student's own unguided rollout with `g` and with a placebo `g′`, a wrong-direction note for the same problem, and the student matches

```
target logits = z(x) + z(x, g) − z(x, g′)
```

with a per-token KL. The contrast keeps the semantic effect of the guidance and removes the shift caused by having a note in the prompt.

<p align="center">
<img src="assets/framework.png" width="95%">
</p>

## MinCPSD solves hard problems and keeps most of the ones already solved

Problems solved (pass@4 with forced answering) after one round, split by whether Qwen3-4B base fails all four runs (41 hard) or solves at least one (109), on AIME 2024–2026 and HMMT 2025.

| Model | Method | Hard (41) | Solved (109) |
|---|---|---|---|
| Qwen3-4B | Base | 2 | 109 |
| | SFT | 3 | 2 |
| | OPSD | 5 | 98 |
| | Purified OPSD | 6 | 102 |
| | **MinCPSD** | **13** | 101 |
| Qwen3-8B | Base | 6 | 104 |
| | SFT | 0 | 7 |
| | OPSD | 11 | 105 |
| | Purified OPSD | 7 | 102 |
| | **MinCPSD** | **14** | **106** |

OPSD clamps each token's KL at 0.05, as its reference implementation does. Purified OPSD ([Shen et al., 2026](https://arxiv.org/abs/2607.02234)) uses its solution-only probe with the same KL. Each of these two baselines is a single run.

## SFT collapses the chain of thought; the placebo removes context hallucination

SFT copies concise teacher solutions, so the student's chains shrink to about a thousand tokens of unjustified claims. OPSD keeps the exploratory style, but its self-teacher reads the full solution and comments on it, so the unguided Qwen3-4B student still refers to a solution that is not there in 5.5% of rollouts. The largest effect is inside MinCPSD itself: the same guidance without contrastive calibration makes Qwen3-4B refer to absent context in 39.7% of rollouts, and the placebo brings this to 0.2%.

<p align="center">
<img src="assets/failure_modes.png" width="60%">
</p>

One original problem, failed in all four runs by the base model, and excerpts from the four rollouts of each student:

<p align="center">
<img src="assets/case_study.png" width="95%">
</p>

The same guidance, rollout seeds and schedule without the placebo term (no contrastive calibration):

| Model | Method | Hard (41) | Solved (109) |
|---|---|---|---|
| Qwen3-4B | No contrastive calibration | 7 | 100 |
| | MinCPSD | 13 | 101 |
| Qwen3-8B | No contrastive calibration | 13 | 104 |
| | MinCPSD | 14 | 106 |

## On code, MinCPSD leads in three of four settings

LiveCodeBench v6 (175 problems), split by whether Qwen3-4B base fails all four runs (79) or solves at least one (96). Training uses either failed problems of releases v1–v5 or teacher-written variants of failed v6 problems.

| Model | Method | v1–v5: hard (79) | v1–v5: solved (96) | variants: hard (79) | variants: solved (96) |
|---|---|---|---|---|---|
| Qwen3-4B | Base | 0 | 96 | 0 | 96 |
| | SFT | 0 | 25 | 1 | 31 |
| | OPSD | 7 | 88 | 9 | 88 |
| | Purified OPSD | 7 | 92 | 8 | 91 |
| | **MinCPSD** | **8** | 91 | **12** | 93 |
| Qwen3-8B | Base | 12 | 91 | 12 | 91 |
| | SFT | 1 | 39 | 0 | 42 |
| | OPSD | 11 | 90 | 14 | 91 |
| | Purified OPSD | **13** | **94** | 16 | **92** |
| | **MinCPSD** | 10 | 89 | **20** | **92** |

With Qwen3-8B trained on v1–v5 problems, Purified OPSD and OPSD are ahead of MinCPSD.

## Purified OPSD removes context hallucination but adds few hard problems

Purified OPSD calibrates the self-teacher with a solution-only probe instead of a teacher-written placebo. This removes context hallucination completely (0 of 600 rollouts for both students), and it retains 102 of 109 solved math problems. It adds few hard ones, however: 6 and 7 of 41 for Qwen3-4B and Qwen3-8B, against 13 and 14 for MinCPSD. On code it leads only when Qwen3-8B trains on v1–v5 problems (13 vs. 10 of 79). Both methods calibrate the self-teacher, so the gap on hard math points to the diagnosed guidance rather than to calibration; the two methods differ in both the probe and the teacher's text, and no run separates the two.

## Further rounds reduce approach errors, with gains that are not monotonic

Each round starts from the previous student: the teacher diagnoses one failed chain of every unsolved training variant, writes fresh guidance, and the student distills for four more epochs. Qwen3-4B solves 13, 11 and 17 of the 41 hard problems over three rounds and Qwen3-8B 14, 20 and 15, while approach errors fall from 28 to 16 and from 25 to 17. Left: hard problems solved. Right: the 41 hard problems at each round, solved or by diagnosed failure type.

<p align="center">
<img src="assets/multi_round.png" width="60%">
</p>

> **Evaluation settings:** temperature 0.6, top-p 0.95, top-k 20, thinking enabled, 4 samples per problem, limit 30,000 tokens. A rollout that reaches the limit gets `</think>` appended and continues for at most 1,500 tokens (3,000 for code), which is what "forced answering" means above. Each run uses one seed.

> **Training settings:** LoRA rank 32, alpha 64, learning rate 1e-4, 4 epochs per round. Each epoch samples one unguided rollout per training problem from the current student and then takes one pass over them.

---

## Code

### Installation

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


### Repository Structure

```
├── mr_epoch.py               # core: one epoch of self-distillation (--calibrated = MinCPSD; --token-clip 0.05 = OPSD; --purified = Purified OPSD)
├── mr_epoch_code.py          # the same epoch for code problems
├── sample_var.py             # one unguided rollout per training problem from the current student
├── mr_diagnose_free.py       # teacher: diagnose one failed chain and write guidance
├── judge_follow.py           # teacher: does a guided rollout follow the guidance (adherence check)
├── revise_beliefs_free.py    # teacher: rewrite guidance that no rollout follows
├── same_placebo.py           # teacher: same-problem placebo note
├── mr_tools.py               # case selection, corpora, acceptance, stage1.jsonl (A plain, B guidance, C placebo)
├── hint_rollout_stream.py    # vLLM rollouts with or without a note, graded as they finish
├── hint_uplift.py            # prompt template for the note and the pattern that flags a cited note
├── sft_var_xm.py             # SFT baseline (math)
├── sft_code_x.py             # SFT baseline (code)
├── common/                   # prompt format, answer extraction and answer grading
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
│   └── t1_pass4.py           # pass@4 per benchmark (Table 1)
├── lcb/                      # LiveCodeBench: data preparation, rollouts, grading, training launchers
│   ├── prep.py, gen.py, grade.py, force.py
│   ├── luna.py, refsol.py, var_idea.py, cpipe.py, base_data.py
│   ├── score8.py, score_x.py
│   ├── run_mincpsd.sh, run_baseline.sh
│   └── build_arms_4b.sh, build_arms_8b.sh, gen3.sh, launch_gen.sh, run_refsol.sh, force_and_grade.sh
└── data/
    ├── bench/rest109.jsonl       # 109 AIME/HMMT problems Qwen3-4B base solves at least once
    ├── var/                      # 58 training variants + 41 originals, guidance, baseline data
    ├── mr/<tag>-r<round>/        # stage1.jsonl of every round (r1s, samen-r2, samen-r3: Qwen3-4B; qwen8-r1..r3: Qwen3-8B)
    ├── lcb/                      # v6 problems and the training files of both sources
    └── train/                    # the same training data, one readable row per problem (see below)
```

### Training Data

The same files are hosted on Hugging Face as [`Jiahuili/MinCPSD`](https://huggingface.co/datasets/Jiahuili/MinCPSD), e.g. `load_dataset("Jiahuili/MinCPSD", "math_mincpsd")`.

`data/train/` holds everything the students were trained on, written by the teacher (`openai/gpt-6-luna`). No training problem comes from AIME 2024–2026, HMMT or MATH-500 themselves: the math pool is 58 teacher-written variants of benchmark problems, and the code pool is failed LiveCodeBench v1–v5 problems plus teacher-written variants of failed v6 problems. For Qwen3-8B, MinCPSD trains on the problems that student fails (102 and 60), while its baselines train on the full Qwen3-4B sets (126 and 62), which contain them.

| File | Rows | Fields |
|---|---|---|
| `math_mincpsd.jsonl` | 345 | `student`, `round`, `id`, `source`, `problem`, `answer`, `guidance` ($g$), `placebo` ($g'$) |
| `math_baselines.jsonl` | 58 | `id`, `source`, `problem`, `answer`, `teacher_solution` (SFT target and OPSD context) |
| `code_mincpsd.jsonl` | 350 | `student`, `source`, `id`, `prompt`, `guidance`, `placebo` |
| `code_baselines.jsonl` | 188 | `source`, `id`, `prompt`, `teacher_reasoning`, `teacher_code` |

Guidance depends on the student's own failed attempt, so MinCPSD rows are separate for Qwen3-4B and Qwen3-8B and for each of the three rounds. The student's rollouts are not stored: every epoch samples them again from the current student. The training scripts read the equivalent prompt files `data/mr/*/stage1.jsonl`, `data/var/` and `data/lcb/`.


### Quick Start

All commands run from the repository root. Trained weights go to `models-win/<tag>-r<round>/merged` and evaluations to `run-var-eval-*`, `run-rest-*` and `run-forceeval-*`.

**MinCPSD, round 1** (teacher diagnosis, guidance check, placebo, four epochs, evaluation):

```bash
bash scripts/run_mincpsd_round1.sh qwen8 $BASE_8B "0 1"
```

**Further rounds** (here rounds 2 and 3):

```bash
bash scripts/run_mincpsd_rounds.sh qwen8 "0 1" 2 3
```

**Baselines** (`sft` = SFT on the teacher's solutions, `sol` = OPSD with the full solution and each token's KL clamped at 0.05; set `XFLAGS="--purified"` for Purified OPSD or `XFLAGS=""` for OPSD without clipping):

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

## Citation

```bibtex
@article{li2026mincpsd,
  title   = {MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation},
  author  = {Li, Jiahui and Zhang, Chenxu and Lu, Jin and Dou, Fei},
  journal = {arXiv preprint arXiv:2612.17933},
  year    = {2026}
}
```
