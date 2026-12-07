"""Self-rollouts of the base Qwen3-4B (thinking on) with Luna's explanation in the prompt.

Each corpus row carries `hint` (Luna's final-round public explanation) and `luna_answer`.
Every finished rollout is graded against Luna's answer and the dataset answer and appended
to rollouts.jsonl at once; a restart resumes from that file.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

GRPO = Path(__file__).resolve().parent / "common"   # shared prompt, grading and I/O helpers
SFT = Path(__import__("os").environ.get("BASE_MODEL", "Qwen/Qwen3-4B")).parent
sys.path.insert(0, str(GRPO))
sys.path.insert(0, str(Path(__file__).parent))

import experiment as prior  # noqa: E402
from hint_uplift import HINT, LEAK  # noqa: E402
from luna_student import visible_answer  # noqa: E402
from reward import final_answer, reward_luna  # noqa: E402


PREFILL = (
    "<think>\nOkay, let me think about this problem. Here is the line of attack I have in mind.\n\n{hint}\n\n"
    "That is the outline. Now let me go through it carefully from the start, deriving each step "
    "in full and checking the computations.\n\n"
)


REWRITE = (
    "Below is a math problem and a worked solution. Rewrite the solution as the informal first-person "
    "plan someone would jot down right before working the problem out: plain running prose in a "
    "thinking-aloud voice, with no headings, no bullet or numbered lists and no displayed equations "
    "(inline math is fine). Keep the key ideas, the order of the steps and the important intermediate "
    "facts, but do NOT state the final answer and do not carry out the last computation. "
    "Start with the words \"I think the way to do this is\". Output only the plan.\n\n"
    "Problem:\n{problem}\n\nWorked solution:\n{hint}"
)
PLAN_PREFILL = (
    "<think>\nOkay, let me think about this problem. {plan}\n\n"
    "Okay, so that's the idea. Let me actually carry it out carefully now, and double-check each step as I go.\n\n"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=30000)
    parser.add_argument("--active", type=int, default=160)
    parser.add_argument("--rewrite", action="store_true",
                        help="with --prefill: first have the base model restate the explanation as a plain first-person plan")
    parser.add_argument("--force-answer", action="store_true",
                        help="a rollout cut off at --max-tokens is continued by the same model for up to 1500 tokens: with </think> appended "
                             "if it was still thinking, as is if it was already answering. match_gold/answer then describe the forced "
                             "text; the first pass is kept in match_gold_unforced, output, tokens, finish_reason. Also switched on by "
                             "FORCE_ANSWER=1 or a file FORCE_ANSWER in the output directory or its parent.")
    parser.add_argument("--prefill", action="store_true",
                        help="put the explanation at the start of the model's own thinking instead of the user turn")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    force = (args.force_answer or os.environ.get("FORCE_ANSWER") == "1"
             or (args.output / "FORCE_ANSWER").exists() or (args.output.parent / "FORCE_ANSWER").exists())
    print("forced answering:", force, flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    rows = {row["id"]: row for row in prior.read_jsonl(args.corpus)}
    record_file = args.output / "rollouts.jsonl"
    done = set()
    if record_file.is_file():
        for line in record_file.read_text().splitlines():
            record = json.loads(line)
            done.add((record["id"], record["sample"]))
    pending = [(key, i) for key in rows for i in range(args.samples) if (key, i) not in done]
    print(f"{len(rows)} problems; {len(done)} rollouts on disk, {len(pending)} to run", flush=True)

    base = Path(os.environ["MODEL"]) if os.environ.get("MODEL") else Path(os.environ.get("BASE_MODEL", "Qwen/Qwen3-4B"))   # MODEL: evaluate a trained model
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)

    plans = {}

    def prefill(row):
        if not args.prefill:
            return ""
        if "raw_prefill" in row:                # verbatim start of the thinking (e.g. the student's own chain up to a cut)
            return row["raw_prefill"]
        if "plan" in row:                      # plan supplied with the corpus (e.g. rewritten by Luna)
            return PLAN_PREFILL.format(plan=row["plan"].strip())
        if args.rewrite:
            return PLAN_PREFILL.format(plan=plans[row["id"]])
        return PREFILL.format(hint=row["hint"].strip())

    def prompt(row):
        messages = [dict(m) for m in row["messages"]]
        if row.get("user_hint"):                  # belief in the USER turn, optionally with the thinking prefilled as well
            body, tail = messages[-1]["content"], prior.SOLVER_INSTRUCTION
            assert body.endswith(tail)
            messages[-1]["content"] = body[: -len(tail)] + HINT.format(hint=row["hint"]) + tail
            return prior.format_prompt(tokenizer, messages, tokenize=False) + row.get("raw_prefill", "")
        if args.prefill:
            return prior.format_prompt(tokenizer, messages, tokenize=False) + prefill(row)
        body, tail = messages[-1]["content"], prior.SOLVER_INSTRUCTION
        assert body.endswith(tail)
        messages[-1]["content"] = body[: -len(tail)] + HINT.format(hint=row["hint"]) + tail
        return prior.format_prompt(tokenizer, messages, tokenize=False)

    plan_file = args.output / "plans.jsonl"
    if args.rewrite and plan_file.is_file():
        plans.update((r["id"], r["plan"]) for r in prior.read_jsonl(plan_file))
    prompts = {key: (prompt(row) if not args.rewrite else prior.format_prompt(tokenizer, row["messages"], tokenize=False))
               for key, row in rows.items()}
    longest = 4000 + max(len(ids) for ids in tokenizer(list(prompts.values()), add_special_tokens=False)["input_ids"])
    llm = LLM(model=str(base), tokenizer=str(base), dtype="bfloat16",
              max_model_len=longest + args.max_tokens + 8, max_num_seqs=args.active,
              gpu_memory_utilization=0.90, enforce_eager=True, disable_log_stats=True, seed=prior.SEED)
    if args.rewrite:
        todo = [row for row in rows.values() if row["id"] not in plans]
        if todo:
            asks = [tokenizer.apply_chat_template(
                [{"role": "user", "content": REWRITE.format(problem=row["problem"], hint=row["hint"].strip())}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False) for row in todo]
            outs = llm.generate(asks, SamplingParams(temperature=0.3, top_p=0.9, max_tokens=2500,
                                                     seed=prior.SEED, stop=["<|im_end|>"]), use_tqdm=False)
            for row, out in zip(todo, outs, strict=True):
                plans[row["id"]] = out.outputs[0].text.strip()
            prior.write_jsonl(plan_file, [{"id": k, "plan": v} for k, v in plans.items()])
        boxed = sum("\\boxed" in plans[k] for k in rows)
        print(f"{len(plans)} plans, {boxed} still contain a boxed answer", flush=True)
        prompts = {key: prompt(row) for key, row in rows.items()}
    engine = llm.llm_engine

    def submit(job):
        key, sample = job
        params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                                max_tokens=args.max_tokens, seed=prior.SEED + 1000 * (sample + 1) + int(os.environ.get("SEED_SHIFT", "0")),
                                stop=["<|im_end|>"], output_kind=RequestOutputKind.FINAL_ONLY)
        engine.add_request(f"{key}#{sample}", {"prompt_token_ids": tokenizer(prompts[key], add_special_tokens=False)["input_ids"]}, params)

    held = {}

    def submit_forced(key, sample, first):
        out = first.outputs[0]
        glue = "" if "</think>" in out.text else "\n</think>\n\n"
        head = out.text if not glue else out.text.rstrip()
        held[(key, sample)] = (out.text, len(out.token_ids), out.finish_reason, head + glue)
        params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=1500,
                                seed=prior.SEED + 1000 * (int(sample) + 1) + int(os.environ.get("SEED_SHIFT", "0")),
                                stop=["<|im_end|>"], output_kind=RequestOutputKind.FINAL_ONLY)
        ids = tokenizer(prompts[key] + head + glue, add_special_tokens=False)["input_ids"]
        engine.add_request(f"{key}#{sample}|F", {"prompt_token_ids": ids}, params)

    queue = iter(pending)
    active = 0
    for _ in range(args.active):
        job = next(queue, None)
        if job is None:
            break
        submit(job)
        active += 1

    start, finished, stats = time.monotonic(), 0, Counter()
    with record_file.open("a") as log:
        while active:
            for output in engine.step():
                if not output.finished:
                    continue
                rid, second = output.request_id, output.request_id.endswith("|F")
                key, sample = (rid[:-2] if second else rid).rsplit("#", 1)
                row = rows[key]
                if force and not second and output.outputs[0].finish_reason == "length":
                    submit_forced(key, sample, output)          # stays active; recorded when the forced pass ends
                    continue
                extra = {}
                if second:
                    first_text, first_tokens, first_reason, lead = held.pop((key, sample))
                    forced_text = lead + output.outputs[0].text
                    unforced = bool(reward_luna([prefill(row) + first_text], [row["mode"]], [row["reference"]], [row["problem"]])[0])
                    extra = {"forced": True, "match_gold_unforced": unforced, "forced_tokens": len(output.outputs[0].token_ids),
                             "forced_finish_reason": output.outputs[0].finish_reason, "forced_output": forced_text[len(first_text.rstrip()) if lead != first_text else len(first_text):]}
                    continuation, n_tokens, reason = forced_text, first_tokens, first_reason
                else:
                    continuation, n_tokens, reason = output.outputs[0].text, len(output.outputs[0].token_ids), output.outputs[0].finish_reason
                text = prefill(row) + continuation
                match_luna = bool(reward_luna([text], ["luna_answer"], [row["luna_answer"]], [row["problem"]])[0])
                match_gold = bool(reward_luna([text], [row["mode"]], [row["reference"]], [row["problem"]])[0])
                visible = visible_answer(text)
                close = continuation.lower().rfind("</think>")
                log.write(json.dumps({
                    "id": key, "sample": int(sample), "match_luna": match_luna, "match_gold": match_gold,
                    "tokens": n_tokens, "finish_reason": reason,
                    "answer": final_answer(visible) if visible else "",
                    "leak_think": bool(LEAK.search(continuation[:close] if close >= 0 else continuation)),
                    "leak_visible": bool(LEAK.search(visible)) if visible else False,
                    "prefilled": args.prefill, "output": first_text if second else continuation, **extra,
                }, ensure_ascii=False) + "\n")
                log.flush()
                finished += 1
                stats["luna"] += match_luna
                stats["gold"] += match_gold
                active -= 1
                job = next(queue, None)
                if job is not None:
                    submit(job)
                    active += 1
                if finished % 10 == 0:
                    print(f"{time.monotonic() - start:.0f}s: {finished}/{len(pending)} rollouts, "
                          f"{stats['luna']} match Luna, {stats['gold']} match dataset, {active} active", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
