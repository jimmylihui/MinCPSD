"""Does the base Qwen3-4B solve more training problems when shown Luna's explanation?

Arms: none (GRPO prompt), half (first half of Luna's final-round explanation),
full (whole explanation). Same sampling as the MATH-500 evaluation, N samples each.
Generations are saved before grading so nothing is lost if grading fails.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

GRPO = Path(__file__).resolve().parent / "common"   # shared prompt, grading and I/O helpers
SFT = Path(__import__("os").environ.get("BASE_MODEL", "Qwen/Qwen3-4B")).parent
sys.path.insert(0, str(GRPO))

import experiment as prior  # noqa: E402
from luna_student import visible_answer  # noqa: E402
from reward import reward_luna  # noqa: E402

HINT = (
    "\n\nHere are notes on a correct approach to this problem:\n----\n{hint}\n----\n"
    "Solve the problem yourself, as if for the first time: work through every step in full "
    "and check your computations. Write entirely in your own voice and do not refer to the "
    "notes or to any given solution."
)
LEAK = re.compile(
    r"\b(?:the notes?|the hint|the summary|notes? (?:say|says|state|mention|suggest)|"
    r"(?:given|provided|above|correct) (?:solution|approach|notes?)|according to the)\b", re.I)


def half(text):
    cut = text.rfind("\n\n", 0, len(text) // 2)
    return text[:cut if cut > len(text) // 5 else len(text) // 2].rstrip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--arms", nargs="+", default=["none", "half", "first", "full"])
    parser.add_argument("--ids", nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = prior.read_jsonl(GRPO / "rewards.jsonl")
    luna = {row["id"]: row for row in prior.read_jsonl(SFT / "train.jsonl")}
    traces = {key: row["trace"] for key, row in luna.items()}        # last-round public explanation
    firsts = {key: row["response"] for key, row in luna.items()}     # first-round public response
    assert all(row["id"] in traces for row in rows)
    if args.ids:
        rows = [row for row in rows if row["id"] in set(args.ids)]
    if args.limit:
        rows = rows[:: max(1, len(rows) // args.limit)][: args.limit]
    base = SFT / "base"
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)

    def prompt(row, arm):
        messages = [dict(m) for m in row["messages"]]
        if arm != "none":
            hint = {"full": traces[row["id"]], "first": firsts[row["id"]],
                    "half": half(traces[row["id"]])}[arm]
            # Keep the original closing instruction (boxed answer) last.
            body, tail = messages[-1]["content"], prior.SOLVER_INSTRUCTION
            assert body.endswith(tail)
            messages[-1]["content"] = body[: -len(tail)] + HINT.format(hint=hint) + tail
        return prior.format_prompt(tokenizer, messages, tokenize=False)

    prompts = {arm: [prompt(row, arm) for row in rows] for arm in args.arms}
    longest = max(len(ids) for arm in args.arms
                  for ids in tokenizer(prompts[arm], add_special_tokens=False)["input_ids"])
    context = longest + args.max_tokens + 8
    print(f"{len(rows)} problems, arms {args.arms}, longest prompt {longest}, context {context}", flush=True)
    llm = LLM(model=str(base), tokenizer=str(base), dtype="bfloat16", max_model_len=context,
              max_num_seqs=192, gpu_memory_utilization=0.90, enforce_eager=True,
              disable_log_stats=True, seed=prior.SEED)
    params = SamplingParams(n=args.samples, temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                            max_tokens=args.max_tokens, seed=prior.SEED, stop=["<|im_end|>"])
    for arm in args.arms:
        target = args.output / f"{arm}.jsonl"
        if target.is_file():
            print(f"{arm} already generated", flush=True)
            continue
        start = time.monotonic()
        outputs = llm.generate(prompts[arm], params, use_tqdm=True)
        records = []
        for row, result in zip(rows, outputs, strict=True):
            for sample in result.outputs:
                records.append({"id": row["id"], "arm": arm, "output": sample.text,
                                "tokens": len(sample.token_ids), "finish_reason": sample.finish_reason})
        prior.write_jsonl(target, records)
        tokens = sum(r["tokens"] for r in records)
        seconds = time.monotonic() - start
        print(f"{arm}: {len(records)} generations, {tokens} tokens, {seconds:.0f}s, "
              f"{tokens / seconds:.0f} tok/s", flush=True)

    by_id = {row["id"]: row for row in rows}
    for arm in args.arms:
        graded = args.output / f"{arm}.graded.jsonl"
        if graded.is_file():
            continue
        records = prior.read_jsonl(args.output / f"{arm}.jsonl")
        meta = [by_id[r["id"]] for r in records]
        rewards = reward_luna([r["output"] for r in records], [m["mode"] for m in meta],
                              [m["reference"] for m in meta], [m["problem"] for m in meta])
        for record, reward in zip(records, rewards, strict=True):
            text = record.pop("output")
            close = text.lower().rfind("</think>")
            record.update(correct=reward, visible=bool(visible_answer(text)),
                          leak_think=bool(LEAK.search(text[:close] if close >= 0 else text)),
                          leak_visible=bool(LEAK.search(visible_answer(text))))
        prior.write_jsonl(graded, records)
        n = len(records)
        print(json.dumps({"arm": arm, "generations": n, "accuracy": sum(r["correct"] for r in records) / n,
                          "truncated": sum(r["finish_reason"] == "length" for r in records) / n}), flush=True)
    (args.output / "done").write_text("ok\n")


if __name__ == "__main__":
    main()
