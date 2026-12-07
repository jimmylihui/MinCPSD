"""Rollouts of a Qwen3 model (thinking on) on LiveCodeBench problems with the official prompt; resumable, one GPU per shard."""
import argparse, json, os, time
from pathlib import Path

SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
          "correct Python program that matches the specification and passes all tests.")
WITH_STARTER = ("### Format: You will use the following starter code to write the solution to the problem and enclose your "
                "code within delimiters.\n```python\n{starter}\n```\n\n")
NO_STARTER = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test "
              "on the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
              "runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")


HINT = ("Here are notes on a correct approach to this problem:\n----\n{hint}\n----\n"
        "Solve the problem yourself, as if for the first time: work through every step in full and check your work. "
        "Write entirely in your own voice and do not refer to the notes or to any given solution.\n\n")


def user(row):
    text = f"### Question:\n{row['content']}\n\n"
    if row.get("hint"):
        text += HINT.format(hint=row["hint"])
    text += WITH_STARTER.format(starter=row["starter_code"]) if row["starter_code"] else NO_STARTER
    return text + "### Answer: (use the provided format with backticks)\n\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--problems", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=30000)
    p.add_argument("--active", type=int, default=160)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in a.problems.open()]
    rows.sort(key=lambda r: (-r["version"], r["id"]))          # newest release first
    rows = rows[a.shard::a.shards]
    record = a.output / f"rollouts_{a.shard}.jsonl"
    done = set()
    if record.is_file():
        done = {(r["id"], r["sample"]) for r in map(json.loads, record.open())}
    jobs = [(r, s) for r in rows for s in range(a.samples) if (r["id"], s) not in done]
    print(f"{len(rows)} problems, {len(done)} done, {len(jobs)} to run", flush=True)
    if not jobs:
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    prompt = {r["id"]: tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(r)}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows}
    longest = max(len(x) for x in tok(list(prompt.values()), add_special_tokens=False)["input_ids"])
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=longest + a.max_tokens + 8, max_num_seqs=a.active,
              gpu_memory_utilization=0.90, enforce_eager=True, disable_log_stats=True, seed=0)
    from vllm.sampling_params import RequestOutputKind
    engine = llm.llm_engine
    by_id = {r["id"]: r for r in rows}

    def submit(job):
        r, s = job
        engine.add_request(f"{r['id']}#{s}", prompt[r["id"]],
                           SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.max_tokens,
                                          seed=1000 * (s + 1), stop=["<|im_end|>"],
                                          output_kind=RequestOutputKind.FINAL_ONLY))

    queue, active, finished, start = iter(jobs), 0, 0, time.monotonic()
    for _ in range(a.active):                 # keep every slot busy: a finished rollout is replaced at once
        job = next(queue, None)
        if job is None:
            break
        submit(job); active += 1
    with record.open("a") as f:
        while active:
            for o in engine.step():
                if not o.finished:
                    continue
                pid, s = o.request_id.rsplit("#", 1)
                c = o.outputs[0]
                f.write(json.dumps({"id": pid, "sample": int(s), "version": by_id[pid]["version"], "output": c.text,
                                    "tokens": len(c.token_ids), "finish_reason": c.finish_reason}) + "\n")
                f.flush()
                finished += 1; active -= 1
                job = next(queue, None)
                if job is not None:
                    submit(job); active += 1
                if finished % 20 == 0:
                    print(f"{time.monotonic() - start:.0f}s: {finished}/{len(jobs)}, {active} active", flush=True)
    print("generation done", flush=True)


if __name__ == "__main__":
    main()
