"""Forced answering for rollouts cut at the token limit: close the thinking, open a python block and let the model
write the program. Output goes to <run>-forced/rollouts_0.jsonl in the format grade.py reads."""
import argparse, glob, json, re
from pathlib import Path
from gen import SYSTEM, user

CLOSE = "\n\nI have used up my thinking budget, so I will write the final program now.\n</think>\n\n```python\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--problems", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--max-tokens", type=int, default=30000)
    p.add_argument("--answer-tokens", type=int, default=3000)
    a = p.parse_args()
    rows = {r["id"]: r for r in map(json.loads, a.problems.open())}
    out_dir = Path(str(a.run) + "-forced"); out_dir.mkdir(exist_ok=True)
    record = out_dir / "rollouts_0.jsonl"
    done = {(r["id"], r["sample"]) for r in map(json.loads, record.open())} if record.is_file() else set()
    jobs = []
    for f in sorted(glob.glob(str(a.run / "rollouts_*.jsonl"))):
        for r in map(json.loads, open(f)):
            if not (r["tokens"] >= a.max_tokens or r["finish_reason"] == "length") or (r["id"], r["sample"]) in done:
                continue
            text = r["output"]
            if "</think>" in text:
                if re.search(r"```(?:python|py|Python)?\s*\n(.*?)```", text.split("</think>")[-1], re.S):
                    continue                                   # already has a complete program
                prefix = text.split("</think>")[0] + "\n</think>\n\n```python\n"
            else:
                prefix = text + CLOSE
            jobs.append((r, prefix))
    print(len(done), "done,", len(jobs), "to force", flush=True)
    if not jobs:
        return
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    prompts = []
    for r, prefix in jobs:
        row = rows[r["id"]]
        head = tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(row)}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prompts.append(head + prefix)
    longest = max(len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"])
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=longest + a.answer_tokens + 8, max_num_seqs=64,
              gpu_memory_utilization=0.90, enforce_eager=True, disable_log_stats=True, seed=0)
    with record.open("a") as f:
        for i in range(0, len(jobs), 256):
            chunk = jobs[i:i + 256]
            sp = [SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=a.answer_tokens,
                                 seed=1000 * (r["sample"] + 1), stop=["<|im_end|>", "```"]) for r, _ in chunk]
            outs = llm.generate(prompts[i:i + 256], sp)
            for (r, prefix), o in zip(chunk, outs):
                c = o.outputs[0]
                f.write(json.dumps({"id": r["id"], "sample": r["sample"], "version": r["version"],
                                    "output": prefix + c.text + "\n```\n", "tokens": len(c.token_ids),
                                    "finish_reason": "forced", "answer_finish": c.finish_reason}) + "\n")
            f.flush(); print(i + len(chunk), "of", len(jobs), flush=True)
    print("forcing done", flush=True)


if __name__ == "__main__":
    main()
