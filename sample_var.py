"""Sample one unguided rollout per problem with a (merged) student model, offline vLLM, one shard per GPU.
Every finished rollout is appended to the output file at once (id, text, token_ids, finish_reason); a restart resumes.
usage: sample_var.py <model_dir> <stage1.jsonl> <out.jsonl> --seed S [--shard k/n] [--max-tokens 16000] [--eager]
"""
import argparse, json, os, sys, time
from pathlib import Path
GRPO = Path(__file__).resolve().parent / "common"   # shared prompt, grading and I/O helpers
sys.path.insert(0, str(GRPO))
import experiment as prior  # noqa: E402
if os.environ.get("EFFORT"):          # gpt-oss: harmony chat template, "Reasoning: <effort>" in the system message
    import re
    def _harmony(tok, messages, tokenize=False):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, reasoning_effort=os.environ["EFFORT"])
        return re.sub(r"Current date: \d{4}-\d\d-\d\d", "Current date: 2026-12-01", text)
    prior.format_prompt = _harmony
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--max-tokens", type=int, default=16000); ap.add_argument("--eager", action="store_true")
args = ap.parse_args()
if __name__ == "__main__":
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    k, n = map(int, args.shard.split("/"))
    rows = [json.loads(l) for l in open(args.data)]
    rows = [r for r in rows if r["id"].endswith("|A")]
    rows = {r["id"][:-2]: r for i, r in enumerate(rows) if i % n == k}
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [i for i in rows if i not in done]
    print(len(rows), "problems in shard,", len(done), "done,", len(todo), "to sample", flush=True)
    if todo:
        tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=20000, gpu_memory_utilization=0.90, seed=0,
                  enforce_eager=args.eager, disable_log_stats=True)
        engine = llm.llm_engine
        for i in todo:
            sp = SamplingParams(n=1, temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.max_tokens, seed=args.seed,
                                skip_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY)
            engine.add_request(i, {"prompt_token_ids": tok(prior.format_prompt(tok, [dict(m) for m in rows[i]["messages"]], tokenize=False), add_special_tokens=False)["input_ids"]}, sp)
        t0, active, ntok = time.time(), len(todo), 0
        with open(args.out, "a") as f:
            while active:
                for o in engine.step():
                    if not o.finished:
                        continue
                    c = o.outputs[0]; ids = list(c.token_ids); ntok += len(ids); active -= 1
                    f.write(json.dumps({"id": o.request_id, "token_ids": ids, "finish_reason": c.finish_reason, "tokens": len(ids),
                                        "text": c.text}, ensure_ascii=False) + "\n"); f.flush()
                    print(f"{time.time()-t0:.0f}s: {len(todo)-active}/{len(todo)} done ({o.request_id}, {len(ids)} tokens, {c.finish_reason})", flush=True)
        dt = time.time() - t0
        print(f"sampled {len(todo)} rollouts, {ntok} tokens in {dt:.0f}s = {ntok/dt:.0f} tok/s", flush=True)
