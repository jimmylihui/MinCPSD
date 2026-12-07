"""Shared teacher call. Key from OPENROUTER_API_KEY."""
import json, os
from urllib.request import Request, urlopen


def ask(prompt, effort="medium", max_out=12000, tries=4, check=None):
    key = os.environ["OPENROUTER_API_KEY"]
    payload = {"model": "openai/gpt-6-luna", "input": prompt, "reasoning": {"effort": effort}, "max_output_tokens": max_out,
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    err, cost = "", 0.0
    for _ in range(tries):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urlopen(req, timeout=900)); cost += float((d.get("usage") or {}).get("cost") or 0)
            text = "\n".join(c.get("text", "") for it in d.get("output", []) if it["type"] == "message"
                             for c in it.get("content", []) if c["type"] == "output_text")
            j = json.loads(text[text.find("{"):text.rfind("}") + 1])
            if check:
                check(j)
            j["cost"] = cost
            return j
        except Exception as e:
            err = repr(e)[:200]
    return {"failed": True, "error": err, "cost": cost}


def run(items, work, out, key="id", threads=16):
    """items: dict id -> payload; resumable append to out."""
    from concurrent.futures import ThreadPoolExecutor
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)[key] for l in open(out) if not json.loads(l).get("failed")}
    todo = [i for i in items if i not in done]
    print(len(items), "items,", len(done), "done,", len(todo), "to run", flush=True)

    def one(i):
        r = work(i, items[i]); r[key] = i
        return r
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(threads) as pool, open(out, "a") as f:
        for n, fut in enumerate(as_completed([pool.submit(one, i) for i in todo]), 1):   # write as each one finishes
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n"); f.flush()
            if n % 20 == 0:
                print(" ", n, "of", len(todo), flush=True)
    rows = {}
    for l in open(out):
        r = json.loads(l)
        if not r.get("failed"):
            rows[r[key]] = r
    print("ok", len(rows), "| cost", round(sum(float(json.loads(l).get("cost") or 0) for l in open(out)), 3), flush=True)
    return rows


def ask_text(prompt, effort="high", max_out=30000, tries=2):
    """Plain-text answer (for programs, which do not survive JSON escaping). Returns (text, cost)."""
    key = os.environ["OPENROUTER_API_KEY"]
    payload = {"model": "openai/gpt-6-luna", "input": prompt, "reasoning": {"effort": effort}, "max_output_tokens": max_out,
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    cost = 0.0
    for _ in range(tries):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urlopen(req, timeout=900)); cost += float((d.get("usage") or {}).get("cost") or 0)
            text = "\n".join(c.get("text", "") for it in d.get("output", []) if it["type"] == "message"
                             for c in it.get("content", []) if c["type"] == "output_text")
            if text.strip():
                return text, cost
        except Exception:
            pass
    return "", cost
