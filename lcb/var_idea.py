"""The teacher states the key idea of its verified reference program for every v6 variant (same form as refsol.py's idea)."""
import json, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from luna import ask_text
OUT = "data/var6/idea.jsonl"
V = {}
for l in open("data/var6/variants.jsonl"):
    r = json.loads(l)
    if r.get("problem") and r.get("code"): V[r["problem"]["id"]] = r
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()
P = ("Below are a competitive-programming problem and a correct Python 3 program for it. State the key idea of the solution "
     "in two or three sentences, as plain text with no code and no preamble.\n\nProblem:\n{problem}\n\nProgram:\n```python\n{code}\n```")
def work(i):
    text, c = ask_text(P.format(problem=V[i]["problem"]["content"], code=V[i]["code"]), effort="low", max_out=4000)
    return {"id": i, "idea": text.strip()[:1500], "cost": c}
todo = [i for i in V if i not in done]; cost = 0
with ThreadPoolExecutor(16) as ex, open(OUT, "a") as f:
    for fu in as_completed([ex.submit(work, i) for i in todo]):
        try: r = fu.result()
        except Exception as e: print("failed", repr(e)[:100]); continue
        if r["idea"]: f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); cost += r["cost"]
print("ideas", sum(1 for _ in open(OUT)), "of", len(V), "| cost %.3f" % cost)
