"""Training data of the SFT and OPSD baselines for both arms, on the same problems as MinCPSD.
OPSD: the hint slot holds the teacher's full reference solution (idea + program); SFT: idea as thinking, program as answer."""
import json, os, sys
from gen import SYSTEM, user
ref = {r["id"]: r for r in map(json.loads, open("data/refsol.jsonl")) if r.get("verdict") == "pass"}
vref = {r["id"]: r for r in map(json.loads, open("data/var6/ref.jsonl"))}
for r in map(json.loads, open("data/var6/idea.jsonl")): vref[r["id"]]["idea"] = r["idea"]
print("var ref keys", sorted(next(iter(vref.values())).keys()))
for arm, R in (("arm1", ref), ("arm2", vref)):
    C = {c["id"]: c for c in json.load(open(f"{arm}/cases.json"))}
    ids = [json.loads(l)["id"][:-2] for l in open(f"{arm}/stage1.jsonl") if json.loads(l)["id"].endswith("|A")]
    os.makedirs(arm + "-base", exist_ok=True); n = 0; miss = []
    with open(f"{arm}-base/sol_stage1.jsonl", "w") as f, open(f"{arm}-base/sft.jsonl", "w") as g:
        for pid in ids:
            r = R.get(pid); p = C[pid]["problem"]
            if not r or not r.get("code"):
                miss.append(pid); continue
            idea = (r.get("idea") or "").strip(); code = r["code"].strip()
            sol = (idea + "\n\n" if idea else "") + "```python\n" + code + "\n```"
            for a, hint in (("A", None), ("B", sol)):
                f.write(json.dumps({"id": f"{pid}|{a}", "messages": [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user({**p, "hint": hint})}]}, ensure_ascii=False) + "\n")
            g.write(json.dumps({"id": pid, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user(p)}],
                                "thinking": idea, "code": code}, ensure_ascii=False) + "\n"); n += 1
    print(arm, "problems", n, "of", len(ids), "missing", miss)
