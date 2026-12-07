"""Reference solutions from the teacher, verified on the tests, for every problem the student fails in all four rollouts.
usage: refsol.py <run dir> <problems.jsonl> <tests dir> <out.jsonl>   (resumable; one retry with the failing test)"""
import glob, json, os, re, sys
from collections import defaultdict
import grade
from luna import ask_text, run

RUN, PROBLEMS, TESTS, OUT = sys.argv[1:5]
P = {r["id"]: r for r in map(json.loads, open(PROBLEMS))}
G = defaultdict(list)
for r in map(json.loads, open(os.path.join(RUN, "graded.jsonl"))):
    G[r["id"]].append(r["verdict"])
fails = {i: P[i] for i, v in G.items() if "pass" not in v}
PROMPT = ("Solve the competitive-programming problem below in Python 3. The program must be correct and fast enough for the "
          "largest inputs under CPython (prefer iterative code, fast input reading and library routines over deep recursion "
          "and slow inner loops).\n{fmt}\nFirst state the key idea in two or three sentences, then give the complete program in "
          "one ```python block.\n\nProblem:\n{problem}{retry}")
STD = "Read from standard input and write to standard output."
FUN = "Complete this starter code (keep the class and method signature):\n```python\n{starter}\n```"


def work(pid, p):
    fmt = FUN.format(starter=p["starter_code"]) if p["starter_code"] else STD
    retry, cost, last = "", 0.0, None
    for attempt in (1, 2):
        text, c = ask_text(PROMPT.format(fmt=fmt, problem=p["content"], retry=retry)); cost += c
        blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text, re.S)
        if not blocks:
            last = {"verdict": "no_code"}; continue
        code = blocks[-1]
        res = grade.run((pid, 0, code, None, os.path.join(TESTS, pid + ".json")))
        last = {"verdict": res["verdict"], "code": code, "idea": text.split("```")[0].strip()[:1500], "attempt": attempt}
        if res["verdict"] == "pass":
            break
        retry = ("\n\nA previous attempt failed (" + res["verdict"] + (": " + res["detail"][:700] if res["detail"] else "") +
                 "). That program was:\n```python\n" + code[:6000] + "\n```\nFind the flaw and write a corrected, faster program.")
    last.update(cost=cost, version=p["version"], difficulty=p["difficulty"])
    if last["verdict"] != "pass":
        last["unverified"] = True
    return last


rows = run(fails, work, OUT, threads=24)
ok = [r for r in rows.values() if r["verdict"] == "pass"]
print("verified", len(ok), "of", len(fails), "| v6", sum(r["version"] == 6 for r in ok), "of", sum(p["version"] == 6 for p in fails.values()))
