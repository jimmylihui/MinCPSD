"""The teacher reads one failed rollout (thinking + program + failing test) per unsolved problem and labels the failure.

usage: diagnose.py <run dir> <problems.jsonl> <out.jsonl>     (resumable; needs OPENROUTER_API_KEY)
A problem is diagnosed when none of its rollouts passes. The rollout shown is the first one that finished with a program
(else the first one)."""
import glob, json, os, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

RUN, PROBLEMS, OUT = sys.argv[1:4]
key = os.environ["OPENROUTER_API_KEY"]
CATS = ["misread_problem", "missing_key_insight", "incorrect_algorithm", "too_slow_algorithm", "edge_case",
        "off_by_one_or_indexing", "implementation_bug", "io_or_format", "no_solution_reached"]
TECH = ["simulation_or_ad_hoc", "greedy", "dynamic_programming", "graph_or_tree", "math_or_number_theory",
        "combinatorics_or_counting", "string", "data_structure", "binary_search_or_two_pointers", "geometry",
        "bit_manipulation", "game_or_constructive", "sorting_or_prefix_sums", "other"]
PROMPT = (
    "Below are a competitive-programming problem, a student's thinking, the Python program it produced (if any), and "
    "the outcome on the tests. The submission failed.\n\n"
    "Step 1. State the key idea of a correct and efficient solution in one sentence.\n"
    "Step 2. Decide the type of the failure, exactly one of:\n"
    "- implementation: the student has a workable algorithm that is correct and fast enough in principle, and fails "
    "through a bug, an unhandled edge case, an indexing or off-by-one slip, a misread detail, or an input/output mistake.\n"
    "- approach: the algorithm itself is wrong or too slow, or the student never reaches a workable algorithm; no "
    "local fix to the program would make it pass.\n"
    "Step 3. Choose the single best category from: " + ", ".join(CATS) + ".\n"
    "Step 4. Choose the main technique that a correct solution needs, from: " + ", ".join(TECH) + ".\n"
    "Step 5. Describe the mistake in one sentence in GENERAL terms, without the names, numbers or story of this "
    "problem, so that the same sentence could describe a failure on a different problem (for example: 'uses a greedy "
    "choice by largest value where an exchange argument fails and dynamic programming over prefixes is needed').\n\n"
    "Output exactly this JSON and nothing else:\n"
    '{{"key_idea": "<one sentence>", "error_type": "<implementation|approach>", "category": "<one category>", '
    '"technique": "<one technique>", "mistake": "<one general sentence>", "specific": "<one sentence on what went '
    'wrong in this problem>"}}\n\n'
    "Problem:\n{problem}\n\nStudent's thinking:\n{thinking}\n\nStudent's program:\n{program}\n\nOutcome: {outcome}"
)


def clip(text, n):
    return text if len(text) <= n else text[: n // 2] + "\n[... middle omitted ...]\n" + text[-n // 2:]


problems = {r["id"]: r for r in map(json.loads, open(PROBLEMS))}
rollouts = {}
for f in glob.glob(os.path.join(RUN, "rollouts_*.jsonl")):
    for r in map(json.loads, open(f)):
        rollouts[(r["id"], r["sample"])] = r
graded = defaultdict(list)
for r in map(json.loads, open(os.path.join(RUN, "graded.jsonl"))):
    graded[r["id"]].append(r)
cases = {}
for pid, gs in graded.items():
    if any(g["verdict"] == "pass" for g in gs):
        continue
    if os.environ.get("VERSIONS") and str(problems[pid]["version"]) not in os.environ["VERSIONS"].split(","):
        continue
    gs.sort(key=lambda g: (g["verdict"] in ("truncated", "no_code"), g["sample"]))
    cases[pid] = gs[0]
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if not r.get("failed"):
            done[r["id"]] = r


def work(pid):
    g, p = cases[pid], problems[pid]
    out = rollouts[(pid, g["sample"])]["output"]
    think, _, answer = out.partition("</think>")
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", answer, re.S)
    outcome = {"wrong_answer": "wrong answer on a test: " + g["detail"], "runtime_error": "runtime error: " + g["detail"],
               "timeout": "time limit exceeded", "no_code": "the answer contains no program",
               "truncated": "the thinking reached the length limit before any program was written"}[g["verdict"]]
    payload = {"model": "openai/gpt-6-luna",
               "input": PROMPT.format(problem=p["content"] + ("\n\nStarter code:\n" + p["starter_code"] if p["starter_code"] else ""),
                                      thinking=clip(think.replace("<think>", "").strip(), 60000),
                                      program=blocks[-1] if blocks else "(none)", outcome=outcome),
               "reasoning": {"effort": "medium"}, "max_output_tokens": 12000,
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    err, cost = "", 0.0
    for _ in range(4):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urlopen(req, timeout=900)); cost += float((d.get("usage") or {}).get("cost") or 0)
            text = "\n".join(c.get("text", "") for it in d.get("output", []) if it["type"] == "message"
                             for c in it.get("content", []) if c["type"] == "output_text")
            j = json.loads(text[text.find("{"):text.rfind("}") + 1])
            assert j["error_type"] in ("implementation", "approach") and j["category"] in CATS and j["technique"] in TECH
            j.update(id=pid, version=p["version"], platform=p["platform"], difficulty=p["difficulty"], verdict=g["verdict"],
                     sample=g["sample"], cost=cost)
            return j
        except Exception as e:
            err = repr(e)[:200]
    return {"id": pid, "failed": True, "error": err, "cost": cost}


todo = [i for i in cases if i not in done]
if os.environ.get("LIMIT"):
    todo = todo[: int(os.environ["LIMIT"])]
print(len(cases), "unsolved problems,", len(done), "done,", len(todo), "to run", flush=True)
with ThreadPoolExecutor(16) as pool, open(OUT, "a") as f:
    for r in pool.map(work, todo):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
rows = [json.loads(l) for l in open(OUT)]
print("ok", sum(not r.get("failed") for r in rows), "| cost", round(sum(float(r.get("cost") or 0) for r in rows), 3))
