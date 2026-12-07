"""Same-problem placebo: for every round-1 problem the teacher writes notes of the same form and length as the true
guidance, about THIS problem, but built on the student's mistaken idea (plausible, wrong direction, not flagged as wrong).
usage: same_placebo.py <round_dir>   -> <round_dir>/wrong.jsonl, and arm C of stage1.jsonl gets these notes
(the stage1 with the other-problem placebo is kept as stage1_other.jsonl; resumable; writes wrong.done)"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen
key = os.environ["OPENROUTER_API_KEY"]; DD = sys.argv[1]; OUT = f"{DD}/wrong.jsonl"
import shutil
if not os.path.exists(f"{DD}/stage1_other.jsonl"): shutil.copy(f"{DD}/stage1.jsonl", f"{DD}/stage1_other.jsonl")
S1 = [json.loads(l) for l in open(f"{DD}/stage1_other.jsonl")]
PROMPT = (
    "Below are a mathematics problem, a correct solution, the GUIDANCE NOTES that describe the right approach, and the "
    "mistaken idea a student actually followed.\n\n"
    "Write ALTERNATIVE NOTES for the same problem that have exactly the same form as the guidance notes -- same register, "
    "same level of detail, about the same length ({lo} to {hi} words), plain declarative prose, no first person, no "
    "mention of a student, a solution, notes or hints, referring to the same objects of this problem -- but that describe "
    "the approach built on the student's mistaken idea, presented confidently as if it were the way to solve the problem.\n"
    "- The alternative notes must read as a natural, plausible plan; they must NOT say or suggest that the approach is "
    "wrong, doubtful or a common error.\n"
    "- They must NOT contain the key idea of the correct solution or any correct intermediate result that depends on it.\n"
    "- They must not state a final answer (neither the correct one nor a wrong one).\n\n"
    "Output exactly:\n=== NOTES ===\n<the alternative notes, one paragraph>\n=== END ===\n\n"
    "Problem:\n{problem}\n\nCorrect solution:\n{hint}\n\nGuidance notes (right approach):\n{g}\n\n"
    "Student's mistaken idea: \"{quote}\" -- {why}"
)
def leaks(text, reference):
    ref = re.sub(r"\s+", "", str(reference))
    if re.fullmatch(r"-?\d+", ref):
        return len(ref) >= 2 and re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(ref), text) is not None
    return len(ref) >= 3 and ref in re.sub(r"\s+", "", text)
D = {r["id"]: r for r in map(json.loads, open(f"{DD}/diag.jsonl")) if not r.get("failed")}
C = {c["id"]: c for c in json.load(open(f"{DD}/cases.json"))}
G = {r["id"][:-2]: r["hint"] for r in S1 if r["id"].endswith("|B")}
done = {r["id"]: r for r in map(json.loads, open(OUT)) if not r.get("failed")} if os.path.exists(OUT) else {}
def work(i):
    c, d, g = C[i], D[i], G[i]; n0 = len(g.split())
    payload = {"model": "openai/gpt-6-luna", "reasoning": {"effort": "high"}, "max_output_tokens": 16000,
               "input": PROMPT.format(lo=int(0.85 * n0), hi=int(1.15 * n0) + 1, problem=c["problem"], hint=c["hint"], g=g,
                                      quote=d["first_error_quote"], why=d["first_error_why"]),
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    err, cost = "", 0.0
    for _ in range(4):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            r = json.load(urlopen(req, timeout=900)); cost += float((r.get("usage") or {}).get("cost") or 0)
            text = "\n".join(p.get("text", "") for it in r.get("output", []) if it["type"] == "message"
                             for p in it.get("content", []) if p["type"] == "output_text")
            m = re.search(r"=+ *NOTES *=+\s*(.*?)\s*(?:=+ *END|$)", text, flags=re.S); assert m and m.group(1).strip(), "format"
            new = re.sub(r"\s*\n\s*", " ", m.group(1).strip()); n1 = len(new.split())
            assert 0.7 * n0 <= n1 <= 1.35 * n0, f"length {n1} vs {n0}"
            assert not leaks(new, c["reference"]) and not leaks(new, c["luna_answer"]), "answer"
            return {"id": i, "wrong": new, "words": n1, "true_words": n0, "cost": cost}
        except Exception as e:
            err = repr(e)[:200]
    return {"id": i, "failed": True, "error": err, "cost": cost}
todo = [i for i in G if i not in done]
with ThreadPoolExecutor(16) as pool, open(OUT, "a") as f:
    for r in pool.map(work, todo):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
rows = [json.loads(l) for l in open(OUT)]; ok = {r["id"]: r for r in rows if not r.get("failed")}
print("ok", len(ok), "of", len(G), "| cost", round(sum(r["cost"] for r in rows), 3), "| failed", [(r["id"], r["error"]) for r in rows if r.get("failed") and r["id"] not in ok][:5])
n = 0
with open(f"{DD}/stage1.jsonl", "w") as f:
    for r in S1:
        if r["id"].endswith("|C") and r["id"][:-2] in ok:
            r = {**r, "hint": ok[r["id"][:-2]]["wrong"], "placebo": "same_problem_wrong_notes"}; n += 1
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("arm C replaced", n, "of", len(G), "(the rest keep the other-problem placebo)")
if n >= 0.9 * len(G): open(f"{DD}/wrong.done", "w").write(str(n))
