"""Round >= 2 diagnosis: the teacher reads one failed chain of the current student with a reference solution, decides the
error type and writes the guidance (a corrective belief for a calculation error, the key idea for an approach error).

usage: mr_diagnose.py <cases.json> <out.jsonl>     (resumable)
"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

SRC, OUT = sys.argv[1:3]
key = os.environ["OPENROUTER_API_KEY"]
PROMPT = (
    "Below are a math problem, a correct solution, and a student's thinking that ends in a wrong answer (or never "
    "reaches one). The thinking is split into numbered paragraphs [P1], [P2], ...\n\n"
    "Step 1. Identify the key idea of the correct solution: the insight or method without which the problem cannot be "
    "solved.\n\n"
    "Step 2. Decide the type of the failure, exactly one of:\n"
    "- calculation: the student is on a workable path and holds the key idea, and fails through a specific false "
    "belief, misreading, unjustified assumption, or a computation, bookkeeping or counting slip.\n"
    "- approach: the student never has a workable approach, or the key idea appears and is dropped; no single "
    "corrected statement would fix the attempt.\n\n"
    "Step 3. Find the EARLIEST paragraph where the attempt goes wrong. For a calculation failure this is the first "
    "paragraph in which something actually wrong is written that leads to the failure (ignore tentative ideas that "
    "are discarded at once and harmless detours). For an approach failure it is the first point at which the student "
    "commits to a direction that cannot work, or turns away from the key idea.\n\n"
    "Step 4. Write the GUIDANCE the student was missing at that point. For a calculation failure, state the correct "
    "fact or principle, why the natural wrong assumption fails here, and what the plan must therefore be. For an "
    "approach failure, state the right way to look at the problem (the key idea), why the approach taken cannot work "
    "here, and the main steps of the plan in order. Requirements:\n"
    "- 60 to 260 words, plain declarative prose, no first person, no mention of a student, a solution, notes or hints.\n"
    "- It may refer to the objects of this problem. It MAY carry out computations and MAY state intermediate numeric "
    "results or counts of this problem wherever that makes the guidance clearer or easier to act on; neither is "
    "required. Use as much or as little detail as the failure calls for.\n"
    "- It must NOT state the final answer, and must NOT state the last quantity from which the final answer is read "
    "off directly (for example the reduced fraction when the answer is m+n).\n\n"
    "Output exactly this JSON and nothing else:\n"
    '{{"key_idea": "<one sentence>", "error_type": "<calculation|approach>", "first_error": <paragraph number>, '
    '"first_error_quote": "<what the student wrote there, at most 25 words, copied verbatim>", '
    '"first_error_why": "<one sentence>", "belief": "<the guidance>"}}\n\n'
    "Problem:\n{problem}\n\nCorrect solution:\n{hint}\n\nStudent's thinking:\n{student}"
)


def paragraphs(output):
    think = output[:output.rfind("</think>")] if "</think>" in output else output
    body = think.lstrip()
    if body.startswith("<think>"):
        body = body[len("<think>"):]
    return [p for p in re.split(r"\n\s*\n", body.strip("\n")) if p.strip()]


def leaks(belief, reference):
    ref = re.sub(r"\s+", "", str(reference))
    if re.fullmatch(r"-?\d+", ref):
        return len(ref) >= 2 and re.search(r"(?<![\d.])%s(?![\d.])" % re.escape(ref), belief) is not None
    return len(ref) >= 3 and ref in re.sub(r"\s+", "", belief)


cases = {c["id"]: c for c in json.load(open(SRC))}
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if not r.get("failed"):
            done[r["id"]] = r


def work(i):
    c = cases[i]
    paras = paragraphs(c["student"]["output"])
    numbered = "\n\n".join(f"[P{k}] {p}" for k, p in enumerate(paras, 1))
    payload = {"model": "openai/gpt-6-luna", "input": PROMPT.format(problem=c["problem"], hint=c["hint"], student=numbered),
               "reasoning": {"effort": "high"}, "max_output_tokens": 16000,
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    err, cost = "", 0.0
    for _ in range(4):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urlopen(req, timeout=900)); cost += float((d.get("usage") or {}).get("cost") or 0)
            text = "\n".join(p.get("text", "") for it in d.get("output", []) if it["type"] == "message"
                             for p in it.get("content", []) if p["type"] == "output_text")
            body = text[text.find("{"):text.rfind("}") + 1]
            j = json.loads(re.sub(r'(?<!\\)\\(?!["\\])', r"\\\\", body))  # LaTeX backslashes are not JSON escapes
            belief = j["belief"].strip(); n = len(belief.split())
            assert j["error_type"] in ("calculation", "approach"), "type"
            assert 55 <= n <= 280, f"length {n}"
            assert not leaks(belief, c["reference"]) and not leaks(belief, c["luna_answer"]), "answer in guidance"
            norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
            q, k = j.get("first_error_quote", ""), int(j["first_error"])
            j.update(id=i, belief=belief, words=n, n_paragraphs=len(paras), cost=cost, student_answer=c["student"].get("answer"),
                     reference=c["reference"], quote_in_paragraph=bool(q) and 1 <= k <= len(paras) and norm(q)[:60] in norm(paras[k - 1]))
            return j
        except Exception as e:  # retry on API, parse or constraint failure
            err = repr(e)[:200]
    return {"id": i, "failed": True, "error": err, "cost": cost}


todo = [i for i in cases if i not in done]
print(len(cases), "problems,", len(done), "done,", len(todo), "to run", flush=True)
with ThreadPoolExecutor(16) as pool, open(OUT, "a") as f:
    for r in pool.map(work, todo):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
rows = [json.loads(l) for l in open(OUT)]
ok = {r["id"]: r for r in rows if not r.get("failed")}
print("ok", len(ok), "of", len(cases), "| types", {t: sum(r["error_type"] == t for r in ok.values()) for t in ("calculation", "approach")},
      "| cost", round(sum(float(r.get("cost") or 0) for r in rows), 3))
sys.exit(0 if len(ok) >= 0.9 * len(cases) else 1)
