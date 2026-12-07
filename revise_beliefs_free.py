"""Luna reads the student's answer written WITH the belief and revises the belief.

usage: revise_beliefs.py <splice174_in.json> <corpus.jsonl> <rollouts.jsonl> <out.jsonl> <corpus_out.jsonl> [ids.txt]
  corpus.jsonl    rows fed to the student (id, hint = belief, messages, ...)
  rollouts.jsonl  the student's samples with that belief
  A problem is revised when all 4 samples are in and at most 1 is correct.   (resumable)
"""
import collections, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

SRC, CORPUS, ROLL, OUT, CORPUS_OUT = sys.argv[1:6]
only = set(open(sys.argv[6]).read().split()) if len(sys.argv) > 6 else None
key = os.environ["OPENROUTER_API_KEY"]
PROMPT = (
    "Below are a math problem, a correct solution, a BELIEF that was given to a student as notes before solving, and "
    "the student's thinking written with that belief in hand. The student still failed: the answers of four attempts "
    "were {answers} (correct: {reference}). The thinking of one attempt is split into numbered paragraphs [P1], [P2], ...\n\n"
    "Step 1. Diagnose why the belief did not work. Choose one failure mode:\n"
    "- not_understood: the student read the belief but could not interpret it, or misread it;\n"
    "- not_adopted: the student understood it but went back to an old method or a remembered result;\n"
    "- new_error: the student followed the belief, and then made a different error it did not cover;\n"
    "- incomplete_plan: the belief was followed but did not say enough to finish;\n"
    "- ran_out: the student was on a correct path and ran out of length.\n\n"
    "Step 2. Find the EARLIEST paragraph where this attempt goes wrong.\n\n"
    "Step 3. Write a REVISED belief that replaces the old one (not an addendum). Keep what worked, reword what was "
    "misread, and add what was missing at the point found in step 2. Requirements:\n"
    "- 60 to 260 words, plain declarative prose, no first person, no mention of a student, a solution, notes or hints.\n"
    "- State the fact, principle or idea itself, why the wrong path taken fails here, and what the plan must therefore "
    "be (which cases, conditions or steps have to be handled, in order).\n"
    "- It may refer to the objects of this problem. It MAY carry out computations and MAY state intermediate numeric "
    "results or counts of this problem wherever that makes the guidance clearer or easier to act on; neither is "
    "required. Use as much or as little detail as the failure calls for.\n"
    "- It must NOT state the final answer, and must NOT state the last quantity from which the final answer is read "
    "off directly (for example the reduced fraction when the answer is m+n).\n\n"
    "Output exactly this JSON and nothing else:\n"
    '{{"failure_mode": "<not_understood|not_adopted|new_error|incomplete_plan|ran_out>", "first_error": <paragraph number>, '
    '"first_error_quote": "<the wrong text, at most 25 words, copied verbatim>", "first_error_why": "<one sentence>", '
    '"what_changed": "<one sentence: how the revised belief differs from the old one>", "belief": "<the revised belief>"}}\n\n'
    "Problem:\n{problem}\n\nCorrect solution:\n{hint}\n\nBelief given to the student:\n{belief}\n\nStudent's thinking:\n{student}"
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
corpus = {}
for l in open(CORPUS):
    r = json.loads(l); corpus[r["id"]] = r
roll = collections.defaultdict(list)
for l in open(ROLL):
    r = json.loads(l); roll[r["id"]].append(r)
ids = [i for i, rs in roll.items() if i in corpus and len(rs) >= 4 and sum(bool(x.get("match_gold")) for x in rs) <= 1
       and (only is None or i in only)]
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if not r.get("failed"):
            done[r["id"]] = r


def pick(rs):
    """a representative failed attempt: finished ones first, the most common wrong answer, then the shortest"""
    wrong = [x for x in rs if not x.get("match_gold")]
    cnt = collections.Counter(x.get("answer") for x in wrong)
    return min(wrong, key=lambda x: (x.get("finish_reason") != "stop", -cnt[x.get("answer")], x.get("tokens") or 0))


def work(i):
    c, rs = cases[i], roll[i]
    s = pick(rs)
    paras = paragraphs(s["output"])
    numbered = "\n\n".join(f"[P{k}] {p}" for k, p in enumerate(paras, 1))
    answers = ", ".join(repr(x.get("answer") or "none (cut off)") for x in rs)
    payload = {"model": "openai/gpt-6-luna",
               "input": PROMPT.format(problem=c["problem"], hint=c["hint"], belief=corpus[i]["hint"], student=numbered,
                                      answers=answers, reference=c["reference"]),
               "reasoning": {"effort": "high"}, "max_output_tokens": 16000,
               "provider": {"only": ["openai"], "allow_fallbacks": False, "data_collection": "deny"}}
    err = ""
    for _ in range(3):
        try:
            req = Request("https://openrouter.ai/api/v1/responses", data=json.dumps(payload).encode(),
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
            d = json.load(urlopen(req, timeout=900))
            text = "\n".join(p.get("text", "") for it in d.get("output", []) if it["type"] == "message"
                             for p in it.get("content", []) if p["type"] == "output_text")
            body = text[text.find("{"):text.rfind("}") + 1]
            j = json.loads(re.sub(r'(?<!\\)\\(?!["\\])', r"\\\\", body))  # LaTeX backslashes are not JSON escapes
            assert len(j["belief"].split()) >= 25
            j.update(id=i, n_paragraphs=len(paras), cost=float((d.get("usage") or {}).get("cost") or 0),
                     old_belief=corpus[i]["hint"], sample=s.get("sample"), sample_answer=s.get("answer"),
                     answers=[x.get("answer") for x in rs], n_correct=sum(bool(x.get("match_gold")) for x in rs),
                     reference=c["reference"])
            return j
        except Exception as e:  # retry on API or parse failure
            err = repr(e)[:200]
    return {"id": i, "failed": True, "error": err}


todo = [i for i in ids if i not in done]
print(len(ids), "problems to revise,", len(done), "done,", len(todo), "to run", flush=True)
with ThreadPoolExecutor(24) as pool, open(OUT, "a") as f:
    for r in pool.map(work, todo):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
rows = {}
for l in open(OUT):
    r = json.loads(l)
    if not r.get("failed"):
        rows[r["id"]] = r
n = leak = 0
with open(CORPUS_OUT, "w") as f:
    for i in ids:
        if i not in rows:
            continue
        c = cases[i]
        flag = bool(leaks(rows[i]["belief"], c["reference"]) or leaks(rows[i]["belief"], c["luna_answer"]))
        leak += flag; n += 1
        f.write(json.dumps({**corpus[i], "hint": rows[i]["belief"], "user_hint": True, "belief_has_answer": flag},
                           ensure_ascii=False) + "\n")
print("revised", n, "of", len(ids), "| containing the answer string", leak, "| cost",
      round(sum(r.get("cost", 0) for r in rows.values()), 3),
      "|", dict(collections.Counter(r["failure_mode"] for r in rows.values())))
