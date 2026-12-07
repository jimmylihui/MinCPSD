"""Luna judges, for every student sample, whether the thinking follows the belief's line of thought
(independent of whether the final answer is right).

usage: judge_follow.py <corpus.jsonl> <rollouts.jsonl> <out.jsonl> [ids.txt]      (resumable per id+sample)
  corpus.jsonl gives the belief (field hint) for each id; the rollouts may come from a run with or without it.
"""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

CORPUS, ROLL, OUT = sys.argv[1:4]
only = set(open(sys.argv[4]).read().split()) if len(sys.argv) > 4 else None
key = os.environ["OPENROUTER_API_KEY"]
PROMPT = (
    "Below are a math problem, a BELIEF (a statement of the right way to think about one point of the problem), and one "
    "attempt's thinking, split into numbered paragraphs [P1], [P2], ...\n\n"
    "Judge ONLY whether the thinking proceeds along the line of thought of the belief. Do not judge whether the final "
    "answer is right: a problem can contain several difficulties, and an attempt that follows the belief and later "
    "fails for a different reason still counts as following it.\n\n"
    "- follows = \"yes\": the main line of the attempt holds the belief's fact or idea, interpreted correctly, and "
    "builds its work on it (it need not finish, and may err elsewhere).\n"
    "- follows = \"partial\": the idea appears and is used for a while, but is misapplied in part, or is dropped later "
    "for another approach.\n"
    "- follows = \"no\": the idea never becomes the working line: it is absent, misread, doubted and set aside, or only "
    "restated without being used.\n\n"
    "Also decide whether the specific mistake or gap the belief addresses still occurs in this attempt.\n\n"
    "Output exactly this JSON and nothing else:\n"
    '{{"follows": "<yes|partial|no>", "interpreted_correctly": <true|false>, "target_issue_still_occurs": <true|false>, '
    '"depart_paragraph": <paragraph number where the attempt leaves the belief\'s line, or 0 if it never does or never '
    'joins it>, "evidence_quote": "<at most 25 words copied verbatim that best support the verdict>", '
    '"why": "<one sentence>"}}\n\n'
    "Problem:\n{problem}\n\nBelief:\n{belief}\n\nThinking:\n{student}"
)


def paragraphs(output):
    think = output[:output.rfind("</think>")] if "</think>" in output else output
    body = think.lstrip()
    if body.startswith("<think>"):
        body = body[len("<think>"):]
    return [p for p in re.split(r"\n\s*\n", body.strip("\n")) if p.strip()]


corpus = {}
for l in open(CORPUS):
    r = json.loads(l); corpus[r["id"]] = r
rows = [json.loads(l) for l in open(ROLL)]
rows = [r for r in rows if r["id"] in corpus and (only is None or r["id"] in only)]
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        r = json.loads(l)
        if not r.get("failed"):
            done.add((r["id"], r["sample"]))


def work(s):
    c = corpus[s["id"]]
    paras = paragraphs(s["output"])
    numbered = "\n\n".join(f"[P{k}] {p}" for k, p in enumerate(paras, 1))
    payload = {"model": "openai/gpt-6-luna",
               "input": PROMPT.format(problem=c["problem"], belief=c["hint"], student=numbered),
               "reasoning": {"effort": "medium"}, "max_output_tokens": 8000,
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
            j = json.loads(re.sub(r'(?<!\\)\\(?!["\\])', r"\\\\", body))
            assert j["follows"] in ("yes", "partial", "no")
            j.update(id=s["id"], sample=s["sample"], match_gold=bool(s.get("match_gold")), answer=s.get("answer"),
                     tokens=s.get("tokens"), finish_reason=s.get("finish_reason"), n_paragraphs=len(paras),
                     cost=float((d.get("usage") or {}).get("cost") or 0))
            return j
        except Exception as e:
            err = repr(e)[:200]
    return {"id": s["id"], "sample": s["sample"], "failed": True, "error": err}


todo = [r for r in rows if (r["id"], r["sample"]) not in done]
print(len(rows), "samples,", len(done), "done,", len(todo), "to run", flush=True)
with ThreadPoolExecutor(24) as pool, open(OUT, "a") as f:
    for r in pool.map(work, todo):
        f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
allr = [json.loads(l) for l in open(OUT)]
print("ok", sum(not r.get("failed") for r in allr), "failed", sum(bool(r.get("failed")) for r in allr),
      "cost", round(sum(r.get("cost", 0) for r in allr), 3))
