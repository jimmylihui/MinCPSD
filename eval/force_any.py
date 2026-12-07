"""Forced answering for an evaluation run.
  force_any.py build <corpus.jsonl> <rollouts.jsonl> <out_corpus.jsonl>   rows for every truncated rollout:
        cut off while thinking -> thinking + "</think>" ; cut off while answering -> continue as is
  force_any.py score <rollouts.jsonl> <forced_rollouts.jsonl>             original vs forced counts, variants and originals apart
"""
import json, sys, collections
J = lambda p: [json.loads(l) for l in open(p)]
if sys.argv[1] == "build":
    corpus = {r["id"]: r for r in J(sys.argv[2])}; n = collections.Counter()
    with open(sys.argv[4], "w") as f:
        for r in J(sys.argv[3]):
            if r["finish_reason"] == "stop": continue
            row = dict(corpus[r["id"]]); ans = "</think>" in r["output"]
            row.update(orig_id=r["id"], orig_sample=r["sample"], id="%s@%d" % (r["id"], r["sample"]), kind="finish" if ans else "close",
                       raw_prefill=r["output"] if ans else r["output"].rstrip() + "\n</think>\n\n")
            for k in ("hint", "user_hint", "plan"): row.pop(k, None)
            f.write(json.dumps(row) + "\n"); n[row["kind"]] += 1
    print(dict(n))
else:
    R = J(sys.argv[2]); F = {r["id"]: r for r in J(sys.argv[3])}
    for name, sel in (("variants", lambda i: i.startswith("var:")), ("originals", lambda i: not i.startswith("var:")), ("all", lambda i: True)):
        rs = [r for r in R if sel(r["id"])]
        if not rs: continue
        a = collections.defaultdict(int); b = collections.defaultdict(int); tr = sv = 0
        for r in rs:
            g = bool(r["match_gold"]); f = F.get("%s@%d" % (r["id"], r["sample"]))
            a[r["id"]] += g; tr += r["finish_reason"] != "stop"
            g2 = g or bool(f and f["match_gold"]); sv += g2 and not g; b[r["id"]] += g2
        print("%-9s rollouts %d | truncated %d | correct %d -> %d with forced answers (+%d) | problems solved %d -> %d of %d" % (name, len(rs), tr, sum(a.values()), sum(b.values()), sv, sum(v > 0 for v in a.values()), sum(v > 0 for v in b.values()), len(a)))
