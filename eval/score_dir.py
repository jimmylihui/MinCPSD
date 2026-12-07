import json, sys, collections
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(d + "/rollouts.jsonl")]
    print("==", d, len(rows))
    for name, sel in (("variants", True), ("originals", False)):
        rs = [r for r in rows if r["id"].startswith("var:") == sel]
        byp = collections.defaultdict(list)
        for r in rs:
            byp[r["id"]].append(bool(r["match_gold"]))
        print(name, "rollouts", sum(r["match_gold"] for r in rs), len(rs),
              "pass@4", sum(any(v) for v in byp.values()), len(byp),
              "truncated", sum(r["finish_reason"] == "length" for r in rs),
              "counts", sorted(collections.Counter(len(v) for v in byp.values()).items()))
        src = collections.defaultdict(lambda: [0, 0])
        for r in rs:
            k = r["id"].replace("var:", "").split(":")[0]
            src[k][0] += bool(r["match_gold"]); src[k][1] += 1
        print("  ", dict(src))
        print("   solved:", sorted(k for k, v in byp.items() if any(v)))
