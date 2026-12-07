"""helpers for multi-round MinOPSD (round R >= 2).
  select <prev_eval_rollouts.jsonl> <variant_guidance.json> <evalall.jsonl> <round_dir> [notall]
      (default: the variants failed in all four rollouts; notall: every variant not solved in all four, diagnosed on a wrong rollout)
        training variants the previous student fails in all four unguided rollouts -> cases.json (one failed chain each)
  corpus <round_dir>                       diag.jsonl -> corpus_v1.jsonl (guidance in the user turn)
  todo <corpus.jsonl> <run_dir> <k>        rows without 4 finished samples -> k shards of a new attempt; prints "<attempt> <remaining>"
  merge <run_dir>                          all attempts -> <run_dir>/rollouts.jsonl (one row per id and sample)
  accept <round_dir> <v>                   judge_v<v>.jsonl -> revise_v<v>.txt (ids where no rollout follows the guidance)
  stage1 <round_dir>                       accepted guidance -> guidance.json, stage1.jsonl (A plain, B guidance, C placebo), n_train
"""
import collections, glob, json, os, re, sys
cmd = sys.argv[1]
jl = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def pick(rs):
    """a representative failed attempt: finished ones first, the most common wrong answer, then the shortest"""
    cnt = collections.Counter(x.get("answer") for x in rs)
    return min(rs, key=lambda x: (x.get("finish_reason") != "stop", -cnt[x.get("answer")], x.get("tokens") or 0))


def follows(judge_path):
    J = collections.defaultdict(collections.Counter)
    for r in jl(judge_path):
        if not r.get("failed"): J[r["id"]][r["follows"]] += 1
    return J


if cmd == "select":
    roll, guid, evalall, D = sys.argv[2:6]; os.makedirs(D, exist_ok=True); notall = sys.argv[6:7] == ["notall"]
    var = {x["id"]: x for x in json.load(open(guid))}
    rows = {r["id"]: r for r in jl(evalall)}
    by = collections.defaultdict(list)
    for r in jl(roll):
        if r["id"] in var: by[r["id"]].append(r)
    assert len(by) == len(var) and all(len(v) == 4 for v in by.values()), (len(by), collections.Counter(len(v) for v in by.values()))
    cases, hist = [], collections.Counter()
    for i in var:
        rs = by[i]; k = sum(bool(x["match_gold"]) for x in rs); hist[k] += 1
        if k == 4 or (k and not notall): continue
        s, v, e = pick([x for x in rs if not x["match_gold"]]), var[i], rows[i]
        cases.append({"id": i, "source": v["source"], "bench": v["bench"], "problem": v["problem"], "reference": e["reference"], "mode": e["mode"],
                      "luna_answer": e["luna_answer"], "hint": v["solution"], "messages": e["messages"], "round1_type": v["error_type"],
                      "answers": [x.get("answer") for x in rs],
                      "student": {"attempt": s["sample"], "tokens": s["tokens"], "answer": s["answer"], "finished": s["finish_reason"] == "stop", "output": s["output"]}})
    json.dump(cases, open(f"{D}/cases.json", "w"), ensure_ascii=False)
    print("variants", len(var), "| correct-count histogram", dict(sorted(hist.items())), "| not all four correct" if notall else "| all-fail", len(cases),
          "| picked chain finished", sum(c["student"]["finished"] for c in cases))
elif cmd == "corpus":
    D = sys.argv[2]; cases = {c["id"]: c for c in json.load(open(f"{D}/cases.json"))}; n = 0
    with open(f"{D}/corpus_v1.jsonl", "w") as f:
        for r in jl(f"{D}/diag.jsonl"):
            if r.get("failed"): continue
            c = cases[r["id"]]; n += 1
            f.write(json.dumps({"id": c["id"], "messages": c["messages"], "problem": c["problem"], "mode": c["mode"], "reference": c["reference"],
                                "luna_answer": c["luna_answer"], "hint": r["belief"], "user_hint": True, "belief_has_answer": False}, ensure_ascii=False) + "\n")
    print("corpus rows", n, "of", len(cases))
elif cmd == "todo":
    corpus, run, k = sys.argv[2], sys.argv[3], int(sys.argv[4])
    have = collections.defaultdict(set)
    for p in glob.glob(f"{run}/att*_*/rollouts.jsonl"):
        for r in jl(p): have[r["id"]].add(r["sample"])
    rows = [r for r in jl(corpus) if len(have[r["id"]]) < 4]
    t = 1 + max([int(re.search(r"att(\d+)_", p).group(1)) for p in glob.glob(f"{run}/att*_*.jsonl")] or [0])
    if rows:
        for j in range(k):
            open(f"{run}/att{t}_{j}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows[j::k]))
    print(t, len(rows))
elif cmd == "merge":
    run = sys.argv[2]; seen, out = set(), []
    for p in sorted(glob.glob(f"{run}/att*_*/rollouts.jsonl")):
        for r in jl(p):
            if (r["id"], r["sample"]) not in seen: seen.add((r["id"], r["sample"])); out.append(r)
    open(f"{run}/rollouts.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print("merged", len(out), "rollouts,", sum(bool(r["match_gold"]) for r in out), "correct")
elif cmd == "accept":
    D, v = sys.argv[2], sys.argv[3]
    ids = [r["id"] for r in jl(f"{D}/corpus_v{v}.jsonl")]; J = follows(f"{D}/judge_v{v}.jsonl")
    rev = [i for i in ids if J[i]["yes"] + J[i]["partial"] == 0]
    open(f"{D}/revise_v{v}.txt", "w").write("".join(i + "\n" for i in rev))
    print(f"v{v}: guidance", len(ids), "| some rollout follows", len(ids) - len(rev), "| to revise", len(rev))
elif cmd == "stage1":
    D = sys.argv[2]; cases = {c["id"]: c for c in json.load(open(f"{D}/cases.json"))}
    diag = {r["id"]: r for r in jl(f"{D}/diag.jsonl") if not r.get("failed")}
    acc = {}
    for v in (1, 2):
        J = follows(f"{D}/judge_v{v}.jsonl"); R = collections.defaultdict(list)
        for r in jl(f"run-mr-{os.path.basename(D)}-g{v}/rollouts.jsonl"): R[r["id"]].append(bool(r["match_gold"]))
        for r in jl(f"{D}/corpus_v{v}.jsonl"):
            i = r["id"]
            if i in acc or r.get("belief_has_answer") or J[i]["yes"] + J[i]["partial"] == 0: continue
            acc[i] = {"id": i, "source": cases[i]["source"], "error_type": diag[i]["error_type"], "round1_type": cases[i]["round1_type"],
                      "key_idea": diag[i].get("key_idea"), "first_error_why": diag[i].get("first_error_why"), "guidance": r["hint"],
                      "accepted_version": v, "follows": dict(J[i]), "guided_correct": sum(R[i]), "guided_rollouts": len(R[i])}
    out = [acc[i] for i in cases if i in acc]
    json.dump(out, open(f"{D}/guidance.json", "w"), ensure_ascii=False, indent=1)
    with open(f"{D}/stage1.jsonl", "w") as f:
        for n, a in enumerate(out):
            c = cases[a["id"]]
            other = next(out[(n + d) % len(out)] for d in range(1, len(out)) if out[(n + d) % len(out)]["source"] != a["source"])
            base = {"messages": c["messages"], "problem": c["problem"], "mode": c["mode"], "reference": c["reference"], "luna_answer": c["luna_answer"], "raw_prefill": ""}
            f.write(json.dumps({**base, "id": a["id"] + "|A"}, ensure_ascii=False) + "\n")
            f.write(json.dumps({**base, "id": a["id"] + "|B", "user_hint": True, "hint": a["guidance"]}, ensure_ascii=False) + "\n")
            f.write(json.dumps({**base, "id": a["id"] + "|C", "user_hint": True, "hint": other["guidance"]}, ensure_ascii=False) + "\n")
    open(f"{D}/n_train", "w").write(str(len(out)))
    print("all-fail", len(cases), "| accepted", len(out), "| by type", dict(collections.Counter(a["error_type"] for a in out)),
          "| by version", dict(collections.Counter(a["accepted_version"] for a in out)),
          "| guided correct", sum(a["guided_correct"] for a in out), "/", sum(a["guided_rollouts"] for a in out))
