import json,re,collections,sys,random
J=lambda p:[json.loads(l) for l in open(p)]
# a rollout "refers to absent context" if it says that a solution, hint or note was given to it
PAT=re.compile(r"(?i)\bthe\s+(?:given|provided|reference|problem'?s|user'?s)\s+(?:solution|hint|guidance)\b"
               r"|\b(?:user|problem|they)\s+(?:has\s+|have\s+)?(?:provided|gave|gives|included)\s+(?:me\s+)?(?:a|the)\s+(?:detailed\s+|full\s+|complete\s+|step-by-step\s+)*solution\b"
               r"|\bthe solution (?:says|states|mentions|said|stated)\b"
               r"|\bsolution (?:provided|given) (?:by|in the problem|above|here)\b")
rest={r["id"] for r in J("data/bench/rest109.jsonl")}
R={"4B base":["wait_base_rollouts.jsonl"],
   "4B sft":["run-rest-sft58/rollouts.jsonl","data/force/dl_sft58.jsonl"],
   "4B opsd":["run-rest-sol58/rollouts.jsonl","data/force/dl_sol58.jsonl"],
   "4B mincpsd":["run-rest-same-r1/rollouts.jsonl","run-var-eval-same-r1/rollouts.jsonl"],
   "8B base":["run-rest-qwen8-r0/rollouts.jsonl","run-var-eval-qwen8-r0/rollouts.jsonl"],
   "8B sft":["run-rest-qwen8-sft58/rollouts.jsonl","run-var-eval-qwen8-sft58/rollouts.jsonl"],
   "8B mincpsd":["run-rest-qwen8-r1/rollouts.jsonl","run-var-eval-qwen8-r1/rollouts.jsonl"]}
random.seed(0)
for k,ps in R.items():
    c=collections.defaultdict(lambda:[0,0]); ex=[]
    seen=set()
    for p in ps:
        for r in J(p):
            key=(r["id"],r["sample"])
            if key in seen: continue
            seen.add(key)
            g="var" if r["id"].startswith("var:") else ("rest" if r["id"] in rest else "orig")
            m=PAT.search(r["output"]); c[g][0]+=bool(m); c[g][1]+=1
            if m: ex.append((r["id"],r["output"][max(0,m.start()-70):m.end()+70].replace("\n"," ")))
    print(k,{g:"%d/%d"%tuple(v) for g,v in sorted(c.items())})
    if "-v" in sys.argv:
        for e in random.sample(ex,min(4,len(ex))): print("     ",e)
