import json,collections,os
J=lambda p:[json.loads(l) for l in open(p)]
rest={r["id"] for r in J("data/bench/rest109.jsonl")}
SRC=["aime24","aime25","aime26","hmmt_feb25","hmmt_nov25"]
def score(R,Fs,sel):
    F={}
    for p in Fs:
        if os.path.exists(p): F.update({r["id"]:r for r in J(p)})
    ok=collections.defaultdict(int); n=collections.Counter(); rc=0
    for r in J(R):
        if r["id"].startswith("var:") or not sel(r["id"]): continue
        f=F.get("%s@%d"%(r["id"],r["sample"])); g=bool(r["match_gold"]) or bool(f and f["match_gold"])
        ok[r["id"]]+=g; n[r["id"]]+=1; rc+=g
    assert set(n.values())=={4},collections.Counter(n.values())
    s={k:[0,0] for k in SRC}
    for i in n: k=i.split(":")[0]; s[k][0]+=ok[i]>0; s[k][1]+=1
    pc=[100*s[k][0]/s[k][1] for k in SRC]
    return "rollouts %d | pass %d/%d | "%(rc,sum(v[0] for v in s.values()),len(n))+" ".join("%d/%d=%.1f"%(s[k][0],s[k][1],p) for k,p in zip(SRC,pc))+" | avg %.1f"%(sum(pc)/5)
inr=lambda i:i in rest; ino=lambda i:i not in rest
T={"4B base":("wait_base_rollouts.jsonl",["run-force-base/rollouts.jsonl"],"wait_base_rollouts.jsonl",["run-forceeval-base4-orig/rollouts.jsonl"]),
 "4B sft":("run-rest-sft58/rollouts.jsonl",["run-forceeval-sft58-rest/rollouts.jsonl"],"data/force/dl_sft58.jsonl",["run-forceeval-sft58-orig/rollouts.jsonl"]),
 "4B opsd":("run-rest-sol58/rollouts.jsonl",["run-force-sol58/rollouts.jsonl"],"data/force/dl_sol58.jsonl",["run-forceeval-sol58-orig/rollouts.jsonl"]),
 "4B mincpsd":("run-rest-same-r1/rollouts.jsonl",["run-force-same-r1/rollouts.jsonl"],"run-var-eval-same-r1/rollouts.jsonl",["run-forceeval-same-r1/rollouts.jsonl"]),
 "8B base":("run-rest-qwen8-r0/rollouts.jsonl",[],"run-var-eval-qwen8-r0/rollouts.jsonl",["run-forceeval-qwen8-r0/rollouts.jsonl"]),
 "8B sft":("run-rest-qwen8-sft58/rollouts.jsonl",[],"run-var-eval-qwen8-sft58/rollouts.jsonl",[]),
 "8B mincpsd":("run-rest-qwen8-r1/rollouts.jsonl",[],"run-var-eval-qwen8-r1/rollouts.jsonl",["run-forceeval-qwen8-r1/rollouts.jsonl"])}
for t,(a,fa,b,fb) in T.items():
    print(t,"REST",score(a,fa,inr)); print(t,"ORIG",score(b,fb,ino))
