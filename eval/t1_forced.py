import json,collections
J=lambda p:[json.loads(l) for l in open(p)]
rest={r["id"] for r in J("data/bench/rest109.jsonl")}
SRC=["aime24","aime25","aime26","hmmt_feb25","hmmt_nov25"]
def score(R,Fs,sel):
    F={}
    for p in Fs: F.update({r["id"]:r for r in J(p)})
    s={k:[0,0,0] for k in SRC}; hit=0
    for r in J(R):
        if r["id"].startswith("var:") or not sel(r["id"]): continue
        k=r["id"].split(":")[0]; u=bool(r["match_gold"]); f=F.get("%s@%d"%(r["id"],r["sample"])); hit+=f is not None
        s[k][0]+=u; s[k][1]+=u or bool(f and f["match_gold"]); s[k][2]+=1
    pc=[100*s[k][1]/s[k][2] for k in SRC]
    return "n=%d hit=%d unf=%d forced=%d | "%(sum(v[2] for v in s.values()),hit,sum(v[0] for v in s.values()),sum(v[1] for v in s.values()))+" ".join("%d/%d=%.2f"%(s[k][1],s[k][2],p) for k,p in zip(SRC,pc))+" | avg %.2f"%(sum(pc)/5)
inr=lambda i:i in rest; ino=lambda i:i not in rest
T={"base":("wait_base_rollouts.jsonl",["run-force-base/rollouts.jsonl"],"wait_base_rollouts.jsonl",["run-forceeval-base4-orig/rollouts.jsonl"]),
 "sft":("run-rest-sft58/rollouts.jsonl",["run-forceeval-sft58-rest/rollouts.jsonl"],"data/force/dl_sft58.jsonl",["run-forceeval-sft58-orig/rollouts.jsonl"]),
 "opsd":("run-rest-sol58/rollouts.jsonl",["run-force-sol58/rollouts.jsonl"],"data/force/dl_sol58.jsonl",["run-forceeval-sol58-orig/rollouts.jsonl"]),
 "mincpsd":("run-rest-same-r1/rollouts.jsonl",["run-force-same-r1/rollouts.jsonl"],"run-var-eval-same-r1/rollouts.jsonl",["run-forceeval-same-r1/rollouts.jsonl"])}
for t,(a,fa,b,fb) in T.items():
    print(t,"REST",score(a,fa,inr)); print(t,"ORIG",score(b,fb,ino))
