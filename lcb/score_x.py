import json,sys
exec(open("score8.py").read().split("q,nf=merged")[0])
for t in sys.argv[1:]:
    m,nf=merged(t); pp,_=p4(m,v6)
    raw=load("run-"+t); rv=[r for k,r in raw.items() if k[0] in v6]
    print(t,"forced rows",nf,"| all-fail",sum(pp[i] for i in fail),len(fail),"rest",sum(pp[i] for i in rest),len(rest),"all",sum(pp[i] for i in v6),"| rollouts",sum(m.values()),len(m),"| mean tokens",round(sum(r.get("tokens",0) for r in rv)/max(1,len(rv))))
