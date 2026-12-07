import json,glob,os,collections
def load(d):
    f=d+'/graded.jsonl'
    return {(r['id'],r['sample']):r for r in map(json.loads,open(f))} if os.path.isfile(f) else {}
def merged(t):
    m={k:r['verdict']=='pass' for k,r in load('run-'+t).items()}; f=load('run-'+t+'-forced')
    for k,r in f.items(): m[k]=m.get(k,False) or r['verdict']=='pass'
    return m,len(f)
def p4(m,ids):
    pp=collections.defaultdict(bool); c=collections.Counter()
    for (i,s),p in m.items():
        if i in ids: pp[i]|=p; c[i]+=p
    return pp,c
v6={json.loads(l)['id'] for l in open('data/v6.jsonl')}
b,_=merged('base4'); bp,_=p4(b,v6); fail={i for i in v6 if not bp[i]}; rest=v6-fail
q,nf=merged('q8-base'); qp,qc=p4(q,v6); f8={i for i in v6 if not qp[i]}
print('8B base forced rows',nf,'| v6 pass@4',sum(qp[i] for i in v6),'| on 4B all-fail',sum(qp[i] for i in fail),'on 4B rest',sum(qp[i] for i in rest),'| 8B all-fail',len(f8),'| rollouts',sum(p for k,p in q.items() if k[0] in v6))
raw=load('run-q8-base'); rv=[r for k,r in raw.items() if k[0] in v6]
print('  mean tokens',sum(r.get('tokens',0) for r in rv)/len(rv))
mix=[json.loads(l) for l in open('data/mix8.jsonl')]
others=[r['id'] for r in mix if r['id'] not in v6]
ap,ac=p4(q,set(others))
import re
var=[i for i in others if os.path.exists('data/var6/idea.jsonl') and i in {json.loads(l)['id'] for l in open('data/var6/idea.jsonl')}]
a1=[i for i in others if i not in var]
for name,ids in [('arm1 pool',a1),('arm2 variants',var)]:
    print(name,len(ids),'solved-count hist',sorted(collections.Counter(ac[i] for i in ids).items()))
for t in ['q8-arm1-sft','q8-arm2-sft','q8-arm2-sol','q8-arm1-sol']:
    m,nf=merged(t); pp,_=p4(m,v6)
    print(t,'forced rows',nf,'| 4B-split all-fail',sum(pp[i] for i in fail),'rest',sum(pp[i] for i in rest),'all',sum(pp[i] for i in v6),'| on 8B all-fail',sum(pp[i] for i in f8),'of',len(f8),'8B rest',sum(pp[i] for i in v6-f8),'of',len(v6-f8),'| rollouts',sum(m.values()))
