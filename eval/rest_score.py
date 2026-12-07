import json,sys,collections
for d in sys.argv[1:]:
    rows=[json.loads(l) for l in open(d+'/rollouts.jsonl')]
    if d==sys.argv[1]: print('keys',sorted(rows[0].keys()))
    idk=[k for k in ('id','pid','problem_id','qid') if k in rows[0]][0]
    by=collections.defaultdict(list); byu=collections.defaultdict(list)
    for r in rows:
        by[r[idk]].append(bool(r.get('match_gold'))); byu[r[idk]].append(bool(r.get('match_gold_unforced',r.get('match_gold'))))
    f=sum(1 for r in rows if r.get('forced'))
    src=collections.defaultdict(lambda:[0,0,0])
    for r in rows:
        s=str(r[idk]).split(':')[0] if ':' in str(r[idk]) else r.get('source','?')
        src[s][0]+=bool(r.get('match_gold_unforced',r.get('match_gold'))); src[s][1]+=bool(r.get('match_gold')); src[s][2]+=1
    print(d,len(rows),'probs',len(by),'forced',f,'| unforced',sum(map(sum,byu.values())),'pass',sum(any(v) for v in byu.values()),'| forced',sum(map(sum,by.values())),'pass',sum(any(v) for v in by.values()))
    print('   ',dict(src))
