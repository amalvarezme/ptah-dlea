import json,re,numpy as np
from FG_TPL_Benchmark import evidence_rag as er
P=json.load(open('../../.papersmith/cache/oe1-r05/evidence-rag/packets.json')); A={r['id']:r['answer'] for r in map(json.loads,open('FG-TPL/Benchmarks/evidence-rag-historical/claude-opus-5-6.jsonl'))}
ok={c['id']:er.checked(c,A[c['id']]) for c in P}; phi=np.array([c['shap'] for c in P]); ch=np.array([c['change'] for c in P],float); co=np.array([c['country'] for c in P]); g=np.array([c['group'] for c in P]); y=np.array([c['end']//4 for c in P])
said=np.array([[ok[c['id']]['said'][v] for v in er.VARIABLES] for c in P])
for tol in (.1,.2,.3,.5):
    er.TOL=tol; o,t=er.backed(phi,ch,said,y,co); d=o-t; print('tol',tol,round(o.mean(),3),round(t.mean(),3),'gain',round(d.mean(),3),np.round(er.boot(d,co,1000),3))
er.TOL=.3; o,t=er.backed(phi,ch,said,y,co); d=o-t
print('leave one economy out',min((round(d[co!=c].mean(),3),c) for c in set(co)),max((round(d[co!=c].mean(),3),c) for c in set(co)))
u=np.ones_like(phi); o2,t2=er.backed(u,ch,said,y,co); print('equal weights own/others',o2.mean().round(3),t2.mean().round(3))
conf=np.array([[er.verdict(a,b)=='confirmed' for a,b in zip(s,c)] for s,c in zip(said,ch)]); w=abs(phi)/abs(phi).sum(1,keepdims=True); rng=np.random.default_rng(0)
nul=[(w[rng.permutation(len(w))]*conf).sum(1).mean() for _ in range(2000)]; print('SHAP weights vs weights of another case',round((w*conf).sum(1).mean(),4),round(np.mean(nul),4),'p',(1+sum(np.array(nul)>=(w*conf).sum(1).mean()))/2001)
p=er.profiles(phi,co); G=dict(zip(co,g)); e=p[[G[c]=='Europe' for c in p.index]]; l=p[[G[c]!='Europe' for c in p.index]]; print('Europe - rest',(e.mean()-l.mean()).round(3).to_dict())
la={c:('LA' if 'Eur' not in G[c] and 'Balk' not in G[c] else G[c]) for c in p.index}
q=p[[la[c]!='Balkans' for c in p.index]]; print('Europe vs Latin America only',er.group_test(q,la)); print('without long-term',er.group_test(p.drop(columns='long_term'),G))
miss=np.isnan(ch).mean(0); print('missing change',miss.round(2))
print('packets with projected words',np.mean([bool(re.search(r'project|forecast|proyec',c['text'],re.I)) for c in P]).round(2),'EC docs',len({m for c in P for m in re.findall(r'\n?\[([^\]\n]+)\]\n',c['text']) if 'forecast' in m.lower() or m.lower().startswith('ec')}))
from collections import Counter; print(Counter(re.split(r'[-_ :]',m)[0] for c in P for m in set(re.findall(r'\[([^\]\n]+)\]\n',c['text']))).most_common(12))
print('offered next',sum(A[c['id']]['projection']['next_year'] is not None for c in P),'by group',Counter(c['group'] for c in P if ok[c['id']]['projection'] is not None))
