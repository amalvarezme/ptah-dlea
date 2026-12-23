"""Checks after the review of r12 (L57): coupling against an equal correction with the same totals, what the older piece follows, reports against the inputs with no forecaster, and SARIMA with years resampled.

PYTHONPATH=../../../src python after_review.py     Prints; exploratory."""
import numpy as np, common as cm, pieces_read as pr, hybrid as hy, explain as ex, score as sc
d,q=cm.load(),pr.load(); idx=q.pop('idx'); co,yr=d['country'][idx],d['end'][idx]//4
f=lambda r:"%.3f e[%.3f,%.3f] b[%.3f,%.3f]"%(r['value'],*r['economies'],*r['both'])
c=pr.couplings(q)
# B3: same totals, equal correction against proportional coupling
for m,reads in (('trees',{'path':q['trees_path']}),('timexer',{'path':q['timexer_path'],'lrp':q['timexer_lrp'],'mean of both':(q['timexer_path']+q['timexer_lrp'])/2})):
    ref=q[m+'_owen']; tot=ref.sum(2); S=np.abs(ref).mean()
    for n,a in reads.items():
        eq=a+(tot-a.sum(2))[:,:,None]/3; cp=c['timexer']['shapley with both'] if n=='mean of both' else pr.placed(tot,a)
        er=lambda v:np.abs(v-ref).mean((1,2,3))/S
        z=er(cp)-er(eq); print('B3',m,n,'raw %.3f equal %.3f coupled %.3f'%tuple(er(v).mean() for v in (a,eq,cp)),'coupled-equal',f(hy.interval(lambda w:(w@z)/w.sum(),co,yr)))
# B4: what the older piece follows
x=d['x'][idx][:,:,[cm.CHANNELS.index(g[0]) for g in cm.GROUPS.values()]]
ly,old=x[:,7]-x[:,3],x[:,3]-x[:,0]; rf=(q['trees_owen']+q['timexer_owen'])/2
for j,v in enumerate(cm.GROUPS):
    ok=~np.isnan(ly[:,j]+old[:,j]); Z=np.column_stack([ly[ok,j],old[ok,j]]); Z=(Z-Z.mean(0))/Z.std(0); y=rf[ok,j,2,3]
    print('B4',v,'corr older piece with last-year change %.2f, earlier change %.2f'%tuple(np.corrcoef(Z[:,k],y)[0,1] for k in (0,1)),'joint slopes',np.linalg.lstsq(np.c_[Z,np.ones(len(Z))],y,rcond=None)[0][:2].round(3))
# B1: the sum of standardised changes, no forecaster
e=ex.load(('trees','timexer')); m=np.isin(e['idx'],idx); e={k:v[m] for k,v in e.items()}
ch=x[:,7]-x[:,3]; nomodel=np.nan_to_num(ch/np.nanstd(ch,0))*np.array([1,1,1,-1,-1,1])
part=((c['trees']['shapley with path']+c['timexer']['shapley with both'])/2)[:,:,1,3]
R=[ex.with_reports(e,e['phi'][...,3],n,r)[:2] for n,r in (('recent','both'),('historical','claude-opus-5-6'))]
early=[(i,pr.by_september([f"{a}-{b}" for a,b in zip(e['country'][i],e['year'][i])],s,n)) for (i,s),n in zip(R,('recent','historical'))]
def corr(w,x,b): x,b=x-w@x/w.sum(),b-w@b/w.sum(); return (w@(x*b))/np.sqrt((w@x**2)*(w@b**2))
for t,rows in (('all',R),('to Sept',early)):
    k,said=(np.concatenate(z) for z in zip(*rows)); y=e['year'][k]
    for n,js in (('six',range(6)),('no total',range(1,6))):
        js=list(js); P=[]
        for phi in (part,nomodel):
            eff={a:ex.effects(e,phi,a) for a in np.unique(y)}; doc=np.array([ex.eb.report_vector(s,eff[a]) for s,a in zip(said,y)])
            P.append((ex.within(phi[k][:,js].sum(1),y),ex.within(doc[:,js].sum(1),y)))
        I=lambda g:f(hy.interval(g,co[k],y)); print('B1',t,n,'part',I(lambda w:corr(w,*P[0])),'| no model',I(lambda w:corr(w,*P[1])),'| diff',I(lambda w:corr(w,*P[0])-corr(w,*P[1])))
# B5
p=sc.predictions(cm.CACHE/'multi-output'); two=(p['trees/x']+p['timexer/x'])/2
for ys in (cm.DEV,cm.TEST):
    m=np.isin(d['end']//4,[*ys]); z=(np.abs(two-d['y'])-np.abs(p['sarima']-d['y']))[m]; ok=np.isfinite(z).all(1); z=z[ok].mean(1)
    print('B5',list(ys)[0],f(hy.interval(lambda w:(w@z)/w.sum(),d['country'][m][ok],d['end'][m][ok]//4)))
