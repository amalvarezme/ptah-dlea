"""Checks of the confirmed precedents added after reading structures.json (task log, L227 and L228); writes structures_checks.json."""
import numpy as np, common as cm, inputs as ip, gate as g, structures as st, uncertainty as un, json
d,z,p=ip.data("D"),np.load(st.STORE/"structures.npz"),g.panel(); rows=np.flatnonzero(p["keep"]); at=g.cells(p,un.sister())
co=p["country"]; due=p["end"][:,None]+np.arange(1,5); year=(p["end"]+1)//4; y1=p["y"]/p["s"][:,None]
L={k:z[k][rows] for k in ("trees","transformer","plain")}; sc={y:z[f"scale {y}"] for y in st.YEARS}
def gap(i,j): return np.abs(d["y"][j]/sc[year[i]][d["country"][j]][:,None]-y1[i])  # [n,4]
def comp(on,rule):
    out=np.full(y1.shape,np.nan)
    for i in np.flatnonzero(on.any(1)):
        a,b=rule(i)
        if len(a) and len(b): out[i]=gap(i,a).mean(0)-gap(i,b).mean(0)
    i,h=np.nonzero(on); v=out[i,h]; ok=np.isfinite(v)
    r=g.boot(lambda w:(w@v[ok])/w.sum(),co[i][ok],due[i,h][ok]); return round(r["value"],3),np.round(r["both"],3).tolist(),int(ok.sum())
I=lambda a,b:np.array([t for t in a if t in set(b)],int); D=lambda a,b:np.array([t for t in a if t not in set(b)],int)
T=lambda i:L["trees"][i]; N=lambda i:L["transformer"][i]; P=lambda i:L["plain"][i]; U=lambda i:np.concatenate([D(T(i),N(i)),D(N(i),T(i))])
oth=lambda i,a:a[d["country"][a]!=co[i]]
R={"as the rule":lambda i:(I(T(i),N(i)),U(i)),
"no precedents of the same economy":lambda i:(oth(i,I(T(i),N(i))),oth(i,U(i))),
"against the first ones of the trees":lambda i:(c:=I(T(i),N(i)),T(i)[:len(c)]),
"against the first ones of the plain distance":lambda i:(c:=I(T(i),N(i)),P(i)[:len(c)]),
"against those confirmed by trees and plain distance":lambda i:(I(T(i),N(i)),I(T(i),P(i))),
"confirmed by trees and plain, less the others of the two":lambda i:(I(T(i),P(i)),np.concatenate([D(T(i),P(i)),D(P(i),T(i))])),
"among those shared with the plain distance, confirmed less not":lambda i:(I(I(T(i),P(i)),N(i)),D(I(T(i),P(i)),N(i))),
"among those not shared with it":lambda i:(I(D(T(i),P(i)),N(i)),D(D(T(i),P(i)),N(i)))}
out={}
for name in ("choice","held out"):
    on=at[name]; r=np.flatnonzero(on.any(1)); c=[len(I(T(i),N(i))) for i in r]
    print(name,"cases",len(r),"with at least one",round(np.mean(np.array(c)>0),3),"with one of another economy",round(np.mean([len(oth(i,I(T(i),N(i))))>0 for i in r]),3),"share confirmed with origin since 2008",round(np.mean(np.concatenate([d["end"][I(T(i),N(i))]//4>=2008 for i in r])),3))
    out[name]={}
    for k,f in R.items(): out[name][k]=comp(on,f); print("  ",k,*out[name][k])
json.dump(out,open(st.Path(st.__file__).parent/"structures_checks.json","w"),indent=1)
q=lambda e:f"{e//4}Q{e%4+1}"
for c,e in (("DEU",4*2024+2),("CYP",4*2024+2),("PER",4*2024+2),("ESP",0)):
    k=[i for i in range(len(co)) if d["names"][co[i]]==c and p["end"][i]==e]
    for i in k:
        for j in I(T(i),N(i)): print(c,q(e),"like",d["names"][d["country"][j]],q(d["end"][j]),"rate",d["x"][j,-1,0],"then",np.round(d["y"][j],2))
        print("   now",d["x"][rows[i],-1,0],"forecast",np.round(p["f"][i,:2].mean(0),2),"seen",np.round(p["y"][i],2))
