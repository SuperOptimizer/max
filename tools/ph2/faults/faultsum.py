"""faultsum.py: the short table: our two nets against the three teachers where all three are sure, and what the hand label says there; ranges by drawing the windows again (1000 times)"""
import glob,os,numpy as np,collections
G=np.random.default_rng(3); D=[]
for f in sorted(glob.glob("pts/*.npz")):
    if f.endswith(".t.npz"): continue
    z=np.load(f); s,w=os.path.basename(f)[:-4].rsplit(".",1); a=z["mm"].astype(float)**2; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); h=z["hand"]; r=dict(s=s,w=w)
    for n in ("n24","n96"):
        v=z[n]; r[n]=not np.isnan(v).all(); F=(v>=.5)&tb; M=(v<.2)&ti; S=lambda m:float(a[m].sum()); e=np.linspace(0,1,51)
        r[n+"x"]=np.array([S(tb),S(F),S(ti),S(M),S(F&(h==1)),S(F&(h==2)),S(M&(h==1)),S(M&(h==2)),S(tb&(h==1)),S(tb&(h==2)),S(ti&(h==1)),S(ti&(h==2)),S(ti&(v>=.5))]); r[n+"b"]=np.histogram(v[tb],e,weights=a[tb])[0]; r[n+"i"]=np.histogram(v[ti],e,weights=a[ti])[0]
    D.append(r)
def auc(b,i): return float((i*(np.cumsum(b)-b/2)).sum()/max(i.sum()*b.sum(),1e-9))
def rng(X,f): v=[f(X[G.integers(0,len(X),len(X))].sum(0)) for _ in range(1000)]; v=[x for x in v if x==x]; return "%.3f (%.3f to %.3f)"%(f(X.sum(0)),*np.percentile(v,(5,95)))
q=lambda a,b:a/b if b>0 else float("nan")
for n in ("n24","n96"):
    print(f"\n{n}: by lot (R): scan | windows | sure ground, blank and ink, mm2 | AUC | blank we call ink | ink we miss (<.2) | ink we find (>=.5)")
    for s in sorted({d["s"] for d in D})+["all"]:
        L=[d for d in D if d[n] and d["w"][0]=="R" and (s=="all" or d["s"]==s)]
        if not L: continue
        x=sum(d[n+"x"] for d in L); print(f"{s} | {len(L)} | {x[0]:.0f}, {x[2]:.0f} | {auc(sum(d[n+'b'] for d in L),sum(d[n+'i'] for d in L)):.3f} | {q(x[1],x[0]):.3f} | {q(x[3],x[2]):.3f} | {q(x[12],x[2]):.3f}")
    X=np.array([d[n+"x"] for d in D if d[n] and d["w"][0]=="R"]); print("   of our ink on sure ground, on ground all teachers call blank:",rng(X,lambda x:q(x[1],x[1]+x[12]))); print("   all, blank we call ink:",rng(X,lambda x:q(x[1],x[0])),"ink we miss:",rng(X,lambda x:q(x[3],x[2]))); o=np.sort(X[:,1])[::-1]; print("   the 5 %% of windows with most hold %.2f of it"%(o[:max(1,len(o)//20)].sum()/o.sum()))
    X=np.array([d[n+"x"] for d in D if d[n]]); K=X[:,4:12].sum(1)>0; X=X[K]; t=X.sum(0)
    print(f"   hand label, {K.sum()} windows: we say ink, all teachers blank: {t[4]+t[5]:.2f} mm2, hand blank",rng(X,lambda x:q(x[4],x[4]+x[5])),f"; all ground the teachers call blank: {t[8]+t[9]:.0f} mm2, hand blank",rng(X,lambda x:q(x[8],x[8]+x[9])))
    print(f"   we say blank, all teachers ink: {t[6]+t[7]:.2f} mm2, hand ink",rng(X,lambda x:q(x[7],x[6]+x[7])),f"; all ground the teachers call ink: {t[10]+t[11]:.0f} mm2, hand ink",rng(X,lambda x:q(x[11],x[10]+x[11])))
