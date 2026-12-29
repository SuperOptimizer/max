"""edges.py draw ID OUT: WITNESS1447 12: stretches of 45.5 cm of both sides without centimetres, mixed by lot: OUT/pNN.png (200 um a pixel), key strips/ID/edges/key.json
edges.py read ID: strips/ID/edges/marks.txt (NUMBER: left edges in pixels, or none) against the rule"""
import sys,os,json,secrets,numpy as np; from PIL import Image
W,N=sys.argv[1:3]; D=f"strips/{N}/edges/"; pc=1/(18*9.362e-4); LEN=45.5
if W=="draw":
    os.makedirs(D,exist_ok=True); os.makedirs(sys.argv[3],exist_ok=True); a=30+secrets.randbelow(100)/10; P=[dict(side=s,a=round(a+LEN*i,1)) for i in range(11) for s in ("core","outer")]
    for i in range(len(P)-1,0,-1): j=secrets.randbelow(i+1); P[i],P[j]=P[j],P[i]
    for n,p in enumerate(P):
        p["n"]=n+1; Z=np.load(f"strips/{N}/whole-{p['side']}.jpg.npz"); S,C=Z["S"],Z["C"]; x0,x1=round(p["a"]*pc),round((p["a"]+LEN)*pc); c=C[:,x0:x1]; v=S[:,x0:x1]/np.maximum(c,1); g=np.where(c>81,255*(1-np.clip((v-.1)/.8,0,1)),200).astype("u1")
        if p["side"]=="core": g=g[:,::-1]
        I=Image.fromarray(np.ascontiguousarray(g)); I=I.resize((2275,round(I.height*2275/I.width)),Image.LANCZOS); I.save(f"{sys.argv[3]}/p{n+1:02d}.png")
    json.dump(P,open(D+"key.json","w"),indent=1); print(len(P),"pictures",I.size)
else:
    P={p["n"]:p for p in json.load(open(D+"key.json"))}; M={int(l.split(":")[0]):[float(v) for v in l.split(":")[1].replace(","," ").split() if v!="none" and float(v)>(0 if "--all" in sys.argv else 40) or v=="0" and "--all" in sys.argv] for l in open(D+"marks.txt") if ":" in l}; rng=np.random.default_rng(1)
    def best(G):   # G: marks a picture in cm; steps between neighbours; the step P (5 to 12 cm) that most of them, or halves of them, lie within a tenth of
        d=np.concatenate([np.diff(sorted(g)) for g in G if len(g)>1] or [np.zeros(0)]); q=np.arange(5,12.01,.05); h=((np.abs(d[:,None]-q)<=.1*q)|(np.abs(d[:,None]-2*q)<=.1*q)); m=h.sum(0); i=np.flatnonzero(m==m.max()); return m.max(),len(d),q[i].mean(),d
    def lot(n):   # n marks at random on a stretch, no two nearer than 4 cm
        s=np.sort(rng.random(n)*(LEN-4*(n-1))); return s+4*np.arange(n)
    for side in ("core","outer"):
        G=[np.array(M.get(n,[]))/2275*LEN for n,p in P.items() if p["side"]==side]; G=[g for g in G if len(g)]
        if sum(len(g)>1 for g in G)==0: print(side,"no steps",sum(map(len,G)),"marks"); continue
        m,n,p,d=best(G); c=sorted(best([lot(min(len(g),11)) for g in G])[0] for _ in range(1000)); print(side,sum(map(len,G)),"marks,",n,"steps, best step %.2f cm holds %d of %d (%.2f); by chance median %d, 95 of 100 at most %d, highest %d"%(p,m,n,m/n,c[500],c[950],c[-1]),"| steps",np.round(d,1).tolist())
        L=[(p["a"]+LEN-np.array(M[n])/2275*LEN if side=="core" else p["a"]+np.array(M[n])/2275*LEN) for n,p in P.items() if p["side"]==side and M.get(n)]
        t=np.load(f"strips/{N}/geo/turns.npy"); w=np.maximum.accumulate(np.nan_to_num(t,nan=-1)); a=np.arange(len(w)); CM=8e-4*json.load(open(f"new/{N}/d/strip.json"))["um"]; f=lambda x:(np.interp(np.interp(x/CM,a,w)+.5,w,a)-np.interp(np.interp(x/CM,a,w)-.5,w,a))*CM
        S=[(abs(u-v),f((u+v)/2)) for l in L for u,v in zip(np.sort(l)[:-1],np.sort(l)[1:])]; print("   steps within a tenth of the turn's length there: %d of %d; r of step and turn %.2f"%(sum(abs(x-y)<=.1*y for x,y in S),len(S),np.corrcoef(np.array(S).T)[0,1] if len(S)>2 else 0)); print("   left edges, cm from the core:",np.round(np.sort(np.concatenate(L)),1).tolist())
