"""cover.py OUT.tsv LIST..: crops of 512^3 voxels of 2.4 um that cover all labelled face there is, laid straight on the label volumes that the lists name (not on windows): each volume is read once, its known face cells and its ink (target .5 or more) counted by blocks of 16; then cubes of 1.23 mm are taken
that do not overlap, the most face first, until the best one left has under MIN cells of 9.6 um. For every scan a label is used on, a cube's middle goes through the matrix of the nearest window of the lists. Paris 4's map windows are cut into their eighths.
-> pieces.py's lines (kind, set, known, ink, the block's line). BOXES: the held-out boxes, near.py's rule: a cube within 2.5 mm of one is left out. FAR: a list whose places stay free by 2.5 mm (for the score), on any label of that scan. Reserved ends as in big.py. COUNTS: a folder that keeps the counts; a volume whose .txt is newer is counted again. Whether chunks are on disk is not asked"""
import sys,os,json,re,collections,time,numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import get_codec
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+"/../ph2",H+"/.."]
from pieces import kind
from reserved import table
TAB=table(H+"/../../data/reserved.tsv"); CO=os.environ.get("COUNTS","/root/ph2/counts"); MIN=int(os.environ.get("MIN","8000")); FAR=os.environ.get("FAR",""); BL=16; import near; NB=near.boxes(os.environ["BOXES"])   # (no default: a cover without the held-out boxes must not come about by itself)
def count(v):
    f=f"{CO}/{re.sub('[^A-Za-z0-9.-]','_',v.strip('/'))}.npz"
    if os.path.exists(f) and not (os.path.exists(v+".txt") and os.path.getmtime(v+".txt")>os.path.getmtime(f)): return f
    m=json.load(open(v+"/.zarray")); C=get_codec(m["compressor"]) if m["compressor"] else None; sep=m.get("dimension_separator","."); n=m["chunks"][0]; P=[]; K=[]; I=[]
    for d,_,F in os.walk(v):
        for x in F:
            if not x[0].isdigit(): continue
            try: b=open(d+"/"+x,"rb").read()
            except FileNotFoundError: continue
            a=np.frombuffer(C.decode(b) if C else b,np.uint8).reshape(n,n,n); c=[int(i) for i in os.path.relpath(d+"/"+x,v).replace("/",".").split(".")]; q=n//BL; s=lambda u: u.reshape(q,BL,q,BL,q,BL).sum((1,3,5),dtype=np.int32)
            k=s((a>0)&(a!=2)); i=s(a>=128); w=np.argwhere(k); P.append(w+np.array(c)*q); K.append(k[tuple(w.T)]); I.append(i[tuple(w.T)])
    np.savez(f+".t.npz",p=np.concatenate(P) if P else np.zeros((0,3),int),k=np.concatenate(K) if K else np.zeros(0,int),i=np.concatenate(I) if I else np.zeros(0,int)); os.replace(f+".t.npz",f); return f
def cubes(j):   # v's cubes: their middles (label voxels), known and ink cells of 9.6 um
    from scipy.ndimage import uniform_filter,maximum_filter
    v,lum=j; z=np.load(count(v)); p,k,i=z["p"],z["k"].astype(np.float64)*(lum/9.6)**3,z["i"].astype(np.float64)*(lum/9.6)**3; W=max(2,int(round(1228.8/(BL*lum)))); out=[]
    if len(p)==0: return v,out,0.
    lab=collections.defaultdict(list); key=p//256   # (in parts of 256 blocks, so that a large volume fits; cubes at the parts' seams may be cut in two)
    for a,q in enumerate(map(tuple,key)): lab[q].append(a)
    for q,a in lab.items():
        a=np.array(a); lo=p[a].min(0); sh=p[a].max(0)-lo+1+2*W; G=np.zeros(sh,np.float32); J=np.zeros(sh,np.float32); u=tuple((p[a]-lo+W).T); G[u]=k[a]; J[u]=i[a]
        for r in range(12):
            S=uniform_filter(G,W,mode="constant")*W**3; T=S+np.random.default_rng(r).random(S.shape,np.float32)*.5; c=np.argwhere((S>=MIN)&(T==maximum_filter(T,2*W-1,mode="constant")))
            if len(c)==0: break
            for x in c:   # (uniform_filter's window of W: from x - W // 2)
                s=tuple(slice(max(0,y-W//2),y-W//2+W) for y in x); out.append((*((x-W//2+W/2+lo-W)*BL),float(G[s].sum()),float(J[s].sum()))); G[s]=0; J[s]=0
    return v,out,float(k.sum())
def main():
    out=sys.argv[1]; os.makedirs(CO,exist_ok=True); R=collections.defaultdict(dict); maps=[]; t0=time.time()
    for l in dict.fromkeys(l.strip() for f in sys.argv[2:] for l in open(f)):
        t=l.split()
        if len(t)==8: maps.append(t)
        if len(t)!=20: continue
        A=np.array(t[8:],float).reshape(3,4); c=A[:,:3]@(np.array(t[:3],float)+float(t[3])/2)+A[:,3]; R[t[7]].setdefault((t[4],t[6]),[]).append((c,t[8:]))
    U={v:float(next(iter(d))[1])/abs(np.linalg.det(np.array(next(iter(d.values()))[0][1],float).reshape(3,4)[:,:3]))**(1/3) for v,d in R.items()}; far=collections.defaultdict(list); SH={}; n=collections.Counter(); cm=collections.Counter(); tot=collections.Counter(); bar=0
    for l in (open(FAR) if FAR else ()): t=l.split(); far[t[4]].append((np.array(t[:3],float)+float(t[3])/2)*float(t[6]))
    print(len(R),"label volumes,",len(maps),"map windows",flush=True)
    with ProcessPoolExecutor(int(os.environ.get("JOBS","10"))) as P,open(out+".t","w") as f:
        for v,C,all_ in P.map(cubes,sorted(U.items())):
            k=kind(next(iter(R[v].items()))[0][0].split()*0+["0"]*7+[v]+["0"]*12)
            for (ct,um),W in R[v].items():
                if ct not in SH: j=ct+("/.zarray" if os.path.exists(ct+"/.zarray") else "/zarr.json"); SH[ct]=json.load(open(j))["shape"] if os.path.exists(j) else None
                u=float(um); side=int(np.ceil(1228.8/u*np.exp(.06)+23)//16*16)+64; ce=np.array([x[0] for x in W]); m=re.search(r"20\d{12}",ct); b=None if m is None or re.search(r"/frag/frag[1-4]/",ct) else TAB[m[0]][1]; b=None if b is None else b/2**int(ct.split("/")[-1]); tot[k,v]+=all_
                for x in C:
                    g=int(((ce-x[:3])**2).sum(1).argmin()); A=np.array(W[g][1],float).reshape(3,4); q=np.linalg.solve(A[:,:3],np.array(x[:3])-A[:,3]); o=np.round(q-side/2).astype(int)//2*2; o=np.maximum(o,32); far_=far.get(ct)
                    if far_ and (np.abs(np.array(far_)-(o+side/2)*u).max(1)<2500+1230).any(): n[k,"beside the score's places"]+=1; continue
                    if b is not None and ((int(o[0])+side+31)//128+1)*128>b: n[k,"at a reserved end"]+=1; continue
                    if SH[ct] is not None and any(o[a]+side+32>SH[ct][a] for a in range(3)): n[k,"over the scan's edge"]+=1; continue
                    m="%d %d %d %d %s - %s %s %s"%(*o,side,ct,um,v," ".join(W[g][1]))
                    if near.near(m,NB): n[k,"near a held-out box"]+=1; continue
                    f.write("\t".join(map(str,(k,os.path.basename(v),int(x[3]),int(x[4]),m)))+"\n"); n[k,"pieces"]+=1; cm[k]+=x[3]
        for t in maps:
            o=np.array(t[:3],int); d=int(t[3]); s=int(np.ceil(512*np.exp(.06)+23)//16*16)+64
            for i in range(8):
                m=" ".join([*map(str,o+np.array([(i>>2)&1,(i>>1)&1,i&1])*(d-s)),str(s),*t[4:]])
                if near.near(m,NB): n["map","near a held-out box"]+=1; continue
                f.write("\t".join(("map","p4map","0","0",m))+"\n"); n["map","pieces"]+=1
    os.replace(out+".t",out); print(dict(n)); print("known cells of 9.6 um in the pieces, by kind (label and scan pairs):",{k:"%.0f M of %.0f"%(cm[k]/1e6,sum(b for (a,_),b in tot.items() if a==k)/1e6) for k in cm},"; %.0f s"%(time.time()-t0)); print("COVERDONE")
if __name__=="__main__": main()
