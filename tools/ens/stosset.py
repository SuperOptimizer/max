"""stosset.py PARQUET BOXES OUT_DIR [SCROLL ..]: the team's scribble labels (scrollprize/datasets, stos/stos_ink_labels.parquet, MIT; sha256 cca25004..), hand-drawn lines and the regions their code grew from them, as label volumes on the 2.4 um scan's own grid (OUT/stos-SCROLL.zarr, zarr v2, chunks of 128^3)
Until now only the hand-drawn ones were taught, on the grids of 9 um (tools/scrib3d.py --kind hand). Here a line is a tube of radius 1 voxel, as stos itself was taught, a grown region its voxels as they are: 255 ink; 1 no ink (no_ink, verso, verso_fibre, air); a voxel that both claim is unknown (0)
Left out: every point within KEEP (3) mm of a box of BOXES (mix.boxes' form, those whose name is the scan's: w029, 46527, Paris 4's held-out boxes, 0139's) and all that lies over the scan's bar (BARS: reserved.tsv,judge-thirds.tsv, the lower one). The boxes are written once more under the new sets' names (OUT/stos.boxes), so that the trainer keeps its windows clear of them
Prints what each scroll holds, and writes OUT/pieces.tsv: a line a cube of 1024 voxels of 2.4 um that holds labels: scroll, z y x of the cube's middle, voxels ink and blank"""
import sys,os,json,collections,numpy as np,pyarrow.parquet as pq
from numcodecs import Zstd
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import passes
SCAN={"PHerc1667":("20251217075048",2.399,(37076,15232,15232)),"PHerc0139":("20260102150214",2.399,None),"PHercParis4":("20260411134726",2.4,None),"PHerc0814":("20260309142202",2.399,None),"PHerc0009B":("20250820154339",2.401,None),"PHerc0500P2":("20250526151718",2.215,None)}
K=np.array([(a,b,c) for a in (-1,0,1) for b in (-1,0,1) for c in (-1,0,1) if a*a+b*b+c*c<=1]); B=128
def main(f,boxes,out,*only):
    KEEP=float(os.environ.get("KEEP","3"))*1000; S=json.load(open(os.environ["SHAPES"])); BZ=passes.bars(os.environ["BARS"].split(",")); X=collections.defaultdict(list); T=collections.defaultdict(dict); N=collections.Counter(); C=collections.Counter(); os.makedirs(out,exist_ok=True); L=[]
    for l in open(boxes):
        t=l.split()
        for s,(d,um,_) in SCAN.items():
            if len(t)==8 and t[7].startswith(d) and abs(float(t[6])-um)<.05: X[s].append([float(v) for v in t[:6]]); L.append(" ".join(t[:7])+f" stos-{s}.zarr\n")
    open(out+"/stos.boxes","w",newline="\n").writelines(L); print("boxes:",{s:len(v) for s,v in X.items()},"bars:",{s:BZ.get(d) for s,(d,_,_) in SCAN.items()})
    for b in pq.ParquetFile(f).iter_batches(128,columns=["scroll","label","grown","points_zyx"]):
        sc,lb,gr=(b[k].to_pylist() for k in ("scroll","label","grown")); p=b["points_zyx"]; o=p.offsets.to_numpy(); v=p.values.values.to_numpy(zero_copy_only=False).reshape(-1,3)
        for i,s in enumerate(sc):
            if only and s not in only: continue
            d,um,_=SCAN[s]; q=np.rint(v[o[i]:o[i+1]]).astype("i4"); q=q if gr[i] else (q[:,None]+K).reshape(-1,3); q=np.unique(q,axis=0); k=((q>=0)&(q<np.array(S[s]))).all(1); bar=BZ.get(d,0); k&=q[:,0]<bar; m=KEEP/um
            for x in X[s]:
                x=np.array(x)
                if ((q.min(0)>x[3:]+m)|(q.max(0)<x[:3]-m)).any(): continue
                k&=np.linalg.norm(np.maximum(np.maximum(x[:3]-q,q-x[3:]),0),axis=1)>m
            N[s,lb[i],gr[i],"rows"]+=1; N[s,lb[i],gr[i],"out"]+=int((~k).sum()); N[s,lb[i],gr[i],"in"]+=int(k.sum()); q=q[k]
            if not len(q): continue
            c=q//B; key=(c[:,0].astype("i8")*1000+c[:,1])*1000+c[:,2]; j=np.argsort(key,kind="stable"); q,key=q[j],key[j]; cut=np.flatnonzero(np.diff(key))+1; w=1 if lb[i]=="ink" else 2
            for r in np.split(q,cut):
                a=tuple(int(t) for t in r[0]//B); t=T[s].get(a)
                if t is None: t=T[s][a]=np.zeros((B,B,B),"u1")
                r=r%B; t[r[:,0],r[:,1],r[:,2]]|=w
    P=[]
    for s,D in T.items():
        z=f"{out}/stos-{s}.zarr"; os.makedirs(z); json.dump({"zarr_format":2,"shape":list(S[s]),"chunks":[B]*3,"dtype":"|u1","compressor":{"id":"zstd","level":3},"fill_value":0,"filters":None,"order":"C","dimension_separator":"."},open(z+"/.zarray","w")); H=collections.defaultdict(lambda: np.zeros(2,"i8")); tot=np.zeros(3,"i8"); g=1024*2.4/SCAN[s][1]
        for a,t in D.items():
            u=np.where(t==1,255,np.where(t==2,1,0)).astype("u1"); tot+=[(t==1).sum(),(t==2).sum(),(t==3).sum()]
            if u.any(): open(z+"/"+".".join(map(str,a)),"wb").write(Zstd(3).encode(u.tobytes())); H[tuple(int(x) for x in (np.array(a)*B+B/2)//g)]+=[(u==255).sum(),(u==1).sum()]
        for h,n in sorted(H.items()): P.append("%s\t%d\t%d\t%d\t%d\t%d\n"%(s,*((np.array(h)+.5)*g),*n))
        print(f"{s}: ink {tot[0]}, blank {tot[1]}, both (unknown) {tot[2]} voxels in {len(D)} chunks, {len(H)} cubes of 1024, {sum(n[0]>0 for n in H.values())} of them with ink;",", ".join(f"{l}{' grown' if g_ else ''}: {N[s,l,g_,'rows']} rows, {N[s,l,g_,'in']} in, {N[s,l,g_,'out']} left out" for l in ("ink","no_ink","verso","verso_fibre","air") for g_ in (False,True) if N[s,l,g_,"rows"]),flush=True)
    open(out+"/pieces.tsv","w",newline="\n").writelines(P)
if __name__=="__main__": main(*sys.argv[1:])
