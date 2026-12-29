"""agree.py IN.lst OUT.lst DIR [LO .30] [HI .56]: crops (their lines) with the readers' marks only where the three of them agree: of each label volume the chunks that these crops can reach are copied into DIR/BOX.zarr, a face voxel whose mean is HI or more stays as ink, one under LO as blank, what lies between becomes 0 (not known); 0 and 2 stay. The volumes are stretched (softmap.py: .276 to .760 on the strips, .26 to .71 before them), LO and HI count before that. The volumes hold the three readers' mean alone: counted on trained columns of 0211 and 1447, where it is .56 or more all three say .45 or more in .76 and .73 of the ground and none under .35 in .97 and .94 (at .60: .88 and .85, but a fifth of the agreed ink is lost); under .30 all three say under .35 in .94 and .95. A crop with too little left (MIN cells of its own labelled face, .3 of what it had) is passed over. Prints what stays"""
import sys,os,json,shutil,numpy as np
from concurrent.futures import ProcessPoolExecutor
from numcodecs import get_codec
KEEP=float(os.environ.get("MINKEEP",".3"))
def one(a):
    v,Q,D,LO,HI=a; a0,a1=(.276,.76) if "/arm/" in v else (.26,.71); LO,HI=(1+254*(x-a0)/(a1-a0) for x in (LO,HI)); j=json.load(open(v+"/.zarray")); C=get_codec(j["compressor"]); c=np.array(j["chunks"]); sep=j.get("dimension_separator","."); o=f"{D}/{os.path.basename(v)}"; os.makedirs(o,exist_ok=True); T={}; R=[]
    for f in (".zarray",".zattrs"): os.path.exists(f"{v}/{f}") and shutil.copy(f"{v}/{f}",f"{o}/{f}")
    for l in Q:
        t=l.split(); A=np.array(t[8:20],float).reshape(3,4); p=np.array(t[:3],float); k=float(t[3]); E=np.array([[(i>>b)&1 for b in (2,1,0)] for i in range(8)])*k+p; E=E@A[:,:3].T+A[:,3]; lo=np.maximum(np.floor(E.min(0)-3),0).astype(int); hi=np.minimum(np.ceil(E.max(0)+4),j["shape"]).astype(int); was=now=ink=0
        for z in np.ndindex(*(((hi-1)//c)-(lo//c)+1)):
            q=tuple((lo//c+z).tolist())
            if q not in T:
                f=v+"/"+sep.join(map(str,q))
                if not os.path.exists(f): T[q]=None; continue
                x=np.frombuffer(C.decode(open(f,"rb").read()),np.uint8).reshape(c); y=np.where((x>LO)&(x<HI)&(x!=2),0,x).astype(np.uint8); T[q]=((x>0)&(x!=2),(y>0)&(y!=2),y>=HI); g=o+"/"+sep.join(map(str,q)); os.makedirs(os.path.dirname(g),exist_ok=True); open(g,"wb").write(C.encode(np.ascontiguousarray(y)))
            if T[q] is None: continue
            s=tuple(slice(int(max(a-u*w,0)),int(min(b-u*w,w))) for a,b,u,w in zip(lo,hi,q,c)); was+=int(T[q][0][s].sum()); now+=int(T[q][1][s].sum()); ink+=int(T[q][2][s].sum())
        R.append((l,was,now,ink))
    return [(l.replace(v,o),*w) for l,*w in R]
if __name__=="__main__":
    src,out,D=sys.argv[1:4]; LO,HI=map(float,(sys.argv[4:]+[".30",".56"][len(sys.argv)-4:])[:2]); G={}; L=[l.rstrip("\n") for l in open(src)]
    for l in L: G.setdefault(l.split()[7],[]).append(l)
    with ProcessPoolExecutor(8) as e: R=[r for q in e.map(one,[(v,q,D,LO,HI) for v,q in G.items()]) for r in q]
    k=[r for r in R if r[2]>=KEEP*max(r[1],1)]; open(out,"w").writelines(r[0]+"\n" for r in k)
    for nm,S in (("the strips",[r for r in k if D+"/PHerc" in r[0]]),("all",k)): w,n,i=(sum(r[j] for r in S) for j in (1,2,3)); print(f"AGREE {nm}: {len(S)} crops of {len(L)} asked, face voxels left {n/max(w,1):.2f}, ink {i/max(n,1):.3f} of them")
