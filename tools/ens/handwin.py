"""handwin.py PIECES.tsv OUT.lst [P 1024 [ROUNDS 3]]: windows of hand labels for a run over whole volumes (passes.py): cubes of P voxels of 2.4 um side by side, a grid with a place of its own for every scan and round, those that hold the middle of a piece of kind hand or p4 (cover.py's pieces, for crops of 512): every label about once a round. The matrix to the labels is that of the piece nearest to the cube's middle (some sets have one a place)
A 2.4 um scan is read at its level 2 (9.6 um): a window of it is a thousand chunks at its own voxels, 25 at level 2, and the scans that count have 8 to 9 um. FINE (.04): this share of Paris 4's windows stays at 2.4 um. A round after the other; within it the papyri dealt together evenly, none over CAP (.2) of it. BARS: reserved.tsv,judge-thirds.tsv
KINDS (hand,p4), ONLY and LEAVE (patterns on the label set's name): other pieces, such as the readers' mean on the ATLAS patches (KINDS=mean ONLY=^atlas-)"""
import sys,os,re,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np #,numpy as np
F,O=sys.argv[1:3]; P,ROUNDS=(int(x) for x in (sys.argv[3:]+["1024","3"][len(sys.argv)-3:])); FINE=float(os.environ.get("FINE",".04")); CAP=float(os.environ.get("CAP",".2")); KINDS=os.environ.get("KINDS","hand,p4").split(","); ONLY=os.environ.get("ONLY","."); LEAVE=os.environ.get("LEAVE","^$"); rg=np.random.default_rng(28); G=collections.defaultdict(list)
for l in open(F):
    v=l.rstrip("\n").split("\t")
    if v[0] in KINDS and re.search(ONLY,v[1]) and not re.search(LEAVE,v[1]): t=v[4].split(); G[(v[0],t[4],t[6],t[7])].append([int(x)+int(t[3])/2 for x in t[:3]]+[float(x) for x in t[8:20]])
import passes; BZ=passes.bars(os.environ["BARS"].split(",")); cut=0; L=[]
for q in range(ROUNDS):
    W=collections.defaultdict(list)
    for (kind,scan,um,lab),c in G.items():
        c=np.array(c); M=c[:,3:].reshape(-1,3,4); c=c[:,:3]; um=float(um); S=P*2.4/um; o=rg.random(3)*S; u=np.unique(np.floor((c+o)/S),axis=0); s=(u+.5)*S-o; w=[]
        for i in rg.permutation(len(s)):
            m=s[i]; A=M[np.argmin(((c-m)**2).sum(1))]; u,B,v,sc=um,A,m,scan
            if m[0]+S/2>BZ.get(scan.split("/")[-2][:14],1e9 if scan.split("/")[-2]=="ct.zarr" or "frag" in scan else 0): cut+=1; continue
            if um<3.5 and not (kind=="p4" and rg.random()<FINE): u,v,sc=um*4,(m-1.5)/4,scan[:-1]+"2"; B=np.concatenate([A[:,:3]*4,A[:,3:]+A[:,:3].sum(1,keepdims=True)*1.5],1)
            side=int(np.ceil(P*2.4/u+8+15))//16*16+64; at=np.maximum(np.round((v-side/2)/2).astype(int)*2,0); w.append("%d %d %d %d %s - %.6g %s %s"%(*at,side,sc,u,lab," ".join("%.9g"%x for x in B.ravel())))
        W[lab.split("/")[-1]]+=w
        if not q: print(f"{lab.split('/')[-1]:26s} {scan.split('/')[-2][:14]} {um:6.3f} um: {len(c)} pieces, {len(w)} windows")
    n=sum(map(len,W.values())); T=[]
    for w in W.values(): w=[w[i] for i in rg.permutation(len(w))][:int(CAP*n)]; T+=[((i+rg.random())/len(w),x) for i,x in enumerate(w)]
    T.sort(); L+=[x+"\n" for _,x in T]; print("round",q,len(T),"windows of",n,";",cut,"over a bar left out so far")
open(O,"w",newline="\n").writelines(L)
