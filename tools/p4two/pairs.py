"""pairs.py MIX.lst BOXES OUTDIR [SWAPPED 600] [FROM 9000]: the two arms' lists (2,400 windows, a step each, the same papyrus in the same order): half of them Paris 4's. A.lst reads all of these from the first scan; B.lst reads SWAPPED of them from the two others:
every window that lies in the 137 keV slab, twice, the rest from the 1.129 um scan at its level 1 (2.258 um). Hand labels go through their matrix, fitted anew over the window; map windows through carry.py's map. Also: the held-out boxes in the 1.129 um scan's voxels, the windows for carry.py, the chunks for fetch.py"""
import sys,os,itertools,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from field import Field; from two import S
mix,boxes,O=sys.argv[1:4]; NS=int(sys.argv[4]) if len(sys.argv)>4 else 600; N0=int(sys.argv[5]) if len(sys.argv)>5 else 9000; os.makedirs(O,exist_ok=True); L=[l.rstrip("\n") for l in open(mix)]; rng=np.random.default_rng(11); H=os.path.dirname(os.path.abspath(__file__))
X={"137":(Field(H+"/w/f137.npz"),1,1168,"2.4"),"1.129":(Field(H+"/w/f1.npz"),2,1232,"2.258")}; SC="/root/scans/"
def at(k,p): F,m,_,_=X[k]; return (F.to(p)+.5)/m-.5
def back(k,q): F,m,_,_=X[k]; return F.back((np.asarray(q,float)+.5)*m-.5)
def inside(k,o):   # the whole window in the scan's round field
    sh=np.array(S[k][2])/X[k][1]; h=X[k][2]/2; c=at(k,[o[:3]+584.])[0]; R=4215 if k=="137" else None
    g=c+np.array(list(itertools.product((-h,h),repeat=3)))
    if (g<8).any() or (g>sh-8).any(): return False
    r=np.hypot(g[:,1]-sh[1]/2,g[:,2]-sh[2]/2)/R if R else np.hypot((g[:,1]-sh[1]/2)/(sh[1]/2),(g[:,2]-sh[2]/2)/(sh[2]/2)); return bool(r.max()<(.995 if R else 1.0))
def swap(k,l):
    t=l.split(); F,m,side,um=X[k]; p=np.array(t[:3],float); c=at(k,[p+584-.5])[0]; o=(np.round(c-side/2+.5)/2).round().astype(int)*2; n=S[k][4]; ct=f"{SC}{n}.zarr/{m-1}"
    if t[5]!="-": return f"{o[0]} {o[1]} {o[2]} {side} {ct} /root/two/out/{'m137' if k=='137' else 'm1129'}.zarr/0 {um} -",o,0
    A=np.array(t[8:20],float).reshape(3,4); g=o+np.array(list(itertools.product(np.linspace(0,side-1,6),repeat=3))); y=back(k,g)@A[:,:3].T+A[:,3]; G=np.c_[g-o,np.ones(len(g))]; B=np.linalg.lstsq(G,y,rcond=None)[0].T; e=np.abs(G@B.T-y).max(); B[:,3]-=B[:,:3]@o
    return f"{o[0]} {o[1]} {o[2]} {side} {ct} - {um} {t[7]} "+" ".join("%.9g"%v for v in B.ravel()),o,e
P=[i for i,l in enumerate(L) if "20260411134726" in l.split()[4] and not (l.split()[5]!="-" and l.split()[7]!="-")]; o=np.array([L[i].split()[:3] for i in P],float); Z=np.load(H+"/win.npz",allow_pickle=True); near={int(i):(bool(a),bool(b)) for i,a,b in zip(Z["line"],Z["i137"],Z["i1"])}; base=0 if P[0] in near else 1
s137=[i for i,q in zip(P,o) if near.get(i+base,(0,0))[0] and inside("137",q)]; s1=[i for i,q in zip(P,o) if near.get(i+base,(0,0))[1] and i>=N0 and i not in s137 and inside("1.129",q)]
print(len(P),"windows of Paris 4;",len(s137),"in the 137 keV slab;",len(s1),"later ones in the 1.129 um scan")
n1=NS-2*len(s137); u1=rng.choice(s1,n1,replace=False).tolist(); W=[("137",i) for i in s137]*2+[("1.129",i) for i in u1]; used={i for _,i in W}; rest=[i for i in P if i>=N0 and i not in used]; keep=rng.choice(rest,1200-NS,replace=False).tolist(); other=[i for i in range(N0,len(L)) if "20260411134726" not in L[i].split()[4]]; oth=rng.choice(other,1200,replace=False).tolist()
R=[(k,i) for k,i in W]+[("",i) for i in keep+oth]; R=[R[j] for j in rng.permutation(len(R))]; A=[];B=[];E=[];C={"137":[],"1.129":[]};K={"137":set(),"1.129":set()}
for k,i in R:
    A.append(L[i])
    if not k: B.append(L[i]); continue
    l,q,e=swap(k,L[i]); B.append(l); E.append(e); sd=X[k][2]
    if L[i].split()[5]!="-": C[k].append((*q,sd))
    K[k]|=set(itertools.product(*[range(int(v)//128,(int(v)+sd-1)//128+1) for v in q]))
open(O+"/A.lst","w",newline="\n").write("\n".join(A)+"\n"); open(O+"/B.lst","w",newline="\n").write("\n".join(B)+"\n")
for k in C: np.savetxt(f"{O}/carry-{k}.txt",np.unique(np.array(C[k],int),axis=0),fmt="%d"); np.savetxt(f"{O}/{k}.chunks",np.array(sorted(K[k])),fmt="%d"); print(k,sum(1 for a,_ in W if a==k),"windows,",len(C[k]),"of the map;",len(K[k]),"chunks of 128^3")
bx=open(boxes).read().rstrip("\n"); n=S["1.129"][4]
for l in open(H+"/../max/data/p4h-boxes.tsv"): b=np.array(l.split("\t")[1:4],float)*4+1.5; c=at("1.129",b+np.array(list(itertools.product((0,1360),repeat=3)))); bx+="\n"+" ".join("%d"%v for v in (*np.floor(c.min(0)-8),*np.ceil(c.max(0)+8)))+f" 2.258 {n}"
open(O+"/pair.boxes","w",newline="\n").write(bx+"\n"); print("hand labels' matrices: off by %.3f of their voxels at the most over a window; differing lines %d of %d"%(max(E),sum(a!=b for a,b in zip(A,B)),len(A)))
