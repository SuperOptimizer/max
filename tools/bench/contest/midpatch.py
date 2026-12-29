"""midpatch.py: at places where a strip leaves one sheet out (missing.tsv, missv3.py's list; x/Jw, slabs.txt, two counts by name below): has v3 a patch between the two neighbours, and which number do the counts give it?"""
import sys, os, numpy as np
D="x/Jw"; from scipy.spatial import cKDTree
L=[l.rstrip("\n").split("\t") for l in open("missing.tsv") if l[0] not in "#z"]; sl={int(l.split()[0]):int(l.split()[1]) for l in open("slabs.txt")}; al=sorted(int(f[:-2]) for f in os.listdir(D) if f.endswith(".n") and f[:-2].lstrip("-").isdigit()); at={}; n0=0
for k in al: at[k]=n0; n0+=int(open(f"{D}/{k}.g","rb").readline().split()[1])
cs=[np.memmap(f,"i4","r") for f in ("u.n","/root/1218n/lay/u.n")]; res=[]
for z in sorted({float(l[0]) for l in L}):
    V=None; k=min((k for k in al if sl[k]<=z<sl[k]+744), key=lambda k: abs(sl[k]+372-z)); g=np.load(f"{D}/{k}.geo.npz"); C,fa=g["c"].astype(float),g["faces"]; V=g["v"]/np.maximum(np.linalg.norm(g["v"],axis=1,keepdims=True),1e-6); q=np.nonzero(fa>30)[0]; T=cKDTree(C[q])
    def own(P):
        i=np.array(T.query_ball_point(P,14)); 
        if not len(i): return i
        i=q[i]; h=abs(((C[i]-P)*V[i]).sum(1)); s=np.linalg.norm(C[i]-P,axis=1); ok=h<2.5; i,h,s=i[ok],h[ok],s[ok]; return i[[(h+s/4).argmin()]] if len(i) else i
    for l in (l for l in L if float(l[0])==z):
        A=np.array([z,float(l[1]),float(l[2])])/2; B=np.array([z,float(l[3]),float(l[4])])/2; d=np.linalg.norm(B-A); u=(B-A)/d; i=q[T.query_ball_point((A+B)/2, max(8,d/2+4))]; e=C[i]-A; h=(e@u)/d; lat=np.linalg.norm(e-(e@u)[:,None]*u,axis=1); near=lambda lo,hi: i[(h>lo)&(h<hi)&(lat<8)]
        m=near(.25,.75); a_=own(A); b_=own(B); r=[]
        for c in cs:
            if len(m) and len(a_) and len(b_): cm,ca,cb=(int(np.median(c[at[k]+x])) for x in (m,a_,b_)); r.append("as A" if cm==ca else "as B" if cm==cb else "between" if min(ca,cb)<cm<max(ca,cb) else "other")
            else: r.append("-")
        res.append((z,int(l[10]),float(l[7]),len(m)>0,*r))
tot=sum(r[2] for r in res if r[1]==1); print("one sheet missing:",round(tot),"mm; a patch of v3 lies between the two on",round(sum(r[2] for r in res if r[1]==1 and r[3])/tot,3))
for j,n in ((4,"old count"),(5,"Yc")):
    print(n,{k: round(sum(r[2] for r in res if r[1]==1 and r[j]==k)/tot,3) for k in ("as A","as B","between","other","-")})
