"""upcount.py ID: does our strip count its turns as the team's segments do? For every node of our strip that lies on a team segment (published.py: seg.npy): our turn (angle about the centre, unwrapped along the strip) less theirs (number of the winding in the segment's name plus the angle gone since its first column). One whole number everywhere: the same order of sheets. Prints, a segment and a stretch of 10 cm of ours, the share of nodes on the commonest difference"""
import sys,os,json,re,warnings,numpy as np,tifffile; warnings.simplefilter('ignore'); N=sys.argv[1]; BY=sys.argv[2] if len(sys.argv)>2 else ""; sys.argv=["published.py","none",N,"",""]; sys.path[:0]=["strips"]; from published import old; J=json.load(open(f"new/{N}/d/strip.json")); H,W=J["h"],J["w"]; cm=8e-4*J["um"]; T=f"strips/{N}/team/"; f=2**int(J["scan"][-1])
C=np.array([[float(v) for v in l.split()] for l in open(f"strips/{N}/centre.txt") if re.match(r"^[\d. ]+$",l.strip()) and len(l.split())==3]); ang=lambda p:np.arctan2(p[...,1]-np.interp(p[...,0],C[:,0],C[:,1]),p[...,2]-np.interp(p[...,0],C[:,0],C[:,2]))/(2*np.pi)
X=np.memmap(f"new/{N}/s.xyz.f4","f4","r",shape=(H,W,3)); g=np.memmap(f"new/{N}/s.g.u8","u1","r",shape=(H,W)); r=np.arange(0,H,4); c=np.arange(0,W,4); x=np.array(X[::4,::4])*2-.5; a=ang(x); a[~np.isfinite(x).all(-1)]=np.nan
# the strip's own count, a column at a time: circular middle of the column's angles, unwrapped
z=np.exp(2j*np.pi*a); m=np.nanmean(z,0); t=np.full(len(c),np.nan); k=np.flatnonzero(np.isfinite(m)); t[k]=np.unwrap(np.angle(m[k]))/(2*np.pi); t=np.interp(np.arange(len(c)),k,t[k]); s=np.sign(t[-1]-t[0]); print("our turns %.2f"%abs(t[-1]-t[0]),"direction",s, "steadiness of a column's angles, median %.2f"%np.nanmedian(np.abs(m)))
o=t[None]+((a-t[None]+.5)%1-.5); o*=s; Q=np.load(T+"seg.npy")[::4,::4]; L=[l.split("\t") for l in open(T+"list.tsv").read().splitlines()[1:]]; D=np.full(Q.shape,np.nan); P={}
from scipy.spatial import cKDTree
for l in L:
    n=int(l[0]); w=re.search(r"-w(\d+)(_|-|$)",l[1]); 
    if not w or l[2]=="-": continue
    w=int(w.group(1)); G=np.stack([tifffile.imread(f"{T}{l[1]}/{q}.tif") for q in "zyx"],-1).astype("f8"); ok=(G>0).all(-1); G=(old(G,J["scroll"],BY)+.5)/f-.5; b=ang(G); b[~ok]=np.nan; e=np.nanmean(np.exp(2j*np.pi*b),0); k=np.flatnonzero(np.isfinite(e)); u=np.interp(np.arange(ok.shape[1]),k,np.unwrap(np.angle(e[k]))/(2*np.pi)); u=u*s
    if u[k[-1]]<u[k[0]]: first=u[k[-1]]   # (their columns run from outside inwards)
    else: first=u[k[0]]
    U=u[None]+((b*s-u[None]+.5)%1-.5); P[n]=(w,first,abs(u[k[-1]]-u[k[0]])); i=np.flatnonzero(ok.ravel()); tr=cKDTree(G.reshape(-1,3)[i]); y,q=np.nonzero(Q==n); d,j=tr.query(x[y,q],workers=6); D[y,q]=o[y,q]-(U.ravel()[i[j]]-first+w)
for n,(w,fi,ln) in P.items(): print(L[n-1][1][:20],"w",w,"first angle %.2f"%(fi%1),"turns %.2f"%ln)
g4=np.array(g[::4,::4]); I=np.full(D.shape,np.nan); F={}
for n in P: v=D[Q==n]; v=v[np.isfinite(v)]; e=np.angle(np.mean(np.exp(2j*np.pi*v)))/(2*np.pi); F[n]=e; I[Q==n]=np.rint(D[Q==n]-e)+e   # whole number within a segment, plus where the segment begins
v=I[np.isfinite(I)&(g4>1)]; b,h=np.unique(np.rint(v*20),return_counts=True); med=np.median(v); K=np.rint(I-med); u,k=np.unique(K[np.isfinite(K)&(g4>1)],return_counts=True); M=u[k.argmax()]; K-=M; print("a segment's beginning, parts of a turn from the middle:",{L[n-1][1][15:19]:round((F[n]-med+.5)%1-.5,2) for n in P}); print("rest within segments, median %.3f"%np.nanmedian(np.abs(D-I)))
np.save(T+"count.npy",np.where(np.isfinite(K),np.clip(K,-90,90),99).astype("i1")); A=16*cm*cm; tot=0
def line(k,m):
    o=[]
    for q,t in ((m&(g4==3),"trusted"),(m&(g4==2),"likely"),(m&(g4==1),"bridged")):
        e=K[q&np.isfinite(K)]; o.append(f"{t} {len(e)*A:.0f} cm2"+(f" same {np.mean(e==0):.3f}, one off {np.mean(np.abs(e)==1):.3f}" if len(e)>60 else ""))
    print(k,"|"," | ".join(o),flush=True)
line("all",Q>0)
for n in P: line(L[n-1][1][15:19]+" segment %.0f cm2"%(float(L[n-1][4])/max(float(L[n-1][5]),.01)),Q==n)
q=round(10/cm/4); cc=np.arange(len(c))[None]
for a0 in range(0,len(c),q): line("%3.0f to %.0f cm"%(a0*4*cm,(a0+q)*4*cm),(Q>0)&(cc>=a0)&(cc<a0+q))
print("ours that counts, cm2: %.0f, on a team segment %.0f"%((g4>1).sum()*A,((g4>1)&(Q>0)).sum()*A))
import csv; na=nt=0
for l in csv.DictReader(open("strips/pubs/patches.csv",encoding="utf8")): nt+=1; na+=l["scroll"]==J["scroll"]
# the README's part
def sh(m,t): e=K[m&(g4==t)&np.isfinite(K)]; return (len(e)*A,np.mean(e==0) if len(e)*A>=2 else np.nan,np.mean(np.abs(e)==1) if len(e)*A>=2 else np.nan)
z=lambda v:"-" if not np.isfinite(v) else f"{100*v:.0f} %"
ws=sorted(w for w,_,_ in P.values()); near=J["um"]*8; t3,t2,t1=(sh(Q>0,t) for t in (3,2,1)); ours=(g4>1).sum()*A; on=((g4>1)&(Q>0)).sum()*A; S=[float(l[5]) for l in L if l[5]!="-"]
o=f"""## Beside the team's own surfaces

The challenge's team has published {len(P)} surfaces of this scroll with the number of their turn (w{ws[0]:03d} to w{ws[-1]:03d}), made by other means. They were laid on this strip by where they lie in the scan. Where both surfaces are at most {near:.0f} um apart: does this strip count the same turn as the team does?

| Grade in this unwrap | Ground shared | Same turn | One turn off |
|---|---|---|---|
"""+"".join(f"| {n} | {v[0]:.0f} cm2 | {z(v[1])} | {z(v[2])} |\n" for n,v in (("trusted",t3),("most likely",t2),("bridged (not read for ink)",t1)))+"\n| Centimetres from the core | Trusted ground, same turn | Most likely ground, same turn |\n|---|---|---|\n"
q=round(20/cm/4)
for a0 in range(0,len(c),q):
    m=(Q>0)&(cc>=a0)&(cc<a0+q); u,v=sh(m,3),sh(m,2)
    if u[0]>=2 or v[0]>=2: o+=f"| {a0*4*cm:.0f} to {min((a0+q)*4,W)*cm:.0f} | {z(u[1])} of {u[0]:.0f} cm2 | {z(v[1])} of {v[0]:.0f} cm2 |\n"
o+=f"""
{on:.0f} of this strip's {ours:.0f} cm2 that count lie on one of the team's surfaces. What the table does not show: which of the two is right where they differ; how good either surface is where the other has none; and how the unwrap does on a scroll its net has not seen."""+(f" The winding net was taught with patches of ATLAS-30K, each some 3 mm wide, and {na} of its some {round(nt,-3):,} patches are of this scroll." if na else "")+"\n"
open(f"strips/{N}/TEAM.txt","w",encoding="utf8",newline="\n").write(o)
