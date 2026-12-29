"""twelfths.py (from the directory with J, full, fz, umb0.txt): is anything special at some twelfths of the turn (docs/wsm.md, "Where the hours went", 3)? By angle round the scroll's centre, 0 along +x, towards +y: share of the papyrus, lean of the sheets to the scroll's axis and off the round, how far apart they lie (1/8 cells), published sheets off their own number (full/mesh-nodes.npz) and wall places the fibres speak against (fz/walls-v1.npz, log odds -3 and under)"""
import numpy as np, os
from multiprocessing import Pool
U=np.loadtxt("umb0.txt"); KS=list(range(-19,9)); N=[os.path.getsize(f"J/{k}.n")//4 for k in KS]; at=np.r_[0,np.cumsum(N)]; print("patches",at[-1],os.path.getsize("full/u.n")//4)
m=np.load("full/mesh-nodes.npz"); P=m["patch"]; ok=P>=0; P=P[ok]; OFF=(m["off"][ok]!=0); SH=m["sheet"][ok]; so=np.argsort(P); P=P[so]; OFF=OFF[so]; print("nodes",len(P),"off",OFF.mean())
R=np.load("fz/walls-v1.npz")["R"]; 
def tw(z,y,x): cy,cx=(np.interp(z*2,U[:,0],U[:,i])/2 for i in (1,2)); return ((np.degrees(np.arctan2(y-cy,x-cx))%360)//30).astype(int), np.hypot(y-cy,x-cx)
def one(i):
    k=KS[i]; g=np.load(f"J/{k}.geo.npz"); c=g["c"]; v=g["v"]; f=g["faces"].astype("f8"); s=np.fromfile(f"J/{k}.spc.npy","u1")[-len(c):].astype("f8"); n=N[i]
    pad=lambda q: np.concatenate([q,np.zeros((n-len(q),)+q.shape[1:],q.dtype)]); c,v,f,s=(pad(q) for q in (c,v,f,s))
    t,r=tw(*c.T); h=(f>0)&(np.abs(v).sum(1)>0); nz=np.abs(v[:,0])/np.maximum(np.linalg.norm(v,axis=1),1e-9); lean=np.degrees(np.arcsin(np.clip(nz,0,1))); cy,cx=(np.interp(c[:,0]*2,U[:,0],U[:,j])/2 for j in (1,2)); rad=np.abs(v[:,1]*(c[:,1]-cy)+v[:,2]*(c[:,2]-cx))/np.maximum(np.hypot(v[:,1],v[:,2])*np.maximum(r,1e-6),1e-9); tilt=np.degrees(np.arccos(np.clip(rad,0,1)))
    q=(P>=at[i])&(P<at[i+1]); pt=t[P[q]-at[i]]
    o=np.array([[f[h&(t==j)].sum(),(f*lean)[h&(t==j)].sum(),(f*(lean>40))[h&(t==j)].sum(),(f*tilt)[h&(t==j)].sum(),(f*(tilt>50))[h&(t==j)].sum(),(f*s)[h&(t==j)&(s>0)].sum(),f[h&(t==j)&(s>0)].sum(),(f*(s<40))[h&(t==j)&(s>0)].sum(),(pt==j).sum(),(OFF[q]&(pt==j)).sum()] for j in range(12)])
    return k,o
with Pool(7) as p: L=p.map(one,range(28),1)
bad=[k for k,o in L if o is None]; print("other length",bad); O=np.array([o for k,o in L if o is not None]); np.save("fz/twel.npy",O)
t,r=tw(R[:,14],R[:,15],R[:,16]); ag=R[:,2]<=-3
def tab(S,name):
    print(name,"| twelfth, share of papyrus, mean lean to the scroll's axis, lean over 40, mean turn off the round, over 50, spacing (1/8 cells), under 40, nodes of sheets, off, contradicted wall places")
    for j in range(12):
        x=S[j]; print(f"{j*30:3d}-{j*30+30:3d} {x[0]/S[:,0].sum():.3f} {x[1]/x[0]:5.1f} {x[2]/x[0]:.3f} {x[3]/x[0]:5.1f} {x[4]/x[0]:.3f} {x[5]/max(x[6],1):6.1f} {x[7]/max(x[6],1):.3f} {int(x[8]):7d} {x[9]/max(x[8],1):.3f} {ag[t==j].mean():.4f} {ag[t==j].sum()/ag.sum():.3f}")
tab(O.sum(0),"all")
