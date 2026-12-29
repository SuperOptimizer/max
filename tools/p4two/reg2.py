"""reg2.py 137|1.129 OUT.tsv [N]: (on the ink machine, niced) how well do Paris 4's two other scans lie on its 78 keV scan, on phase 2's own windows? For each window 9 places (its middle and 8 at 360 voxels): the shift left after the
team's transforms, by matching the papyrus itself (fineplace.match: 64^3 voxels, bands of .7 to 4 voxels, +- 8), first at 9.6 um (+- 77 um), then at 2.4 um (+- 19 um). A line each: window, place, z y x, r coarse, r fine, shift z y x in um, papyrus share"""
import os,sys,time,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); from two import S; sys.path.insert(0,H+"/tools"); import volget,fineplace as fp; from volget import Vol,GOT; from concurrent.futures import ThreadPoolExecutor
k,out=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 110; to,fr,sh,um,nm=S[k]; P="PHercParis4/volumes/"; a=P+"20260411134726-2.400um-0.2m-78keV-masked.zarr"; b=P+nm+".zarr"; hi=k!="137"
A2,A0=Vol(a,2),Vol(a,0); B2,B0=Vol(b,3 if hi else 2),Vol(b,1 if hi else 0); f2,f0=(8,2) if hi else (4,1)
z=np.load(H+"/win.npz",allow_pickle=True); I=np.nonzero(z["i1" if hi else "i137"])[0]; I=np.sort(np.random.default_rng(26).permutation(I)[:N]); o=z["o"][I]; mid=o[:,:3]+o[:,3:4]/2
D=np.array([[0,0,0]]+[[x,y,w] for x in (-360,360) for y in (-360,360) for w in (-360,360)],float); g=np.stack(np.meshgrid(*[np.linspace(-128,128,5)]*3,indexing="ij"),-1).reshape(-1,3); X=np.c_[g,np.ones(len(g))]
def one(q):
    i,j=q; C=np.round(mid[i]+D[j]); J=np.linalg.lstsq(X,to(g+C),rcond=None)[0]; ab=lambda fa,s: np.r_[fa*J[:3],((.5*fa-.5-C+s)@J[:3]+J[3])[None]]   # (s: a shift already found, in voxels of 2.4 um)
    r2,s2=fp.match(A2,B2,f2,ab(4,np.zeros(3)),np.round((C+.5)/4-.5).astype(int)); s=s2*4 if r2>0 else np.zeros(3); r0,s0=fp.match(A0,B0,f0,ab(1,s),C.astype(int)); t=s+s0; v=A0.box(C.astype(int)-32,(64,)*3)
    return [I[i],j,*C,r2,r0,*(t*2.4),(v>56).mean()]
t0=time.time(); Q=[(i,j) for i in range(len(I)) for j in range(9)]; R=[]
with ThreadPoolExecutor(int(os.environ.get("JOBS","6"))) as E:
    for n,r in enumerate(E.map(one,Q)):
        R.append(r)
        if n%90==89: print(k,n+1,"of",len(Q),"places",f"{GOT[0]/1e6:.0f} MB {time.time()-t0:.0f} s",flush=True); np.savetxt(out,np.array(R),fmt="%.4g",delimiter="\t")
np.savetxt(out,np.array(R),fmt="%.5g",delimiter="\t"); print("REG2DONE",k,len(R),f"{GOT[0]/1e6:.0f} MB {time.time()-t0:.0f} s")
