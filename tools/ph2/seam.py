"""seam.py EVERY NAME=MAP..: what a seam between windows does to a map of the held-out p4h boxes (cells of 9.6 um): at every multiple of EVERY cells that crosses a box, by box and axis, cells of papyrus on both sides of the face: how much the answer
(0 to 1) steps from one cell to the next, against the same steps 4 to 24 cells away on either side; and of the cells called ink (over .5) on one side, the share that is not on the other, there and away. The planes are the same for every map: a map without a seam there shows 1.00"""
import sys,numpy as np; sys.path.insert(0,"/root/max/tools"); from zr import read
B=[[int(float(v)) for v in l.split("\t")[1:4]] for l in open("/root/ph/data/p4h-boxes.tsv")]; E=int(sys.argv[1]); n=319
for sp in sys.argv[2:]:
    nm,p=sp.split("=",1); S=[]; far=[]; I=[]; J=[]; out=[]
    for k,o in enumerate(B):
        m=read(p,*o,n,n,n).astype(np.float32)/255; c=read("/root/p4/ct/2",*o,n,n,n)>56
        for a in range(3):
            x=np.moveaxis(m,a,0); y=np.moveaxis(c,a,0); d=np.abs(np.diff(x,axis=0)); ok=y[1:]&y[:-1]; h=x>.5; f=(h[1:]!=h[:-1])&ok; e=(h[1:]|h[:-1])&ok; st=np.array([d[i][ok[i]].mean() for i in range(n-1)]); br=f.sum((1,2)),e.sum((1,2))
            for q in range(-(-o[a]//E)*E,o[a]+n,E):
                i=q-o[a]-1
                if i<24 or i>n-26: continue
                N=[i+s*j for j in range(4,25) for s in (-1,1)]; S.append(st[i]); far.append(st[N].mean()); I.append((br[0][i],br[1][i])); J.append((br[0][N].sum(),br[1][N].sum())); out.append(f"b{k}{'zyx'[a]}{q} {st[i]/st[N].mean():.2f}")
    I,J=np.array(I,float).sum(0),np.array(J,float).sum(0); print(f"{nm:14s} {len(S)} faces: a step of {np.mean(S):.4f} across, {np.mean(far):.4f} away, {np.mean(S)/np.mean(far):.2f} times; ink's edge there {100*I[0]/I[1]:.1f} % of the ink cells, away {100*J[0]/J[1]:.1f} %;  "+", ".join(out),flush=True)
