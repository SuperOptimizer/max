"""sharp.py CHUNKS SCAN/0 [N 40]: is the scan itself sharper or noisier along z than in its plane? Blocks of 128^3 inside the papyrus drawn from CHUNKS (z y x of 128^3; every neighbour must be there too), the power along each axis by wavelength; the figure is z over the mean of y and x. On the machine that holds the scan whole (box, src/box.c)"""
import sys,os,subprocess,numpy as np
C=[tuple(map(int,l.split())) for l in open(sys.argv[1])]; H=set(C); n=int(sys.argv[3]) if len(sys.argv)>3 else 40; w=np.hanning(128); F=[]; X=os.path.dirname(os.path.abspath(__file__))+"/../../../out/box"
I=[c for c in C if all((c[0]+a,c[1]+b,c[2]+d) in H for a in (-1,0,1) for b in (-1,0,1) for d in (-1,0,1))]; r=np.random.default_rng(3); t=f"/tmp/sharp{os.getpid()}"
for k in r.permutation(len(I)):
    if subprocess.run([X,sys.argv[2],*(str(v*128) for v in I[k]),"128","128","128",t],capture_output=True).returncode: continue
    a=np.fromfile(t,"u1").reshape(128,128,128).astype("f4")
    if (a==0).mean()>.02: continue
    F.append([(np.abs(np.fft.rfft((v-v.mean(-1,keepdims=True))*w))**2).mean((0,1)) for v in (np.moveaxis(a,x,-1) for x in range(3))])
    if len(F)==n: break
F=np.array(F); q=lambda G: [G[0,a:b].mean()/G[1:,a:b].mean() for a,b in ((4,16),(16,32),(32,48),(48,64))]; m=q(F.mean(0)); e=np.std([q(F[r.integers(0,len(F),len(F))].mean(0)) for _ in range(200)],0)
print(os.path.basename(os.path.dirname(sys.argv[2]))[:14],len(F),"blocks of",len(I),"inside; power along z over that in the plane, wavelengths in voxels: "+", ".join("%s %.2f +- %.2f"%(s,a,b) for s,a,b in zip(("32 to 8","8 to 4","4 to 2.7","2.7 to 2"),m,e)))
