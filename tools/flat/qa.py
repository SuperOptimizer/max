# r of a flat net's reading (flat2d read CKPT LIST MAPDIR) with the mean of the three readers, a bank a line: qa.py LIST MAPDIR; X the program
import sys,subprocess,os,numpy as np
for l in open(sys.argv[1]):
    b=l.split()[0]; n=os.path.basename(b); h=np.fromfile(b+".idx","<i8",6); H,W,N=map(int,h[1:4]); P=H*W
    q=np.frombuffer(subprocess.run([os.environ.get("X","out/flat2d"),"show",b],capture_output=True).stdout,"u1").reshape(N,-1); m=np.fromfile(f"{sys.argv[2]}/{n}.map","u1")
    if m.size!=N*P: print(n,"sizes",m.size,N*P); continue
    m=m.reshape(N,P).astype("f4"); t=q[:,P:4*P].reshape(N,3,P); ok=(t>0).any(1); T=t.astype("f4").mean(1); R=[]
    for i in range(N):
        o=ok[i]
        if o.sum()>40000 and T[i][o].std()>8: R.append(np.corrcoef(T[i][o],m[i][o])[0,1])
    a=ok.reshape(-1); print(f"{n:34s} r {np.corrcoef(T.reshape(-1)[a],m.reshape(-1)[a])[0,1]:.3f}  pieces: middle {np.median(R) if R else 0:.2f}, below .3: {np.mean(np.array(R)<.3)*100 if R else 0:.0f} % of {len(R)}; teacher over .5 {100*(T.reshape(-1)[a]>127).mean():.1f} %, net {100*(m.reshape(-1)[a]>127).mean():.1f} %",flush=True)
