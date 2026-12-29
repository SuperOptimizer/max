"""need.py WINDOWS.tsv [OUTDIR]: the chunks of 128^3 each scan's windows read (with room for match.py's shift, 8 of the labels' voxels), their number; with OUTDIR: SCAN.chunks, a line z y x each, and fetch.tsv, for fetch.py"""
import sys,os,collections,numpy as np
SIDE=lambda um: int(int(np.ceil(1024*2.4/um*np.exp(.06)+8+15))//16*16)+64
KB={"20260411134726":30.6,"20251217075048":28.9,"20260319124803":34.2,"20260102150214":29.5,"20260309142202":41.0,"20250820154339":32.1,"20250526151718":10.4,"20260304131111":12.9,"20261223201937":414.3,"20261223220525":370.7,"20261223152530":232.0,"20261206143101":465.1,"20261202112005":333.3,"20261223155043":319.2,"20261223151716":222.1,"20261223203033":352.6,"20261223155235":307.3}
W=collections.defaultdict(list)
for l in open(sys.argv[1]):
    f=l.rstrip("\n").split("\t"); A=np.array(f[7:19],float).reshape(3,4); c=A[:,:3]@np.array(f[3:6],float)+A[:,3]; W[f[1],float(f[2])].append((c,8*float(f[6])/float(f[2])))
T=0
F=[]
for (s,um),L in sorted(W.items()):
    if s.startswith("/"): print(f"{s} {len(L)} windows, on the machine"); continue
    d=SIDE(um); C=np.array([x[0] for x in L]); m=L[0][1]; lo=np.maximum((C-d/2-m)//128,0).astype(int); hi=((C+d/2+m)//128).astype(int); G=np.zeros(hi.max(0)+1,bool)
    for a,b in zip(lo,hi): G[a[0]:b[0]+1,a[1]:b[1]+1,a[2]:b[2]+1]=1
    n=int(G.sum()); i=s.split("/")[-1][:14]; kb=2097.2 if s.startswith("aws:") else KB.get(i,400); gb=n*kb/1e6; T+=gb
    print(f"{s.split('/')[0]:16s} {i} {um:6.3f} um {len(L):6d} windows {n:8d} chunks {gb:7.1f} GB{' plain' if s.startswith('aws:') else ''}")
    if len(sys.argv)>2: os.makedirs(sys.argv[2],exist_ok=True); np.savetxt(f"{sys.argv[2]}/{i}.chunks",np.argwhere(G),"%d"); F.append(f"{s}\t{os.path.basename(os.path.normpath(sys.argv[2]))}/{i}.chunks\n")
print(f"all {T:.0f} GB")
if F: open(sys.argv[2]+"/fetch.tsv","w",newline="\n").writelines(F)
