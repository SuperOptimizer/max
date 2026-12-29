"""wallget.py BOXES.tsv [REMOTE /root/arm/p7/remote.txt]: the scan's chunks round the boxes of wall7.sh once more, whatever is here: the run's feeder drops chunks behind the net, and a look then stops at a hole ("corrupt stream", the control arm's look of 28 December)"""
import sys,numpy as np
sys.path.insert(0,"/root/arm"); import feed; from concurrent.futures import ThreadPoolExecutor
U=dict(l.split() for l in open(sys.argv[2] if len(sys.argv)>2 else "/root/arm/p7/remote.txt") if l.strip()); n=0; EX=ThreadPoolExecutor(48); M=96
for l in open(sys.argv[1]):
    if l[0]=="#" or not l.strip(): continue
    w=l.split(); s=w[5]
    if s not in U: print("wallget: no address of",s); continue
    a=feed.Arr(s,U[s]); o,d=np.array(w[1:4],int),int(w[4]); g=[range(max(int(v)-M,0)//128,(min(int(v)+d+M,int(m))-1)//128+1) for v,m in zip(o,a.shape)]; Q=[(i,j,k) for i in g[0] for j in g[1] for k in g[2]]
    def one(q):
        try: a.fetch([q])
        except feed.Missing: return 0
        return 1
    n+=sum(EX.map(one,Q))
print("WALLGET",n,"chunks fetched")
