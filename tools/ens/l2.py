# l2.py WIN.tsv: level 2 of the 2.4 um scans round the windows (the face is looked for there), into /root/scans/NAME/2
import sys,os,re,collections,numpy as np; sys.path[:0]=["/root/max/tools"]; os.environ.setdefault("VOLGET","/root/scans"); import volget as V
from concurrent.futures import ThreadPoolExecutor
W=collections.defaultdict(list)
for l in open(sys.argv[1]):
    f=l.rstrip("\n").split("\t")
    if float(f[2])<4: A=np.array(f[7:19],float).reshape(3,4); W[f[1]].append(((A[:,:3]@np.array(f[3:6],float)+A[:,3])-584)/4)
for s,L in W.items():
    v=V.Vol(s,2)
    with ThreadPoolExecutor(24) as e: list(e.map(lambda o: v.need(np.floor(o).astype(int)-34,292+68),L))
    print(s,len(L),"windows, %.2f GB so far"%(V.GOT[0]/1e9),flush=True)
print("L2DONE")
