"""finelist.py: the fine windows of the table 'why' that no list of the pair or of trial 1 comes near: their scored middle (cells 32 to 223) at least three quarters clear of every window of that scan: gr/fine.lst"""
import numpy as np
T={}
for f in ("/root/two/pair/A.lst","/root/two/pair/B.lst","mix-2400.lst"):
    for l in open(f): t=l.split(); T.setdefault(t[4],set()).add((*map(int,t[:3]),int(t[3])))
W=[l.split() for l in open("gr/which.txt")]; out=[]; n={}
for i,l in enumerate(open("gr/f.lst")):
    t=l.split(); o=np.array(t[:3],float); d=int(t[3]); c=o+d/2; h=1024*192/256*2.4/float(t[6])/2; m=np.zeros((24,)*3,bool); g=(np.arange(24)+.5)/24*2*h-h
    if W[i][0]!="new": continue
    for q in T.get(t[4],()):
        k=(1024*2.4/float(t[6]))/2; a=np.array(q[:3])+q[3]/2-c; s=[np.abs(g-a[j])<k for j in range(3)]; m|=s[0][:,None,None]&s[1][None,:,None]&s[2][None,None]
    if m.mean()<=.25: out.append(l); n[W[i][1]]=n.get(W[i][1],0)+1
open("gr/fine.lst","w").writelines(out); print(len(out),n)
