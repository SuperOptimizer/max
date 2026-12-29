"""air.py NAME[=ZARR]..: ink over .5 in the air of the held-out p4h boxes, by its distance from papyrus: a rim round real strokes, or ink adrift in the gaps. Air: scan's grey 1 to 56 on the 9.6 um grid; papyrus above. NAME alone: ev/NAME.
Shares of all air in %: within 2 steps of 9.6 um (19 um) from papyrus, 3 to 5 steps, beyond 5; and of the ink beyond 2 steps, how much lies over 5 steps from any place where the first ZARR given as ref=ZARR (the target map) has ink. ref's grid is the map's 4.8 um, brought down by means of 8. In /root/ph1"""
import sys,numpy as np; sys.path.insert(0,"/root/ph/tools")
from p4h import *
O=[np.floor(np.array(list(map(float,l.split("\t")[1:4])))).astype(int) for l in open("/root/ph/data/p4h-boxes.tsv")][:4]
def grow(m,n=1):
    for _ in range(n):
        r=m.copy()
        for a in range(3):
            s=[slice(None)]*3; t=[slice(None)]*3; s[a]=slice(1,None); t[a]=slice(None,-1); r[tuple(s)]|=m[tuple(t)]; r[tuple(t)]|=m[tuple(s)]
        m=r
    return m
N=[(a.split("=",1) if "=" in a else [a,"ev/"+a]) for a in sys.argv[1:]]; H={n:np.zeros(5) for n,_ in N}; tot=0
for k,o in enumerate(O):
    c=read("/root/p4/ct/2",*o,319,319,319); air=(c>0)&(c<=56); p=c>56; a=grow(p,2); b=grow(a,3); near=air&a; mid=air&b&~a; far=air&~b; tot+=air.sum(); P={n:(read(z,*o,319,319,319) if n!="ref" else read(z,*(2*o),638,638,638).reshape(319,2,319,2,319,2).mean((1,3,5)))>127 for n,z in N}
    R0=grow(P["ref"],5) if "ref" in P else None
    for n in P: x=P[n]; H[n]+=[(x&near).sum(),(x&mid).sum(),(x&far).sum(),(x&air&~a&~R0).sum() if R0 is not None else 0,(x&air).sum()]
print("%-12s %8s %8s %8s %8s   %s"%("","all","<=19um","to 48um","beyond","beyond 19 um and over 48 um from the target's ink"))
for n in H: h=100*H[n]/tot; print("%-12s %8.3f %8.3f %8.3f %8.3f   %.3f"%(n,h[4],h[0],h[1],h[2],h[3]))
