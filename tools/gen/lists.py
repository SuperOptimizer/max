"""lists.py PACK ROOT OUT: the bench's lists for src/train.c from units.json: tr-0..2.tsv (fold f: every unit but those left out in f; equal shares a unit, a fragment a quarter), va.tsv (all units' scored cells, the same for every fold), cf.tsv (the two scrolls kept from every choice). ARM/tr-F.tsv: other mixes and scans: ph2: shares as phase 2's windows of the hand labels, teachers' sheets, fragments and Paris 4's map fall on the scrolls; few: a quarter of the places; half: half the scrolls of a fold;
q8: all scans at volcomp q 8 (ROOT/ct8)"""
import sys,json,os
P,R,O=sys.argv[1:4]; U=json.load(open(P+"/units.json")); os.makedirs(O,exist_ok=True)
def line(n,k,w):
    u=U[n]; ct=f"{R}/ct/{'/'.join(u['scan'].split('/')[2:])}" if "/" in u["scan"] else f"{R}/frag/{n}/ct.zarr"
    return "\t".join([n,ct,"-","-","-",str(w),str(u["um"]),"scroll:"+u["scan"],f"{R}/lab/{u['lab']}.zarr,{R}/pack/{n}-{k}-c8.zarr","1"])+"\n"
w=lambda n: .25 if n.startswith("frag") else 1
for f in range(3): open(f"{O}/tr-{f}.tsv","w",newline="\n").writelines(line(n,"tr",w(n)) for n in U if U[n]["fold"] not in (f,-1))
open(f"{O}/tr-all.tsv","w",newline="\n").writelines(line(n,"tr",w(n)) for n in U if U[n]["fold"]>=0)
open(f"{O}/va.tsv","w",newline="\n").writelines(line(n,"va",1) for n in U if U[n]["fold"]>=0); open(f"{O}/cf.tsv","w",newline="\n").writelines(line(n,"va",1) for n in U if U[n]["fold"]<0)

import numpy as np
# phase 2: 16,447 windows over the hand labels' cells as they lie, 7,500 on sheets of 0172 and 0139, 1,500 on the fragments, 4,500 of Paris 4's map
C={"0841":11288,"0814":7631,"0139":8122,"0009b":2832,"1667":3791,"p4":12850,"0500p2":1536,"0846a":1757,"0846b":1171,"1447":567,"0172":7674}; t=sum(C.values()); PH={n:16447*c/t for n,c in C.items()}; PH["0172"]+=4300; PH["0139"]+=3200; PH["p4"]+=4500
for i in (1,2,3,4): PH[f"frag{i}"]=375
def arm(d,L): os.makedirs(f"{O}/{d}",exist_ok=True); [open(f"{O}/{d}/tr-{f}.tsv","w",newline="\n").writelines(L(f)) for f in range(3)]
T=lambda f:[n for n in U if U[n]["fold"] not in (f,-1)]
arm("ph2",lambda f:[line(n,"tr",round(PH[n]/1000,3)) for n in T(f)]); arm("few",lambda f:[line(n,"few",w(n)) for n in T(f)])
arm("half",lambda f:[line(n,"tr",w(n)) for n in T(f) if n in {0:("0814","0846a","0139","1447"),1:("0841","0500p2","p4","frag1","frag2","frag3","frag4"),2:("0009b","1667","0172","0846b")}[f]])
q8=lambda l:l.replace(f"{R}/ct/",f"{R}/ct8/").replace(f"{R}/frag/",f"{R}/frag8/"); arm("q8",lambda f:[q8(line(n,"tr",w(n))) for n in T(f)])
open(f"{O}/q8/va.tsv","w",newline="\n").writelines(q8(line(n,"va",1)) for n in U if U[n]["fold"]>=0)
