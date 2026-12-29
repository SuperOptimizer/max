#!/bin/bash
# gap8.sh: does the net learn the teachers or the place? Own sheets by the teachers' maps, up to 24 crops a volume: near (trained on once, part 3's first steps) and far (part 4, over 2.5 mm from every trained crop of the long run); by the save of step 144,000 and by step 9,000, which had none of either
cd /root/ph2/gap; python3 - <<P
import numpy as np,collections,random
n=144000-124200-200; S=collections.defaultdict(list); ctr=lambda t: (np.array(t[:3],float)+float(t[3])/2)*float(t[6])/1000; B=[open(f"../long/big-{i:02d}.lst").read().splitlines(1) for i in range(5)]
for i in range(4):
    for l in (B[3][:n+400] if i==3 else B[i]): t=l.split(); S[t[4]].append(ctr(t))
S={k:np.array(v) for k,v in S.items()}; r=random.Random(7); far=collections.defaultdict(list); near=collections.defaultdict(list)
for l in B[4]:
    t=l.split()
    if "/big/ens-" in t[7] and (t[4] not in S or np.abs(S[t[4]]-ctr(t)).max(1).min()>=2.5): far[t[7]].append(l)
for l in B[3][:n]:
    t=l.split()
    if "/big/ens-" in t[7]: near[t[7]].append(l)
K=[k for k in sorted(far) if len(far[k])>=8 and len(near[k])>=8]; print(len(K),"volumes;",{k.split("/")[-1][4:18]:len(far[k]) for k in K})
for nm,G in (("far",far),("near",near)): x=[l for k in K for l in r.sample(G[k],min(24,len(G[k])))]; open(f"u-{nm}.lst","w").writelines(x); print(nm,len(x))
P
for w in far near; do nice -n 10 bash /root/maxg/tools/ens/sc.sh u-$w-144 /root/ph2/gap/t-net.nwc /root/ph2/gap/u-$w.lst /root/ph2/gap/fbs 512 0; nice -n 10 bash /root/maxg/tools/ens/sc.sh u-$w-9 /root/ph2/run/keep/s-9000.nwc /root/ph2/gap/u-$w.lst /root/ph2/gap/fbs 512 0; done; echo GAP8DONE
