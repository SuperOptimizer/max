"""manifest6.py: the label volumes on a fresh machine are what they were on the last one: every file of arm/save/MANIFEST is there with its size; files of these volumes that the manifest does not name (cut out since their tar was made) go. Fails if one is missing or differs"""
import os,sys
M=dict(l.rstrip("\n").split("\t") for l in open("/root/arm/save/MANIFEST")); D={}
for p in M: D.setdefault(os.path.dirname(p),set()).add(os.path.basename(p))
bad=[p for p,s in M.items() if not os.path.exists(p) or os.path.getsize(p)!=int(s)]; gone=0
for d,N in D.items():
    for x in os.listdir(d) if os.path.isdir(d) else ():
        if x not in N and os.path.isfile(d+"/"+x): gone+=1; "DRY" in os.environ or os.remove(d+"/"+x)
import glob,shutil; Q=[v for d in ("lab/big","lab/s","lab/s/p3","arm/cols/t","arm/w1447/s","arm/w1667/s","arm/w1667n/s") for v in glob.glob("/root/"+d+"/*.zarr")]; U={v for v in Q if not any(x==v or x.startswith(v+"/") for x in D)}   # (volumes that no list and no look reads)
if "DRY" not in os.environ and not bad: [shutil.rmtree(v) for v in U]
print(f"{len(U)} of {len(Q)} volumes not needed, taken out; {len(M)} files in {len(D)} folders of labels, {len(bad)} missing or different, {gone} old ones taken out",bad[:3]); sys.exit(bool(bad))
