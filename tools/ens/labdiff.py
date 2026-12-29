"""labdiff.py BASE OUT.lst INDEX.idx.gz ..: which files below BASE the store does not hold as they are now: each file's length and crc32 against the lists beside the store's tars (tools/rent/tars.py; a file named in several counts if any list has it so). OUT.lst: the others, a path a line below BASE, for `tars.py pack BASE OUT NAME @OUT.lst`; OUT.lst.gone: files of the lists that are no longer on the disk (cut out since: a machine that unpacks the tars must delete them). Counts by folder. Deletes nothing"""
import sys,os,gzip,zlib,collections
from concurrent.futures import ProcessPoolExecutor
base=sys.argv[1].rstrip("/"); out=sys.argv[2]; S=collections.defaultdict(set)
for f in sys.argv[3:]:
    d=""
    for l in gzip.open(f,"rt",encoding="utf8"):
        l=l.rstrip("\n")
        if l.startswith("/"): d=l[1:]; continue
        n,_,size,crc=l.split("\t"); S[d+"/"+n if d else n].add((int(size),int(crc,16)))
def crcs(a):
    r=[]
    for p in a: b=open(base+"/"+p,"rb").read(); r.append((p,len(b),zlib.crc32(b)))
    return r
F=[os.path.relpath(os.path.join(d,n),base) for d,_,N in os.walk(base) for n in N if not os.path.islink(os.path.join(d,n))]; top=lambda p: "/".join(p.split("/")[:2]); C=collections.defaultdict(lambda: [0,0,0,0,0]); O=[]
with ProcessPoolExecutor(int(os.environ.get("JOBS","4"))) as e:
    for r in e.map(crcs,[F[i:i+2000] for i in range(0,len(F),2000)]):
        for p,n,c in r:
            k=0 if (n,c) in S.get(p,()) else 1 if p in S else 2; C[top(p)][k]+=1
            if k: O.append(p); C[top(p)][3]+=n
have=set(F); G=sorted(p for p in S if p not in have)
for p in G: C[top(p)][4]+=1
open(out,"w").writelines(p+"\n" for p in sorted(O)); open(out+".gone","w").writelines(p+"\n" for p in G); T=[sum(v[i] for v in C.values()) for i in range(5)]
for k,v in sorted(C.items(),key=lambda x: -x[1][3]):
    if v[1]+v[2]+v[4]: print(f"{k:52s} same {v[0]:7d} changed {v[1]:6d} not in the store {v[2]:7d} = {v[3]/1e6:8.1f} MB; in the store only {v[4]}")
print(f"files {len(F)}: same {T[0]}, changed {T[1]}, not in the store {T[2]}, to pack {T[3]/1e9:.2f} GB; in the store only {T[4]}")
