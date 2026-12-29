"""crccmp.py CRC.tsv.gz ROOT OUT.tsv: the chunks under ROOT held against a list "path length crc32"; the ones that differ or stand on one side only go to OUT"""
import sys,os,gzip,zlib,collections
from concurrent.futures import ProcessPoolExecutor
L={}
for l in gzip.open(sys.argv[1],"rt"): p,n,c=l.rstrip("\n").split("\t"); L[p]=(int(n),c)
def one(p):
    try: b=open(sys.argv[2]+"/"+p,"rb").read()
    except OSError: return p,"gone"
    return p,"same" if (len(b),"%08x"%zlib.crc32(b))==L[p] else "other"
if __name__=="__main__":
    K=[p for p in L if p.split("/")[-1][0].isdigit() and ".zarr/" in p]; C=collections.Counter(); O=[]
    with ProcessPoolExecutor(16) as X:
        for p,r in X.map(one,K,chunksize=256): C[p.split("/")[0],r]+=1; O+=[(p,r)]*(r!="same")
    for w in {p.split("/")[0] for p in K}:
        for v in os.scandir(f"{sys.argv[2]}/{w}/s"):
            if v.is_dir():
                for f in os.scandir(v.path):
                    q=f"{w}/s/{v.name}/{f.name}"
                    if f.name[0].isdigit() and q not in L: C[w,"new"]+=1; O.append((q,"new"))
    open(sys.argv[3],"w").writelines("%s\t%s\n"%o for o in O); print("CRC",dict(C))
