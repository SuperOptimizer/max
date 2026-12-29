"""chunks of a level of the public scan for slabs K..: getraw.py LEVEL DIR K.."""
import sys,os,urllib.request as U,urllib.error,time
from concurrent.futures import ThreadPoolExecutor
L,D=int(sys.argv[1]),sys.argv[2]; os.makedirs(D,exist_ok=True); B=f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/{L}"
T={int(l.split()[0]):[int(v) for v in l.split()[1:]] for l in open(os.environ.get("SL","data/p3w/slabs.txt"))}; s=128<<(L-2); ks=set()
for k in map(int,sys.argv[3:]): _,y,ny,x,nx=T[k]; z=11944+616*k; ks|={(a,b,c) for a in range(z//s,(z+743)//s+1) for b in range(y//s,(y+ny-1)//s+1) for c in range(x//s,(x+nx-1)//s+1)}
def get(k):
    f=f"{D}/{k[0]}_{k[1]}_{k[2]}"
    if os.path.exists(f): return 0
    for t in range(30):
        try: b=U.urlopen(f"{B}/{k[0]}/{k[1]}/{k[2]}",timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code in (403,404): b=b""; break
        except OSError: time.sleep(2)
    else: return -1
    open(f+".part","wb").write(b); os.replace(f+".part",f); return len(b)
t=time.time(); n=g=0
with ThreadPoolExecutor(int(os.environ.get("NT",12))) as e:
    for v in e.map(get,sorted(ks)):
        n+=1; g+=max(v,0)
        if n%500==0: print(n,"of",len(ks),round(g/1e9,2),"GB",round(time.time()-t),"s",flush=True)
print("done",n,round(g/1e9,2),"GB",round(time.time()-t),"s")
