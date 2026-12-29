"""levels.py LIST.lst..: what the labels of a list ask for, by label volume and by kind, before anything is trained: the share of the known cells of a face whose target is 0, over .5 and over .9. A soft volume with under a tenth at 0 holds a raw mean (blank papyrus at .22 to .25): REFUSED, softmap.py has not been over it
(27 December 2026: ATLAS' 30 volumes, 42 % of the long run's first 3,600 windows, went in like that, and only comparing sets showed it). A volume whose ink over .5 hardly ever passes .9 while other soft ones do is named. havit.py calls it at every start"""
import sys,os,re,json,collections,numpy as np
from concurrent.futures import ThreadPoolExecutor
from numcodecs import get_codec
def kind(v): n=os.path.basename(v.rstrip("/")); return "paris 4 hand" if "p4-gp25" in n else "paris 3" if "HercParis3" in n else "boxes" if re.search(r"-z\d+-y\d+-x\d+",n) else "own mean" if n.startswith("ens-") else "atlas" if n.startswith("atlas") else "hand"
def look(v,N=48):
    m=json.load(open(v+"/.zarray")); C=get_codec(m["compressor"]) if m["compressor"] else None; F=[]
    for d,_,f in os.walk(v): F+=[d+"/"+x for x in f if x[0].isdigit()]
    F=sorted(F); r=np.random.default_rng(0); h=np.zeros(256)
    for i in r.permutation(len(F))[:N]:
        try: b=open(F[i],"rb").read()
        except FileNotFoundError: continue
        h+=np.bincount(np.frombuffer(C.decode(b) if C else b,np.uint8),minlength=256)
    return h
def row(h):
    k=h.copy(); k[0]=k[2]=0; n=max(k.sum(),1); return n,k[1]/n,k[128:].sum()/n,k[230:].sum()/n,k[3:255].sum()/n
def main(L):
    W=collections.Counter(t[7] for f in L for t in map(str.split,open(f)) if len(t)==20); V=sorted(W); bad=[]; w=collections.Counter(); w0=collections.defaultdict(lambda: np.zeros(4))
    with ThreadPoolExecutor(12) as P: H=dict(zip(V,P.map(look,V)))
    for v in V:
        n,z,o,s,m=row(H[v]); k=kind(v); w[k]+=W[v]; w0[k]+=W[v]*np.array([z,o,s,m]); soft=m>.02
        if n<1000: print("  nothing known in the chunks looked at:",os.path.basename(v)); continue
        if soft and z<.1: bad.append(v)
        if soft and o>.01 and s<.05*o or soft and z<.1: print(f"  {'NOT STRETCHED' if z<.1 else 'hardly any sure ink'}: {os.path.basename(v)} ({W[v]} windows): target 0 {z:.3f}, over .5 {o:.3f}, over .9 {s:.4f}")
    print("levels by kind (windows; share of the known cells with target 0, over .5, over .9, soft):  "+";  ".join(f"{k} {w[k]}: {a[0]/w[k]:.2f} {a[1]/w[k]:.3f} {a[2]/w[k]:.3f} {a[3]/w[k]:.2f}" for k,a in sorted(w0.items())))
    if bad: print(f"REFUSED: {len(bad)} soft label volumes are not stretched (tools/softmap.py)")
    return bad
if __name__=="__main__": sys.exit(1 if main(sys.argv[1:]) else 0)
