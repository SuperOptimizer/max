"""taughtz.py LIST ..: where in z the crops of these lists lie, by scroll and scan: share of the crops in every tenth of the scan's height, lowest and highest in mm; hand labels apart. For the question what is taught below and could be read above. Reads lists only"""
import sys,re,json,collections,os
def height(s):
    for f in (s+"/zarr.json",s+"/.zarray"):
        if os.path.exists(f): return json.load(open(f))["shape"][0]
H={}; C=collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f):
        t=l.split("\t")[-1].split()
        if len(t)<20: continue
        s=t[4].rstrip("/"); n=t[7].split("/")[-1]; m=re.search(r"(?i)pherc-?([a-z]*\d*[a-z]*|paris\d?)|P(\d+)|frag(\d)",n); k=n.split("-z")[0].replace(".zarr",""); C[s,k].append((float(t[0])+float(t[3])/2,float(t[6])))
for (s,k),v in sorted(C.items(),key=lambda x: x[0][1]):
    if s not in H: H[s]=height(s)
    h=H[s]; u=v[0][1]
    if not h: print(k,s[-40:],"no height",len(v)); continue
    b=[0]*10
    for z,_ in v: b[min(9,int(10*z/h))]+=1
    print(f"{k[:34]:34s} {s.split('/')[-2][:14] if 'scans' in s else s[-16:]:14s} height {h*u/1000:5.0f} mm  crops {len(v):6d}  z {min(z for z,_ in v)*u/1000:5.1f} to {max(z for z,_ in v)*u/1000:5.1f} mm  by tenths "+" ".join("%3.0f"%(100*x/len(v)) for x in b))
