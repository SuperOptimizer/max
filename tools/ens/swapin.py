"""swapin.py: ATLAS' stretched volumes (/root/lab/s/set) take the place of the raw ones (/root/lab/set -> /root/lab/raw/set), each checked first: the same chunks, unknown and blank by place as they were, the stretch exact on eight chunks, a tenth or more at 0"""
import os,sys,glob,numpy as np
sys.path[:0]=["/root/maxf/tools","/root/maxf/tools/ph2"]
from softmap import table
from levels import look,row
from numcodecs import get_codec
import json
os.makedirs("/root/lab/raw/set",exist_ok=True); r=np.random.default_rng(5); ok=0
for t in sorted(glob.glob("/root/lab/s/set/*.zarr.txt")):
    s=t[:-4]; n=os.path.basename(s); a="/root/lab/set/"+n; lv=[x.split()[1:] for x in open("/root/lab/LEVELS")] if False else (.26,.71); T=table(*lv); A,B=set(os.listdir(a)),set(os.listdir(s)); C=get_codec(json.load(open(a+"/.zarray"))["compressor"]); F=sorted(x for x in A if x[0].isdigit()); rd=lambda d,f: np.frombuffer(C.decode(open(d+"/"+f,"rb").read()),np.uint8)
    good=A-{".zattrs"}==B-{".zattrs"} and all((T[rd(a,F[i])]==rd(s,F[i])).all() for i in r.permutation(len(F))[:8]); _,z,o,h,_=row(look(s))
    if not good or z<.1: print("NOT TAKEN",n,good,round(z,3)); continue
    if os.path.exists(a+"/.zattrs"): os.system(f"cp {a}/.zattrs {s}/")
    os.rename(a,"/root/lab/raw/set/"+n); os.rename(s,a); ok+=1; print(f"{n}: {len(F)} chunks; at 0 {z:.2f}, over .5 {o:.3f}, over .9 {h:.3f}")
print("SWAPPED",ok)
