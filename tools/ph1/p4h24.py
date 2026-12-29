"""p4h24.py: the shards of Paris 4's 2.4 um level that infer reads for the four p4h boxes, into a folder of their own (/root/p4h24/0), where no training list looks: held out for good"""
import sys,os,itertools; sys.argv=["x","0"]; import numpy as np
from concurrent.futures import ThreadPoolExecutor
src=open("/root/ph1/fetch1.py").read().split("N=int(sys.argv[1])")[0].replace('get(D+"zarr.json"','0 and get(D+"zarr.json"').replace('get(S+"zarr.json"','0 and get(S+"zarr.json"'); exec(src)
O2="/root/p4h24/0/"; get(D+"zarr.json",O2+"zarr.json"); W=set()
for l in open("/root/ph/data/p4h-boxes.tsv"):
    o=np.array([int(float(v)) for v in l.split("\t")[1:4]])-8; lo=((o//192)*192-32)*4-32; hi=(((o+340+191)//192)*192+32)*4+32
    W|=set(itertools.product(*[range(a//1024,(b-1)//1024+1) for a,b in zip(lo,hi)]))
print(len(W),"shards"); 
with ThreadPoolExecutor(8) as ex: r=list(ex.map(lambda k:get(D+"c/%d/%d/%d"%k,O2+"c/%d/%d/%d"%k),sorted(W)))
print(sum(r),"held,",B[0]/1e9,"GB P4HDONE")
