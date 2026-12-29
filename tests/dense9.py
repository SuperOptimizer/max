"""dense9.py DIR: a coarse scan of 8.64 um whose ink is known in closed form (balls), another net's windows of it (infer --raw's form), and a list: does teach.py and first24 --look bring the map to the crop's own places, turned and stretched as it is, beside the same ink as labels?"""
import sys,os,json,numpy as np; H=os.path.dirname(os.path.abspath(__file__)); d=sys.argv[1]; um=8.64; N=480; S=9.6/um; r=np.random.default_rng(1)
B=r.uniform(60,N-60,(60,3)); R=r.uniform(14,30,60)
def ink(z,y,x):
    o=np.zeros(np.broadcast_shapes(z.shape,y.shape,x.shape),bool)
    for b,q in zip(B,R): o|=(z-b[0])**2+(y-b[1])**2+(x-b[2])**2<q*q
    return o
def zarr(p,v,c=160):
    os.makedirs(p,exist_ok=True); json.dump(dict(zarr_format=2,shape=v.shape,chunks=[c]*3,dtype="|u1",compressor=None,fill_value=0,order="C",filters=None,dimension_separator="/"),open(p+"/.zarray","w"))
    for k in np.ndindex(*(s//c for s in v.shape)): os.makedirs(f"{p}/{k[0]}/{k[1]}",exist_ok=True); v[tuple(slice(i*c,i*c+c) for i in k)].tofile(f"{p}/%d/%d/%d"%k)
g=np.ogrid[:N,:N,:N]; I=ink(*g); ct=np.clip(110+40*np.sin(g[1]/5)+r.normal(0,4,(N,N,N)),1,255).astype(np.uint8); ct[:, :, :70]=0; zarr(d+"/ct.zarr/0",ct); lab=np.where(I,255,1).astype(np.uint8); zarr(d+"/lab.zarr",lab)
os.makedirs(d+"/raw/"+os.path.basename(d),exist_ok=True); t=open(f"{d}/raw/{os.path.basename(d)}/windows.tsv","w")
for i,o in enumerate(([20.25,30.5,40.],[150.75,160.,120.5])):
    q=[o[a]+np.arange(256)*S for a in range(3)]; w=np.where(ink(q[0][:,None,None],q[1][None,:,None],q[2][None,None]),240,40).astype(np.uint8); w.tofile(f"{d}/raw/{os.path.basename(d)}/{i}.0.0.u8"); t.write("%d\t0\t0\t%.2f\t%.2f\t%.2f\t0\t1\t0\t0\n"%(i,*o))
os.makedirs(d+"/at",exist_ok=True); open(d+"/at/scans.tsv","w").write(f"{d}/ct.zarr/0\t{um}\t{os.path.basename(d)}\n")
open(d+"/map","w").write("48 48 48 384 %s %s %s -\n"%(d+"/ct.zarr/0",f"{d}/t/{os.path.basename(d)}.zarr/0",um)*4); open(d+"/both","w").write("48 48 48 384 %s %s %s %s 1 0 0 0 0 1 0 0 0 0 1 0\n"%(d+"/ct.zarr/0",f"{d}/t/{os.path.basename(d)}.zarr/0",um,d+"/lab.zarr")*4); open(d+"/blocks","w").write("48 48 48 384 %s - %s %s 1 0 0 0 0 1 0 0 0 0 1 0\n"%(d+"/ct.zarr/0",um,d+"/lab.zarr")*4); open(d+"/hold","w").write("9000 9000 9000 9100 9100 9100 9.6 nothing\n")
