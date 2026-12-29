"""cuttop.py BAR MM OUTDIR BOX.tar ..: a scroll's label volumes cut in two at a height, for a judge like the prize's: taught below, asked above. BAR or BAR:END: the first z of the upper part (floor(2 N / 3) of the scan's height, as data/reserved.tsv has it for the prize's scrolls), voxels of the grid the volume lies on; END: the first z above it that has no labels any more (a slab: on the prize's scrolls the 6 mm right below their own bar, BAR:END, stay a judge). MM: without labels below it.
Written: OUTDIR/BOX.tar (all labels end at least MM and two voxels below BAR, rounded down to whole blocks of 8) and OUTDIR/HELDOUT-TOP/HELDOUT-TOP-BOX.tar (labels from BAR on, rounded up), each only where it holds a label; a box that lies wholly below goes over byte for byte. Both forms are looked at again after writing. A line a box"""
import io,json,os,sys,tarfile,numpy as np,numcodecs
NOTE="HELD OUT: this ground is the highest third of the scroll. It is kept to judge nets that were taught on the part below. Never teach a net on it."
def grid(z): return json.loads(z)["chunks"][0],numcodecs.get_codec(json.loads(z)["compressor"])
def part(T,b,lo,hi,top):
    """the tar's files with labels only at lo <= z < hi (blocks of 8); known voxels left"""
    O=[]; n=0; name=("HELDOUT-TOP-" if top else "")+b
    for k,v in T:
        d,_,f=k.partition("/"); new=name+k[len(b):]
        if d.endswith(".zarr") and f and f[0]!=".":
            q=8 if d.endswith("-c8.zarr") else 1; s,C=grid(dict(T)[d+"/.zarray"]); z=int(f.replace("/",".").split(".")[0])*s*q
            if z+s*q<=lo or z>=hi: continue
            a=np.frombuffer(C.decode(v),"u1").reshape(s,s,s)
            if z<lo or z+s*q>hi: a=a.copy(); a[:max(0,(lo-z)//q)]=0; a[max(0,(hi-z)//q):]=0; v=C.encode(a)
            if not a.any(): continue
            if q==1: n+=int((a>0).sum())
        elif f==".zattrs": v=json.dumps({**json.loads(v),**(dict(heldout=NOTE,labels_from_z=lo) if top else dict(labels_below_z=hi))}).encode()
        O.append((new,v))
    return O,n
def write(p,O):
    os.makedirs(os.path.dirname(p),exist_ok=True)
    with tarfile.open(p+".t","w") as t:
        for k,v in O: m=tarfile.TarInfo(k); m.size=len(v); t.addfile(m,io.BytesIO(v))
    os.replace(p+".t",p)
def reach(p):
    """lowest and highest z with a label in the volume of a tar"""
    a,b=1<<30,-1
    with tarfile.open(p) as t:
        F={m.name:m for m in t if m.isfile()}
        for d in {k.split("/")[0] for k in F if k.split("/")[0].endswith(".zarr")}:
            q=8 if d.endswith("-c8.zarr") else 1; s,C=grid(t.extractfile(F[d+"/.zarray"]).read())
            for k in F:
                if k.startswith(d+"/") and k.split("/")[1][0]!=".":
                    v=np.frombuffer(C.decode(t.extractfile(F[k]).read()),"u1").reshape(s,s,s).any((1,2)); z=int(k[len(d)+1:].replace("/",".").split(".")[0])*s; i=np.flatnonzero(v)
                    if len(i): a=min(a,(z+int(i[0]))*q); b=max(b,(z+int(i[-1])+1)*q)
    return a,b
def cut(bar,mm,out,tar):
    bar,end=(int(v) for v in (str(bar)+":"+str(1<<30)).split(":")[:2]); b=os.path.basename(tar)[:-4]
    with tarfile.open(tar) as t: T=[(m.name,t.extractfile(m).read()) for m in t if m.isfile()]
    A=json.loads(dict(T)[b+".zarr/.zattrs"]); low=int((bar-mm*1000/A["voxel_um"]-2)//8*8); up=-(-bar//8)*8; a,z=reach(tar); o=[]
    if z<0: return b+" no label"
    if z<=low: os.makedirs(out,exist_ok=True); p=f"{out}/{b}.tar"; open(p+".t","wb").write(open(tar,"rb").read()); os.replace(p+".t",p); return f"{b} whole, z {a}..{z}"
    for top,(l,h) in enumerate(((0,low),(up,end//8*8))):
        O,n=part(T,b,l,h,top); p=f"{out}/HELDOUT-TOP/HELDOUT-TOP-{b}.tar" if top else f"{out}/{b}.tar"
        if n: write(p,O); a,z=reach(p); assert a>=l//8*8 and z<=h,(p,a,z); o.append(f"{'top' if top else 'lower'} {n} voxels, z {a}..{z}")
    return b+" "+"; ".join(o or ["nothing left"])
if __name__=="__main__":
    for f in sys.argv[4:]: print(cut(sys.argv[1],float(sys.argv[2]),sys.argv[3],f),flush=True)
