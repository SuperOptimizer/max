"""prepres.py --reserved-read: slabs above the bar, mask and centre line to the scan's end for the scrolls read from vctomo (level 4 of up-PHercNNNN-RESERVED), slab 0's lattice kept; as prepr.py, for unwrapping only"""
import sys, json, os, numpy as np
from scipy import ndimage as nd
assert "--reserved-read" in sys.argv; O="/root/pkgres"; os.makedirs(O,exist_ok=True)
UP={   # centre lines above the bar, by eye on level-3 sections (z, y, x in voxels), 27 December; 1218: drobkov (MIT), moved
"1447":[(15200,3240,3416),(15800,3570,3490),(16400,3943,3627),(17000,4250,3500),(17600,4628,3523),(18200,4937,3578),(18800,5114,3590),(19400,5388,3684),(20000,5558,3400),(20600,5200,3800),(21200,4466,4122),(21800,4063,4218),(22400,3538,4043),(23000,3700,4000)],
    "0191":[(12608,4408,4456),(17848,4089,4520),(18344,4202,3939),(18840,4202,3939)]}
q=[p for p in json.load(open("/root/pkg/drob1218.json"))]; UP["1218"]=[(z*1.003186676-73.2030112,y,x) for z,y,x in q if z>15300]
for S in [a for a in sys.argv[1:] if a[0]!="-"]:
    C=json.load(open(f"/root/pkgin/{S}.json")); NZ,NY,NX=C["shape"]; b0=C["base"]; nz,ny,nx=map(int,open(f"/root/up-PHerc{S}-RESERVED/l4.txt").read().split()); A=np.memmap(f"/root/up-PHerc{S}-RESERVED/l4.u8","u1","r",shape=(nz,ny,nx)); low=np.loadtxt(f"/root/pkgin/{S}-umb.txt")
    m=(np.asarray(A)>=C["mask"]).astype("u1"); f=open(f"/root/pkgin/{S}-mask.bin","rb"); h=[int(v) for v in f.readline().split()[2:5]]; L=np.frombuffer(f.read(),"u1").reshape(h); k=min(h[0],C["bar"]//16-1); print(S,"mask below the bar: the same as the lower part's on",float((m[:k,:min(h[1],ny),:min(h[2],nx)]==(L[:k,:min(h[1],ny),:min(h[2],nx)]>0)).mean()))
    open(f"{O}/{S}-RESERVED-mask.bin","wb").write(b"mask 16 %d %d %d\n"%m.shape+m.tobytes()); print("papyrus above the bar",round(float(m[-(-C["bar"]//16):].sum()/m.sum()),3),"up to z",int(m.any((1,2)).nonzero()[0][-1])*16)
    R=[l for l in open(f"/root/pkgin/{S}-slabs.txt").read().splitlines() if l.split()[0]=="0"]; T=0
    for k in range(1,40):
        z=b0[0]+616*k
        if z+710>NZ: break
        q=np.asarray(A[z//16:(z+744)//16+1]).max(0); lab,c=nd.label(q>=70)
        if not c: break
        s=nd.sum(q>=70,lab,range(1,c+1)); 
        if s.max()<400: break
        y,x=np.nonzero(np.isin(lab,1+np.nonzero(s>=.02*s.max())[0])); r=[]
        for l,g,o,top in ((y.min()*16-48,(y.max()+1)*16+48,b0[1],NY),(x.min()*16-48,(x.max()+1)*16+48,b0[2],NX)):
            a=o+(int(l)-o)//154*154
            while a<0: a+=154
            r+=[a,min(-(-(int(g)-a)//32)*32,(top-a)//32*32)]
        R.append(" ".join(map(str,(k,z,*r)))); T+=int(m[z//16:(z+616)//16].sum())*4096/154**3*4*1.25
    open(f"{O}/{S}-RESERVED-slabs.txt","w",newline="\n").write("\n".join(R)+"\n"); print("\n".join(R)); print("about",int(T),"tiles")
    P=np.array([p for p in UP[S]]); z=np.arange(0,NZ+100,100); b=low[-2,0] if S!="1447" else 15100; U=np.array([[np.interp(v,low[:,0],low[:,i]) if v<=min(b,C["bar"]-100) else np.interp(v,np.r_[min(b,C["bar"]-100),P[P[:,0]>b][:,0]],np.r_[np.interp(min(b,C["bar"]-100),low[:,0],low[:,i]),P[P[:,0]>b][:,i]]) for i in (1,2)] for v in z])
    f=open(f"{O}/{S}-RESERVED-umb.txt","w",newline="\n"); np.savetxt(f,np.c_[z,U],"%.1f"); f.close(); i=np.abs(z-C["bar"]).argmin(); print("centre line round the bar",np.c_[z,U][i-3:i+4].round().tolist())
