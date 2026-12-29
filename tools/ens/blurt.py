"""blurt.py LIST OUT SG..: every place of LIST as a tile of its own, its whole cube read from the scan and blurred by a Gaussian of SG voxels (0: as it is; the mask's zeros stay out and stay 0): OUT/SG/SCAN/0, chunks a tile, no codec; OUT/SG.d/scans.tsv and SCAN.at for infer --at, in LIST's order"""
import sys,os,json,numpy as np; sys.path.insert(0,"/root/maxg/tools"); sys.path.insert(0,"/root/maxg/tools/ph1"); from zr import read; from unseen import place; from scipy.ndimage import gaussian_filter as gf; from multiprocessing import Pool
lst,out=sys.argv[1:3]; SG=[float(s) for s in sys.argv[3:]]
def one(j):
    n,k,s,l=j; t=l.split(); o=[int(x) for x in t[:3]]; d=int(t[3]); v=read(t[4],*o,d,d,d).astype(np.float32); m=(v>0).astype(np.float32)
    for g in SG:
        w=v if g==0 else gf(v,g,truncate=4,mode="nearest")/np.maximum(gf(m,g,truncate=4,mode="nearest"),1e-3); w=np.where(m>0,np.clip(w+(.5 if g else 0),1,255),0).astype(np.uint8); f=f"{out}/{g}/{s}/0/{k}/0"; os.makedirs(f,exist_ok=True); w.tofile(f+"/0")
if __name__=="__main__":
    J=[]; K={}; A={}
    for n,l in enumerate(open(lst)):
        t=l.split(); s=t[4].rstrip("/").removesuffix("/0").split("/")[-1]; k=K.get(s,0); K[s]=k+1; d=int(t[3]); at,c=place(l,0)[2],place(l,0)[4]; J.append((n,k,s,l)); A.setdefault((s,t[6],d),[]).append(at+c[0]-np.array(t[:3],int)+[k*d,0,0])
    for g in SG:
        os.makedirs(f"{out}/{g}.d",exist_ok=True); f=open(f"{out}/{g}.d/scans.tsv","w")
        for (s,um,d),v in A.items():
            q=f"{out}/{g}/{s}/0"; os.makedirs(q,exist_ok=True); json.dump({"zarr_format":2,"shape":[d*len(v),d,d],"chunks":[d]*3,"dtype":"|u1","compressor":None,"fill_value":0,"order":"C","filters":None,"dimension_separator":"/"},open(q+"/.zarray","w")); open(f"{out}/{g}.d/{s}.at","w").write("".join("%.4f %.4f %.4f\n"%tuple(x) for x in v)); f.write(f"{os.path.abspath(q)}\t{um}\t{s}\n")
    with Pool(5) as p: [0 for _ in p.imap_unordered(one,J,2)]
    print("BLURDONE")
