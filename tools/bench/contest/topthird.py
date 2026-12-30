"""topthird.py crop IN SCAN | back IN OUT KIT: only the reserved third of a whole strip goes on to its written face; the lower part has its ink already and stays as it is, node for node (docs/fibre.md, 15).
crop: IN/s.* (made from the kit) become IN/whole.*, and IN/s.* the rows that reach above the bar (data/reserved.tsv beside this repo's tools, by the scan's stamp in the address SCAN) with 100 more. IN/crop.json says which.
back: after the move OUT/s.* become OUT/top.*, and OUT/s.* the whole strip: above the bar what was moved, from there 400 voxels down a slow passage from the one to the other (a node whose two places lie more than 8 voxels apart takes the one or the other whole, no mean of them, and is marked if both were known), below it the strip as it was (its grades and marks as published, out of KIT). marks.json, geo-table.json and holes-left.tsv are the moved part's."""
import sys,os,re,json,subprocess,numpy as np
H0=os.path.dirname(os.path.abspath(__file__)); PASS=400.; FAR=8.
def bar(scan):
    k=re.search(r"/(\d{14})",scan)[1]
    for f in (H0+"/../../../data/reserved.tsv",H0+"/../../data/reserved.tsv"):
        if os.path.exists(f):
            for l in open(f):
                c=l.split("\t")
                if c[0]==k: assert c[2].isdigit() and c[4]=="0",l; return int(c[2])
    sys.exit("topthird: no bar for scan "+k)
def dims(f): return tuple(map(int,open(f).read().split()[:2]))
if __name__=="__main__":
    I=sys.argv[2]
    if sys.argv[1]=="crop":
        if os.path.exists(I+"/crop.json"): sys.exit(0)
        b=bar(sys.argv[3]); h,w=dims(I+"/s.txt"); X=np.memmap(I+"/s.xyz.f4","f4","r",shape=(h,w,3)); top=np.array([np.nanmax(np.append(X[r,::4,0],-1e9)) for r in range(h)])*2-.5; m=np.array([np.nanmedian(np.append(X[r,::16,0],np.nan)) if np.isfinite(X[r,::16,0]).any() else np.nan for r in range(h)]); y=np.nonzero(np.isfinite(m))[0]; down=np.polyfit(y,m[y],1)[0]<0
        k=np.nonzero(top>=b)[0]; assert len(k),"nothing of the strip lies above the bar"; r0,r1=(0,min(int(k.max())+101,h)) if down else (max(int(k.min())-100,0)//64*64,h); tx=open(I+"/s.txt").read().split()[2:]; E=[f[2:] for f in os.listdir(I) if re.fullmatch(r"s\.\w+\.u8",f)]
        for e in ["xyz.f4",*E]:
            os.rename(f"{I}/s.{e}",f"{I}/whole.{e}"); a=np.memmap(f"{I}/whole.{e}","f4" if e=="xyz.f4" else "u1","r",shape=(h,w,3) if e=="xyz.f4" else (h,w))
            with open(f"{I}/s.{e}","wb") as f:
                for r in range(r0,r1,64): np.ascontiguousarray(a[r:min(r+64,r1)]).tofile(f)
        t=np.fromfile(I+"/thick.f4","<f4").reshape(-(-h//64),-(-w//64),2)[r0//64:-(-r1//64)]; os.path.islink(I+"/thick.f4") and os.remove(I+"/thick.f4"); t.tofile(I+"/thick.f4"); os.rename(I+"/s.txt",I+"/whole.txt"); open(I+"/s.txt","w").write(" ".join(map(str,(r1-r0,w,*tx)))+"\n")
        json.dump(dict(bar=b,rows=[r0,r1],of=h,columns=w),open(I+"/crop.tmp","w")); os.rename(I+"/crop.tmp",I+"/crop.json"); print("rows",r0,"to",r1,"of",h,"reach above",b)
    else:
        O,KIT=sys.argv[3:5]; J=json.load(open(I+"/crop.json")); (r0,r1),h,w,b=J["rows"],J["of"],J["columns"],J["bar"]
        if not os.path.exists(O+"/top.txt"): [os.rename(f"{O}/s.{e}",f"{O}/top.{e}") for e in ("xyz.f4","g.u8","moved.u8","state.u8","ct.u8","rim.u8","imp.u8","air.u8","txt")]
        for e in ("g","imp"): subprocess.run(["zstd","-d","-q","-f",f"{KIT}/s.{e}.u8.zst","-o",f"{I}/said.{e}.u8"],check=True)
        M=lambda f,t="u1",*c: np.memmap(f,t,"r",shape=(*( (r1-r0,w) if "/top." in f else (h,w)),*c)); X,Y=M(I+"/whole.xyz.f4","f4",3),M(O+"/top.xyz.f4","f4",3); old=dict(g=M(I+"/said.g.u8"),imp=M(I+"/said.imp.u8"),ct=M(I+"/whole.ct.u8"),rim=M(I+"/whole.rim.u8"),air=M(I+"/whole.air.u8")); new={e:M(f"{O}/top.{e}.u8") for e in ("g","imp","ct","rim","air","moved","state")}; F={e:open(f"{O}/s.{e}.tmp","wb") for e in ("xyz.f4",*(k+".u8" for k in new))}; same=0
        for r in range(0,h,64):
            s=slice(r,min(r+64,h)); x=np.asarray(X[s]); a,c=max(s.start,r0),min(s.stop,r1); y=np.full_like(x,np.nan); k=slice(a-r0,c-r0); q=slice(a-r,c-r)
            if a<c: y[q]=Y[k]
            z=np.where(np.isfinite(x[...,0]),x[...,0],y[...,0])*2-.5; v=np.clip((np.nan_to_num(z,nan=-1e9)-(b-PASS))/PASS,0,1).astype("f4")
            R=np.arange(s.start,s.stop); v[(R>=r1-1)&(r1<h)|(R<=r0)&(r0>0)]=0   # no passage outside the rows that were cut out: nothing moved lies there to pass to
            up=v>=.5; both=np.isfinite(x[...,0])&np.isfinite(y[...,0]); far=both&(v>0)&(v<1)&(2*np.linalg.norm(y-x,axis=-1)>FAR); vm=np.where(far,up,v).astype("f4")[...,None]   # laid anew on another sheet: the one place or the other, never halfway
            o=np.where(both[...,None],(1-vm)*x+vm*y,np.where(up[...,None],y,x)).astype("f4"); o[v==0]=x[v==0]; same+=int((v==0).sum()); o.tofile(F["xyz.f4"]); d=32*np.linalg.norm(o-x,axis=-1)
            for e in new:
                n=np.zeros(x.shape[:2],"u1")
                if a<c: n[q]=new[e][k]
                if e=="moved": u=np.where(np.isfinite(d)&(n<255),np.minimum(np.rint(np.nan_to_num(d)),254),np.where(np.isfinite(o[...,0]),255,0)); u=np.where(v==0,0,u)
                elif e=="state": u=np.where(up,n,np.where((v>0)&(d>=8),1,0))
                else: u=np.where(up,n,np.asarray(old[e][s]))
                if e=="g": u=np.where(np.isfinite(o[...,0]),np.maximum(u,1),0); u=np.where((~up&(np.asarray(old["air"][s])>0)|far&up&(np.asarray(old["g"][s])>1))&(u>1),1,u)   # the kit's grades are from before airdown.py, which lowers them in s.g0 alone
                u.astype("u1").tofile(F[e+".u8"])
        for e,f in F.items(): f.close(); os.rename(f"{O}/s.{e}.tmp",f"{O}/s.{e}")
        open(O+"/s.txt","w").write(open(I+"/whole.txt").read()); json.dump({**J,"passage_voxels":PASS,"nodes_untouched":same},open(O+"/crop.json","w")); g,o=np.memmap(O+"/s.g.u8","u1","r",shape=(h,w)),np.memmap(O+"/s.xyz.f4","f4","r",shape=(h,w,3)); bad=sum(int(((np.asarray(g[r:r+64])>0)!=np.isfinite(o[r:r+64,:,0])).sum()) for r in range(0,h,64)); print("the whole strip again:",h,"x",w,"| nodes untouched",same,"| grade and place at odds",bad); sys.exit(bad>0)
