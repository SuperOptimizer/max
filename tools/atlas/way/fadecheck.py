"""fadecheck.py DIR OLDURL: on a machine, map files with rims in DIR/maps: are the pieces' own grounds as the public ones of the same names (OLDURL/maps/NAME); fade.py over them; the step at the joins before and after, each net"""
import sys,os,glob,io,time,urllib.request,numpy as np,pyarrow.parquet as pq; sys.path.insert(0,"/root/a80a/fadetest/tools/atlas"); import fade
if __name__=="__main__":
    D,U=sys.argv[1:3]; F=sorted(glob.glob(D+"/maps/*.parquet")); K=("v3_core","v4_core","st_core"); b0=b1=0; n={k:[0,0,0] for k in K}
    for f in F:
        b=urllib.request.urlopen(urllib.request.Request(f"{U}/maps/{os.path.basename(f)}",headers={"User-Agent":"python"}),timeout=60).read(); b0+=len(b); b1+=os.path.getsize(f); a=pq.read_table(io.BytesIO(b),columns=["id",*K]).to_pylist(); c={r["id"]:r for r in pq.read_table(f,columns=["id",*K]).to_pylist()}; assert len(a)==len(c)
        for r in a:
            for k in K: p,q=(np.frombuffer(x[k],"u1").astype(int) for x in (r,c[r["id"]])); assert p.shape==q.shape and ((p>0)==(q>0)).all(); d=np.abs(p-q); n[k][0]+=d.size; n[k][1]+=int((d>0).sum()); n[k][2]=max(n[k][2],int(d.max()))
    print(len(F),"files; %.1f MB before, %.1f MB with rims (x %.2f)"%(b0/1e6,b1/1e6,b1/b0)); print("own ground against the public maps: share of pixels that differ, greatest difference:",{k:("%.4f"%(v[1]/v[0]),v[2]) for k,v in n.items()})
    t=time.time(); r=fade.main(D+"/maps",D+"/faded",6); print("faded",r,"%.0f s"%(time.time()-t)); a,b=fade.jumps(D+"/maps"),fade.jumps(D+"/faded")
    for k in K: print("%s  at the joins %.2f -> %.2f; beside them %.2f -> %.2f; %d pixels"%(k,a[k][0],b[k][0],a[k][1],b[k][1],a[k][2]))
