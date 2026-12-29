"""shiftm.py ID URL: on a machine: all map files of a strip as means over 6 x 6 pixels (56 um), the three nets apart: fine/ID-56.npy"""
import sys,os,io,time,json,numpy as np,pyarrow.parquet as pq,urllib.request as U; from concurrent.futures import ProcessPoolExecutor
I,B=sys.argv[1:3]; J=json.load(open(f"new/{I}/d/strip.json")); f=8*J["um"]/9.362; HP,WP=int(J["h"]*f)+8,int(J["w"]*f)+8; N=("v3","v4","st")
def one(n):
    p=f"strips/{I}/maps/{n}"
    if os.path.exists(p): s=p
    else:
        for t in range(8):
            try: s=io.BytesIO(U.urlopen(U.Request(f"{B}/{n}",headers={"User-Agent":"python"}),timeout=90).read()); break
            except OSError: time.sleep(2+3*t)
    t=pq.read_table(s,columns=["top","left","width","height"]+[k+"_core" for k in N]); T,L,W,H=(t.column(k).to_numpy() for k in ("top","left","width","height")); o=[]
    for i in range(len(T)):
        V=np.stack([np.frombuffer(t.column(k+"_core")[i].as_buffer(),"u1").reshape(H[i],W[i]) for k in N]); y,x=int(T[i]),int(L[i]); a,b=-(-y//6)*6,-(-x//6)*6; c,d=(y+H[i])//6*6,(x+W[i])//6*6; q=V[:,a-y:c-y,b-x:d-x].reshape(3,(c-a)//6,6,(d-b)//6,6); e=(q>0).all((0,2,4)); o.append((a//6,b//6,np.where(e,q.mean((2,4)),0).round().astype("u1")))
    return o
if __name__=="__main__":
    A=np.zeros((3,HP//6+1,WP//6+1),"u1"); n=0
    with ProcessPoolExecutor(14) as e:
        for o in e.map(one,open("names.txt").read().split(),chunksize=2):
            n+=1
            for y,x,q in o: h=min(q.shape[1],A.shape[1]-y); w=min(q.shape[2],A.shape[2]-x); np.maximum(A[:,y:y+h,x:x+w],q[:,:h,:w],out=A[:,y:y+h,x:x+w])
    np.save(f"fine/{I}-56.npy",A); print(n,"files",A.shape,"read %.3f"%(A.min(0)>0).mean())
