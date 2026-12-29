# pics.py: the patches of pick.py laid flat (local plane), three views side by side: the hand's label, the teachers' mean (stretched), our net's answer, all on the same points; the scan's own grey under them as a fourth
import os,sys,json,ctypes,numpy as np
from numcodecs import get_codec
from PIL import Image,ImageDraw
W="/root/wit/"; CC=get_codec(dict(id="zstd",level=3))
def sample(d,p):   # u8 zarr v2 at points (nearest)
    a=json.load(open(d+"/.zarray")); n=np.array(a["chunks"]); q=np.floor(p).astype(int); c=q//n; o=np.zeros(len(p),np.float32); sep=a.get("dimension_separator",".")
    for k in np.unique(c,axis=0):
        m=(c==k).all(1); f=d+"/"+sep.join(map(str,k))
        if not os.path.exists(f): continue
        b=open(f,"rb").read(); v=np.frombuffer(CC.decode(b) if a["compressor"] else b,np.uint8).reshape(n); r=q[m]-k*n; o[m]=v[r[:,0],r[:,1],r[:,2]]
    return o
for name,um in (("0814",9.362),("1447",8.64)):
    rows=[]
    for i in range(3):
        z=np.load(f"{W}pic-{name}-{i}.npz"); s=z["s"].astype(float); h=z["hand"].astype(int); t=z["teach"].astype(int); net=sample(f"{W}pic-{name}-map",s)/255
        c=s.mean(0); u,d,v=np.linalg.svd((s-c)[::max(1,len(s)//200000)],full_matrices=False); e1,e2=v[0],v[1]
        ez=np.array([1.,0,0]); e2=ez-ez@v[2]*v[2]; e2/=np.linalg.norm(e2); e1=np.cross(v[2],e2)   # z of the scan upright
        x,y=(s-c)@e1,(s-c)@e2; px=2.; X=np.round((x-x.min())/px).astype(int); Y=np.round((y-y.min())/px).astype(int); H,Wd=Y.max()+1,X.max()+1
        def lay(val,ok):
            S=np.zeros((H,Wd)); N=np.zeros((H,Wd)); np.add.at(S,(Y[ok],X[ok]),val[ok]); np.add.at(N,(Y[ok],X[ok]),1); g=np.full((H,Wd),.5); g[N>0]=S[N>0]/N[N>0]; im=np.stack([1-g]*3,-1); im[N==0]=(.80,.86,.93); return im,g,N
        hv=np.where(h==2,0,(h-1)/254); tv=np.where(t==2,0,(t-1)/254); A=lay(hv,h>0); B=lay(tv,t>0); C=lay(net,np.ones(len(s),bool)); k=(A[2]>0)&(B[2]>0)
        def auc(a,b,m):
            a,b=a[m],b[m]; p=b>.5
            if p.sum()<50 or (~p).sum()<50: return float("nan")
            r=np.argsort(np.argsort(a)); return (r[p].mean()-(p.sum()-1)/2)/(~p).sum()
        g=[auc(C[1],A[1],A[2]>0),auc(B[1],A[1],k),auc(C[1],A[1],k)]
        print(name,i,"points",len(s),"pixels",(A[2]>0).sum(),"| our net against the hand %.3f; on ground all three know: teachers %.3f, our net %.3f"%tuple(g),"| ink by hand %.2f; net's mean on it %.2f, on blank %.2f; teachers' %.2f %.2f"%((hv>.5).mean(),C[1][(A[2]>0)&(A[1]>.5)].mean(),C[1][(A[2]>0)&(A[1]<=.5)].mean(),B[1][k&(A[1]>.5)].mean(),B[1][k&(A[1]<=.5)].mean()))
        rows.append((i,g,[q[0][::-1] for q in (A,B,C)],um*px/1000))
    sc=3; pad=14; wd=max(sum(q.shape[1]*sc+pad for q in r[2]) for r in rows)+pad; ht=sum(r[2][0].shape[0]*sc+46 for r in rows)+30; I=Image.new("RGB",(wd,ht),"white"); D=ImageDraw.Draw(I); y=6; D.text((pad,y),f"PHerc{name}: hand | teachers' mean | our net. Dark = ink; blue = not labelled",fill="black"); y+=22
    for i,g,Q,mm in rows:
        D.text((pad,y),"patch %d: our net against the hand %.2f; where all know: teachers %.2f, our net %.2f; bar 1 mm"%(i,*g),fill="black"); y+=16; x=pad
        for q in Q: I.paste(Image.fromarray((np.clip(q,0,1)*255).astype(np.uint8)).resize((q.shape[1]*sc,q.shape[0]*sc),Image.NEAREST),(x,y)); x+=q.shape[1]*sc+pad
        D.line((pad,y+Q[0].shape[0]*sc+6,pad+int(1/mm*sc),y+Q[0].shape[0]*sc+6),fill="black",width=3); y+=Q[0].shape[0]*sc+30
    I.save(f"{W}pic-{name}.png"); print(I.size)
