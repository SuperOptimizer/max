"""block.py OUT NAME CM0:CM1 TOP0:TOP1 [K]: on a machine beside strips/ID/maps (ID in the environment): a block of a strip K (2) times as large as the nets answer, 9.362/K um a pixel: the plain mean; the mean and each net alone with the ground's level taken off, "for the eye" (tools/flat/gain.py: median over 1 cm, two thresholds). TOP0:TOP1: cm from the strip's upper edge in the picture. The side facing the core, seen from the core"""
import sys,os,glob,json; sys.path[:0]=["strips","flat"]; W=sys.argv[3]; sys_argv=sys.argv; O,N,T=sys.argv[1],sys.argv[2],[float(v) for v in sys.argv[4].split(":")]; K=int(sys.argv[5]) if len(sys.argv)>5 else 2; ID=os.environ["ID"]
os.environ["K"]="1"; sys.argv=["clos.py",ID,O,W]; import clos,gain; sys.argv=sys_argv
import numpy as np; from PIL import Image,ImageDraw,ImageFont; from concurrent.futures import ProcessPoolExecutor
Image.MAX_IMAGE_PIXELS=None
if __name__=="__main__":
    x0,x1=(clos.cm(v) for v in clos.WIN[0]); V=np.zeros((3,clos.HP+1,x1-x0+2),"u1")
    with ProcessPoolExecutor(10) as e:
        for o,_ in e.map(clos.part,[(p,[(x0,x1)]) for p in clos.P],chunksize=2):
            for j,y,x,q in o: x-=x0; a,b=max(x,0),min(x+q.shape[2],V.shape[2]); a<b and np.maximum(V[:,y:y+q.shape[1],a:b],q[:,:,a-x:b-x],out=V[:,y:y+q.shape[1],a:b])
    y0,y1=(int(v*1e4/9.362) for v in T); m_=max(0,y0-1100); V=V[:,m_:y1+1100].copy(); y0-=m_; y1-=m_   # (1 cm round the block, for the ground's level)
    ok=V.all(0); p=(V.astype("f4")-1)/254; lo=lambda q:np.log(np.clip(q,1/508,1-1/508)/(1-np.clip(q,1/508,1-1/508))); L=lo(p); np.save(f"{O}/{N}-maps.npy",V[:,y0:y1])
    M={"mean":L.mean(0),"reader-v3":L[0],"reader-v4":L[1],"studio":L[2]}; G={"plain":np.where(ok,255*(1-np.clip((p.mean(0)-.1)/.8,0,1)),200)[y0:y1]}
    for k,x in M.items():
        m,_=gain.level(x,ok); z=x-m; md,sd=gain.whole([z[ok]]); G["eye-"+k]=np.where(ok,255*(1-gain.eye((z-md)/sd,ok)),215)[y0:y1]; print(k,"level taken off, spread %.2f, over the foot %.2f %%"%(sd,100*((G["eye-"+k]<250)&ok[y0:y1]).sum()/ok[y0:y1].sum()),flush=True)
    F=lambda n:ImageFont.load_default(n); C=1e4/9.362
    for k,g in G.items():
        g=np.ascontiguousarray(g[:,::-1]).astype("u1"); I=Image.fromarray(g); I=I.resize((I.width*K,I.height*K),Image.LANCZOS); B=Image.new("L",(I.width,I.height+130*K),255); B.paste(I,(0,64*K)); D=ImageDraw.Draw(B)
        for c in range(int(np.ceil(clos.WIN[0][0])),int(clos.WIN[0][1])+1):
            u=(V.shape[2]-1-(clos.cm(c)-x0))*K; D.line((u,48*K,u,64*K),0,3*K); 60*K<u<B.width-60*K and D.text((u,6*K),f"{c} cm",0,font=F(34*K),anchor="ma")
        t={"plain":"Mean of Reader V3, Reader V4 and Studio, as the nets gave it"}.get(k) or {"mean":"Mean of the three nets","reader-v3":"Reader V3 alone","reader-v4":"Reader V4 alone","studio":"Studio alone"}[k[4:]]+", the ground's level over 1 cm taken off and weak marks left out: for the eye only"
        D.text((12,B.height-54*K),t+". Answers of nets, not checked. Ruler: cm from the core.",0,font=F(28*K)); B.save(f"{O}/{N}-{k}.jpg",quality=88)
        for s in (1,.75,.5,.4,.3):
            q=B.resize((int(B.width*s),int(B.height*s)),Image.LANCZOS) if s<1 else B; q.save(f"{O}/small-{N}-{k}.jpg",quality=80)
            if os.path.getsize(f"{O}/small-{N}-{k}.jpg")<2.9e6: break
        print(k,B.size,os.path.getsize(f"{O}/{N}-{k}.jpg")//1000,"kB, small",q.size,flush=True)
