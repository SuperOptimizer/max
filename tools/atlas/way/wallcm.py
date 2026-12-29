import sys,os,json,numpy as np,urllib.request
sys.path.insert(0,os.path.expanduser("~/max-wt/atlas/tools/atlas/way")); import way
for i in sys.argv[1:]:
    try:
        J=way.spec(i); f=f"strips/{i}/wall.npz"; os.path.exists(f) or way.get(J["url"]+"/wall.npz",f); w=np.load(f,allow_pickle=False)["wall"]>0; g=f"new/{i}/s.g.u8"; cm=(8e-4*J["um"])**2
        a=(np.memmap(g,"u1","r",shape=w.shape)>1) if os.path.exists(g) and os.path.getsize(g)==w.size else None; print(i,w.shape,"wall %.1f cm2"%(w.sum()*cm),"of read ground %.1f cm2 of %.0f"%((w&a).sum()*cm,a.sum()*cm) if a is not None else "no grades here",flush=True)
    except BaseException as e: print(i,type(e).__name__,str(e)[:120],flush=True)
