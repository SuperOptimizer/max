"""handpic.py OUT.npz NAME=DIR ..: the hand labels of the never-taught sheets (PHerc0306B, 0343) and what nets say there as pictures for strokejudge.py pic: from ceilflat.py's SAVE files DIR/hp-SHEET.npz (every counted pixel of 9.36 um), averaged over 4 x 4 pixels, the sheets one below the other on whole squares of 4.8 mm
Keys: hand (the share of ink in the hand label), readers (their mean on its better side), each NAME; 0 where nothing is known, else 1 + 254 p. OUT.306.npz and OUT.343.npz hold a sheet alone. Reading only"""
import sys,os,numpy as np
SH=("chen306","chen343"); B=4; T=128
def pic(z,v,n):
    y,x=z["y"]//B,z["x"]//B; h,w=(-(-n[0]//B)+T-1)//T*T,(-(-n[1]//B)+T-1)//T*T; k=y*w+x; c=np.bincount(k,minlength=h*w); s=np.bincount(k,v.astype(float),minlength=h*w); q=c>=B*B/2; o=np.zeros(h*w,"u1"); o[q]=np.rint(1+254*np.clip(s[q]/c[q],0,1)); return o.reshape(h,w)
def main(out,A):
    N=dict(a.split("=",1) for a in A); P={}
    for s in SH:
        Z={n:np.load(f"{d}/hp-{s}.npz") for n,d in N.items()}; a=next(iter(Z.values())); y0,x0=a["y"].min(),a["x"].min(); size=(a["y"].max()-y0+1,a["x"].max()-x0+1); K={}
        for n,z in Z.items():
            q={"y":z["y"]-y0,"x":z["x"]-x0}; assert len(z["y"])==len(a["y"]) and (z["y"]==a["y"]).all() and (z["x"]==a["x"]).all(),(s,n,"other pixels than the first net's")
            K[n]=pic(q,z["ours"]/255.,size)
            if n==next(iter(Z)): K["hand"]=pic(q,z["ink"],size); r=max((z["readers"],z["readersr"]),key=lambda v: np.corrcoef(v,z["ink"])[0,1]); K["readers"]=pic(q,np.maximum(r-1,0)/254.,size)
        P[s]=K; np.savez_compressed(out.removesuffix(".npz")+"."+s[4:]+".npz",**K)
    w=max(k["hand"].shape[1] for k in P.values()); np.savez_compressed(out,**{n:np.concatenate([np.pad(k[n],((0,0),(0,w-k[n].shape[1]))) for k in P.values()]) for n in next(iter(P.values()))}); print("HANDPIC",{s:k["hand"].shape for s,k in P.items()},", known %.1f cm2"%(sum((k["hand"]>0).sum() for k in P.values())*(B*.000936)**2))
main(sys.argv[1],sys.argv[2:])
