"""teach.py maps KIND(va|tr) NET(v3|v4|studio) SHIFT [UNIT..] : (on the bench's machine, in /root) a teacher's maps of the slabs, by nwc's inksdk: slabs/UNIT-KIND.NET[.SHIFT].map, u8 [n][2][256][256], both layer orders, 0: not read. 17 layers about the face (moved by SHIFT) go in; each slab is first turned so that the
papyrus lies at the higher layers (brighter within 6 layers of the face, over the labelled pixels), and stands in a mosaic, 192 empty pixels from the next (studio 64).
teach.py own Q NET SHIFT : the same for the own Q cells of UNIT-tr alone (own.py), 0 elsewhere; teach.py votes Q SHIFT : from these UNIT-tr.tlab, 0 unknown, 1 blank, 2 ink, and UNIT-tr.slab, the mean of the nets (0 unknown, 1 to 255), on the pixels whose place on the face is known (reverse order, which auc shows to be the reading one)
teach.py auc SHIFT.. : the maps of the scored slabs against the labels, by unit, net and layer order"""
import sys,os,json,subprocess,tempfile,numpy as np,own as O
U=json.load(open("pack/units.json")); N=[n for n in U if U[n]["fold"]>=0]; X="/root/nwc/build/examples/inksdk"; P=dict(v3=("ink_9um@reader-v3","v3.pth"),v4=("ink_9um@reader-v4","v4.pth"),studio=("studio@softloss-20261023","studio.safetensors"))
def open_(n,k): m=len(json.load(open(f"slabs/{n}-{k}.json"))); return np.memmap(f"slabs/{n}-{k}.ct","u1","r",shape=(m,32,256,256)),np.memmap(f"slabs/{n}-{k}.lab","u1","r",shape=(m,256,256))
def up(c,l): m=l>0; w=c[:,m].astype("f4"); w=np.where(w>0,w,np.nan); a,b=np.nanmean(w[9:15]),np.nanmean(w[17:23]); return b>=a   # the papyrus at the higher layers already?
def mosaic(S,net,sh):   # S: list of [32,256,256] turned
    p=320 if net=="studio" else 448; e=(p-256)//2; G=int(np.ceil(len(S)**.5)); V=np.zeros((17,G*p,G*p),"u1"); at=[(i//G*p+e,i%G*p+e) for i in range(len(S))]; one=net=="studio"   # studio, slow: its tiles are 128 wide, and the reverse order alone is read
    for (y,x),s in zip(at,S): V[:,y:y+256,x:x+256]=s[16+sh-8:16+sh+9]
    with tempfile.TemporaryDirectory(dir="/dev/shm") as T:
        V.tofile(T+"/v.u8"); r=subprocess.run([X,"run",P[net][0],"--ckpt","w/"+P[net][1],"--vol",T+"/v.u8",*map(str,V.shape),"--out",T,"--dir","r" if one else "b"],capture_output=True,text=True)
        if r.returncode: raise SystemExit(r.stdout[-1500:]+r.stderr[-1500:])
        ok=np.fromfile(T+"/valid.u8","u1").reshape(V.shape[1:])>0; M=[np.where(ok,np.clip(np.rint(1+254*np.fromfile(f"{T}/{d}.f32","f4").reshape(V.shape[1:])),1,255),0).astype("u1") for d in (("reverse",)*2 if one else ("forward","reverse"))]
    return np.stack([np.stack([m[y:y+256,x:x+256] for m in M]) for y,x in at])
if sys.argv[1]=="maps":
    k,net,sh=sys.argv[2],sys.argv[3],int(sys.argv[4])
    for n in sys.argv[5:] or N:
        o=f"slabs/{n}-{k}.{net}.{sh}.map"
        if os.path.exists(o): continue
        ct,lab=open_(n,k); R=[]
        for b in range(0,len(ct),64): R.append(mosaic([c if up(c,l) else c[::-1] for c,l in ((np.asarray(ct[i]),np.asarray(lab[i])) for i in range(b,min(b+64,len(ct))))],net,sh))
        np.concatenate(R).tofile(o+".part"); os.rename(o+".part",o); print(n,k,net,sh,len(ct),flush=True)
elif sys.argv[1]=="own":
    q,net,sh=int(sys.argv[2]),sys.argv[3],int(sys.argv[4])
    for n in O.Z:
        ct,lab=open_(n,"tr"); o=f"slabs/{n}-tr.{net}.{sh}.map"; J=np.nonzero(O.own(n,O.cells(n,"tr"),q))[0]
        if not os.path.exists(o): np.memmap(o,"u1","w+",shape=(len(ct),2,256,256))
        m=np.memmap(o,"u1","r+",shape=(len(ct),2,256,256)); J=[i for i in J if not m[i].any()]
        for b in range(0,len(J),64): I=J[b:b+64]; m[I]=mosaic([c if up(c,l) else c[::-1] for c,l in ((np.asarray(ct[i]),np.asarray(lab[i])) for i in I)],net,sh)
        m.flush(); print(n,net,len(J),flush=True)
elif sys.argv[1]=="votes":
    q,sh=int(sys.argv[2]),int(sys.argv[3])
    for n in O.Z:
        ct,lab=open_(n,"tr"); J=np.nonzero(O.own(n,O.cells(n,"tr"),q))[0]; t=np.memmap(f"slabs/{n}-tr.tlab","u1","w+",shape=lab.shape); M={k:np.memmap(f"slabs/{n}-tr.{k}.{sh}.map","u1","r",shape=(len(ct),2,256,256))[J,1] for k in P if os.path.exists(f"slabs/{n}-tr.{k}.{sh}.map")}; t[J]=O.votes(M)*(np.asarray(lab[J])>0); t.flush(); v=np.memmap(f"slabs/{n}-tr.slab","u1","w+",shape=lab.shape); ok=np.all([M[k]>0 for k in M],0)&(np.asarray(lab[J])>0); v[J]=np.where(ok,np.mean([M[k].astype("f4") for k in M],0).round(),0); v.flush()
    print("votes of",list(M))
else:
    auc=lambda p,q:(p*(np.cumsum(q)-q/2)).sum()/max(p.sum()*q.sum(),1)
    print("net order shift ".ljust(24)+" ".join(n.rjust(6) for n in N))
    for net in P:
        for sh in map(int,sys.argv[2:]):
            for d in (0,1):
                r=[]
                for n in N:
                    f=f"slabs/{n}-va.{net}.{sh}.map"
                    if not os.path.exists(f): r.append(np.nan); continue
                    _,l=open_(n,"va"); m=np.fromfile(f,"u1").reshape(-1,2,256,256)[:,d,64:192,64:192]; l=l[:,64:192,64:192]; r.append(auc(*[np.bincount(m[(l==v)&(m>0)],minlength=256).astype(float) for v in (2,1)]))
                if np.isfinite(r).any(): print(f"{net} {('forward','reverse')[d]} {sh}".ljust(24)+" ".join(f"{v:.3f}".rjust(6) for v in r)+f"  mean {np.nanmean(r[:11]+[np.nanmean(r[11:])]):.4f}")
