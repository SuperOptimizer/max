"""depth.py: false ink and missed ink by depth beside the sheet, and what is left when only some layers are read (deep/, pts/)"""
import glob,os,numpy as np
q=lambda a,b:a/b if b>0 else float("nan")
for n in ("n24","n96"):
    A=np.zeros((15,4)); C={}; Z={}
    S={"13 layers -6..6 (as counted)":range(1,14),"-3..3":range(4,11),"-1..3":range(6,11),"0..2":range(7,10),"beside: 4..7 to each side":[0,1,2,3,11,12,13,14]}
    for f in sorted(glob.glob("deep/*.npz")):
        k=os.path.basename(f); z=np.load("pts/"+k); d=np.load(f)
        if n not in d.files or d[n].shape[1]!=len(z["mm"]): continue
        w=k.rsplit(".",2)[1]; L=d[n].astype(np.float32); L=np.where(L>0,1/(1+np.exp(-(L-128)/16)),0); a=z["mm"].astype(float)**2; tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); h=z["hand"]
        M=np.concatenate([L[:1],(L[:-2]+L[1:-1]+L[2:])/3,L[-1:]])
        if w[0]=="R":
            for i in range(15): A[i]+=[a[tb].sum(),a[tb&(M[i]>=.5)].sum(),a[ti].sum(),a[ti&(M[i]>=.5)].sum()]
        for t,s in S.items():
            v=M[list(s)].max(0); F=(v>=.5)&tb; e=np.linspace(0,1,101); x=np.array([a[tb].sum(),a[F].sum(),a[ti].sum(),a[ti&(v>=.5)].sum(),a[ti&(v<.2)].sum()])*(w[0]=="R"); y=np.array([a[F&(h==1)].sum(),a[F&(h==2)].sum()]); C[t]=C.get(t,0)+np.concatenate([x,y])
            if w[0]=="R": u=Z.setdefault(t,[np.zeros(100),np.zeros(100)]); u[0]+=np.histogram(v[tb],e,weights=a[tb])[0]; u[1]+=np.histogram(v[ti],e,weights=a[ti])[0]
    print(n,"layer -7..7: blank ground called ink",(A[:,1]/A[:,0]).round(4)); print("     ink called ink",(A[:,3]/A[:,2]).round(3))
    for t,x in C.items():
        b,i=Z[t]; auc=(i*(np.cumsum(b)-b/2)).sum()/(i.sum()*b.sum()); fa=1-np.cumsum(b)/b.sum(); hi=1-np.cumsum(i)/i.sum(); g=[hi[np.argmax(fa<=r)] for r in (.01,.02,.04)]
        print(f"  {t}: blank called ink {q(x[1],x[0]):.4f}, ink found {q(x[3],x[2]):.3f}, missed {q(x[4],x[2]):.3f}, AUC {auc:.3f}, ink found where 1, 2, 4 % of the blank is called ink: "+" ".join("%.3f"%v for v in g)+f"; FALSE known by hand {x[5]+x[6]:.2f} mm2, hand blank {q(x[5],x[5]+x[6]):.3f}")
