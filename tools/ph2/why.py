import numpy as np,collections
L=[l.split() for l in open("mix.lst")]; N=9000; rng=np.random.default_rng(3); W=[]
for i,l in enumerate(L):
    at=np.array(l[:3],int); s=int(l[3]); um=float(l[6]); lab=l[7]; q=s-(1024 if 0 else 0); mid=at+s/2; half=1024*2.4/um/2; core=192*9.6/um/2; e=None
    if lab!="-": A=np.array(l[8:20],float).reshape(3,4) if len(l)>8 else np.eye(3,4); e=A[:,:3]@mid+A[:,3]; k=np.abs(A[:,:3]).max()
    W.append((l[4].split("/")[-2],lab.split("/")[-1],mid,half,core,e,k if lab!="-" else 1,um))
bs=collections.defaultdict(list); bl=collections.defaultdict(list)
for i,w in enumerate(W[:N]): bs[w[0]].append(i); bl[w[1]].append(i) if w[1]!="-" else None
MS={k:np.array([W[i][2] for i in v]) for k,v in bs.items()}; ML={k:np.array([W[i][5] for i in v]) for k,v in bl.items()}; HL={k:np.array([W[i][3]*W[i][6] for i in v]) for k,v in bl.items()}
free=collections.defaultdict(list); 
for i in range(N,len(W)):
    w=W[i]; d=np.abs(MS[w[0]]-w[2]).max(1).min() if w[0] in MS else 9e9; ok=d>=w[3]+w[4]*.75     # its core at least three quarters clear of a seen window along one axis
    if ok and w[1]!="-" and w[1] in ML: ok=(np.abs(ML[w[1]]-w[5]).max(1)>=(HL[w[1]]+w[4]*w[6]*.75)).all()
    if ok: free[(w[0],w[1],L[i][5]!="-")].append(i)
seen=collections.Counter((w[0],w[1],l[5]!="-") for w,l in zip(W[:N],L)); 
for k in sorted(seen,key=lambda k:-seen[k]): print(seen[k],len(free[k]),*k)
R=[]
for k in sorted(seen,key=lambda k:-seen[k]):
    s=[i for i in range(N) if (W[i][0],W[i][1],L[i][5]!="-")==k]; n=min(14,len(s),len(free[k]))
    if k[2] and k[1]=="-": R+=[("mapseen",i) for i in rng.choice(s,14,replace=False)]; continue
    if n<8: continue
    R+=[("seen",i) for i in rng.choice(s,n,replace=False)]+[("new",i) for i in rng.choice(free[k],n,replace=False)]
raw=[l for l in open("mix.lst")]
for t in ("seen","new","mapseen"): open(f"why-{t}.lst","w",newline="\n").writelines(raw[i] for u,i in R if u==t); print(t,sum(u==t for u,_ in R))
