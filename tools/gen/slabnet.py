"""slabnet.py ARM [options]: the bench's trainings on slabs (tools/gen/slabs.py), a throwaway test in torch; nothing of it is the product's. For each fold: a net with a 3D front (two convolutions that take 16 layers down to 3) and a 2D U-Net behind, trained on windows of the slabs of the units the fold keeps, scored
on the middle 128 x 128 pixels of every scored slab: runs/ARM-fF/val-STEP.bin in src/train.c's form (tools/gen/score.py), .e2 .e3 .e4 the longer averages (R = 30, 9, 3 beside 99)."""
import sys,os,json,time,math,threading,queue,argparse,numpy as np,own as OW,torch,torch.nn as nn,torch.nn.functional as F
a=argparse.ArgumentParser(); A=a.add_argument
A("arm"); A("--folds",default="0,1,2"); A("--seed",type=int,default=1); A("--steps",type=int,default=4000); A("--batch",type=int,default=64); A("--P",type=int,default=128); A("--lr",type=float,default=1e-3); A("--flat",type=float,default=.5); A("--w",type=int,default=32)
A("--mix",default="equal"); A("--cells",type=float,default=1); A("--units",default=""); A("--grey",type=float,default=1); A("--look",type=float,default=1); A("--geo",type=float,default=1); A("--smooth",type=float,default=0); A("--dice",type=float,default=1); A("--gin",type=float,default=0); A("--fnoise",type=float,default=0); A("--drop",type=float,default=0)
A("--eq",type=int,default=0); A("--q8",type=int,default=0); A("--own",type=int,default=0); A("--dro",type=float,default=0); A("--norm",default="gn"); A("--wd",type=float,default=.01); A("--feed",type=int,default=0); A("--slabs",default="slabs"); A("--pack",default="pack"); A("--runs",default="sruns"); A("--save",type=int,default=1); A("--cf",type=int,default=0); A("--vox",type=int,default=0); A("--say",type=int,default=500); A("--prof",type=int,default=0); A("--evals",type=int,default=0); A("--jit",type=int,default=2); A("--own-kind",dest="okind",default="hand"); A("--own-share",dest="oshare",type=float,default=1); A("--draw",default=""); A("--split",type=int,default=1); A("--total",type=int,default=1200); A("--again",default=""); A("--with",dest="more",default=""); A("--tta",type=int,default=1)
a=a.parse_args(); U=json.load(open(a.pack+"/units.json")); N=[n for n in U if U[n]["fold"]>=0]; dev="cuda"; torch.backends.cudnn.benchmark=True; torch.backends.cuda.matmul.allow_tf32=True
PH=dict(zip("0841 0814 0139 0009b 1667 p4 0500p2 0846a 0846b 1447 0172".split(),[3.18,2.12,5.46,.80,1.07,8.07,.43,.49,.33,.16,6.43])); PH.update({f"frag{i}":.375 for i in (1,2,3,4)})
def load(n,k):
    p=f"{a.slabs}/{n}-{k}"; J=json.load(open(p+".json")); m=len(J); return np.memmap(p+(".c8" if a.q8 else ".ct"),"u1","r",shape=(m,32,256,256)),np.memmap(p+".lab","u1","r",shape=(m,256,256)),np.array(J)
VA={n:load(n,"va") for n in (N if not a.cf else [n for n in U if U[n]["fold"]<0])}; TR={n:load(n,"tr") for n in N} if not a.again else {}
class Act(nn.Module):
    def __init__(s,c): super().__init__(); s.n=nn.GroupNorm(8 if a.norm=="gn" else c,c) if a.norm!="bn" else nn.BatchNorm2d(c)
    def forward(s,x): return F.silu(s.n(x))
def fn(x,tr):
    if not tr or not (a.fnoise or a.drop): return x
    sh=(x.shape[0],x.shape[1])+(1,)*(x.dim()-2)
    if a.fnoise: al=(1+a.fnoise*torch.randn(sh,device=x.device)).clamp(min=.1); be=(1+a.fnoise*torch.randn(sh,device=x.device)).clamp(min=.1); mu=x.mean(tuple(range(2,x.dim())),keepdim=True); x=al*x+(be-al)*mu
    if a.drop: x=x*(torch.rand(sh,device=x.device)>=a.drop)/(1-a.drop)
    return x
class Res(nn.Module):
    def __init__(s,c): super().__init__(); s.a,s.b=Act(c),Act(c); s.p,s.q=nn.Conv2d(c,c,3,padding=1),nn.Conv2d(c,c,3,padding=1)
    def forward(s,x): return x+s.q(s.b(s.p(s.a(x))))
class Net(nn.Module):
    def __init__(s,w):
        super().__init__(); W=[w,2*w,3*w,4*w,6*w]; g=lambda c:nn.GroupNorm(8,c)
        s.s1=nn.Conv3d(1,32,(8,5,5),(4,2,2),(0,2,2)); s.s2=nn.Sequential(g(32),nn.SiLU(),nn.Conv3d(32,32,3,padding=1)); s.s3=nn.Sequential(g(32),nn.SiLU())   # 16 layers -> 3, from there on at 19.2 um
        s.i=nn.Conv2d(96,W[0],1); s.d=nn.ModuleList([nn.Sequential(Res(c),Res(c)) for c in W]); s.dn=nn.ModuleList([nn.Conv2d(W[i],W[i+1],2,2) for i in range(4)]); s.up=nn.ModuleList([nn.Conv2d(W[i+1],W[i]*4,1) for i in range(4)]); s.m=nn.ModuleList([nn.Conv2d(2*W[i],W[i],1) for i in range(4)]); s.u=nn.ModuleList([Res(W[i]) for i in range(4)]); s.o=nn.Sequential(Act(W[0]),nn.Conv2d(W[0],4,1),nn.PixelShuffle(2))
    def forward(s,x):
        t=s.training; h=fn(s.s2(fn(s.s1(x[:,None]),t)),t); h=s.s3(h); h=fn(s.i(h.flatten(1,2)),t); e=[]
        for i in range(5):
            h=s.d[i](h if i==0 else s.dn[i-1](h))
            if i<2: h=fn(h,t)
            e.append(h)
        for i in (3,2,1,0): h=s.u[i](s.m[i](torch.cat([F.pixel_shuffle(s.up[i](h),2),e[i]],1)))
        return s.o(h)[:,0]
def gk(s): r=int(3*s+1); k=torch.exp(-.5*(torch.arange(-r,r+1,device=dev)/s)**2); return k/k.sum()
K=[gk(s) for s in (.7,1.33,2.6)]
def blur(x,k):   # along the layers and both sides
    k=k.to(x.dtype); r=len(k)//2; B,D,H,W=x.shape; y=F.conv2d(F.pad(x.reshape(B,1,D,H*W),(0,0,r,r),mode="replicate"),k[None,None,:,None]).view(B*D,1,H,W)
    y=F.conv2d(F.pad(y,(r,r,0,0),mode="replicate"),k[None,None,None]); return F.conv2d(F.pad(y,(0,0,r,r),mode="replicate"),k[None,None,:,None]).view(B,D,H,W)
def ranks(u):   # u8 [B,...] -> its own even ranks (counted on a third of it), 0 stays 0
    B=len(u); f=u.reshape(B,-1).long(); q=f[:,::3]; h=torch.zeros(B,256,device=u.device).scatter_add_(1,q,torch.ones_like(q,dtype=torch.float32)); h[:,0]=0; c=(h.cumsum(1)-h/2)/h.sum(1,keepdim=True).clamp(min=1); return c.gather(1,f).view(u.shape)
def std(x,m):   # by the mean and spread of what is scan, on every other pixel
    y,k=x[:,:,::2,::2].float(),m[:,:,::2,::2].float(); n=k.sum((1,2,3),keepdim=True).clamp(min=1); mu=(y*k).sum((1,2,3),keepdim=True)/n; sd=(((y-mu)**2*k).sum((1,2,3),keepdim=True)/n).sqrt().clamp(min=1e-3); return (x-mu.to(x.dtype))*(1/sd).to(x.dtype)*m
def look(x,m):   # one look for all, from the slab itself
    if a.eq in (2,3): b=x; g=[]; [g.append(b) or (b:=blur(b,k)) for k in K]; bs=[g[0]-g[1],g[1]-g[2],g[2]-b]; t=(.35,.33,.4); x=b+sum(d*(t[i]/(d.std((1,2,3),keepdim=True)+1e-3)).clamp(1/3,3) for i,d in enumerate(bs))
    if a.eq in (1,2): lo,hi=x.amin((1,2,3),keepdim=True),x.amax((1,2,3),keepdim=True); x=ranks((1+254*(x-lo)/(hi-lo+1e-6)).byte()*m.byte())
    return std(x,m)
@torch.no_grad()
def prep(u,L,tr,Q,gen):   # u8 slabs [B,32,S,S] -> the net's input [B,16,P,P]
    P=a.P; B=len(u); x=u.half()/255
    r=lambda *s:torch.rand(*s,device=dev,generator=gen)
    e4=lambda:r(B,1,1,1).half()
    if tr:
        th=(r(B)*2-1)*math.pi/12*a.geo; sc=1.15**((r(B)*2-1)*a.geo); asp=1.07**((r(B)*2-1)*a.geo); S=u.shape[-1]; c,s=torch.cos(th)*sc,torch.sin(th)*sc; z=torch.zeros_like(c); M=torch.stack([torch.stack([c*asp,-s,z],1),torch.stack([s,c/asp,z],1)],1)*(P/S); G=F.affine_grid(M,(B,1,P,P),align_corners=False)
        o=8-a.jit+torch.randint(0,2*a.jit+1,(1,),generator=gen,device=dev).item(); x=F.grid_sample(x[:,o:o+16],G.half(),mode="bilinear",align_corners=False); L=F.grid_sample(L.float()[:,None],G,mode="nearest",align_corners=False)[:,0].byte()
        f=r(4); x,L=(x.flip(2),L.flip(1)) if f[0]<.5 else (x,L); x,L=(x.flip(3),L.flip(2)) if f[1]<.5 else (x,L); x,L=(x.transpose(2,3),L.transpose(1,2)) if f[2]<.5 else (x,L)
        k=r(B,1,1,1)<.5; x=torch.where(k,x.flip(1),x)
    else: x=x[:,8:24]
    m=(x>.5/255).to(x.dtype); x=look(x.float(),m.float()).half() if a.eq else std(x,m)
    if tr and a.gin:
        x=x.float(); m=m.float()
        g=x.reshape(1,B,*x.shape[1:]); ci=1
        for l in range(4):
            co=2 if l<3 else 1; w=torch.randn(B*co,ci,3,3,3,device=dev,generator=gen)/27**.5; one=(r(B)<.5).repeat_interleave(co).view(-1,1,1,1,1); w1=torch.zeros_like(w); w1[:,:,1,1,1]=w[:,:,1,1,1]*27**.5; g=F.conv3d(g,torch.where(one,w1,w),(r(B*co)-.5),padding=1,groups=B); g=F.leaky_relu(g,.01) if l<3 else g; ci=co
        g=g[0]; al=r(B,1,1,1); y=std(al*std(g,m)+(1-al)*x,m); x=torch.where(r(B,1,1,1)<a.gin,y,x).half(); m=m.half()
    A=a.grey
    if tr and A>0:
        pf=max(A,1); on=lambda p:(e4()<p*pf).half(); pm=lambda:e4()*2-1; b0=x; g=[]
        for k in K: g.append(b0); b0=blur(b0,k)
        b=on(.6)*A*(-1.2+1.7*e4()); x=b0+torch.exp(b)*(g[0]-g[1])+torch.exp(.5*b)*(g[1]-g[2])+torch.exp(.15*b)*(g[2]-b0); x=std(x,m)
        if a.look and Q is not None:   # another unit's greys by rank
            j=torch.randint(0,len(Q),(B,),generator=gen,device=dev); lo,hi=-4.,4.; q=ranks((1+254*((x-lo)/(hi-lo)).clamp(0,1)).byte()*m.byte()); v=Q[j].gather(1,(q.view(B,-1)*255).long()).view(x.shape).half(); t=(on(.4)*A*(.2+.7*e4())).clamp(max=1); x=std((1-t)*x+t*v,m)
        y=torch.sigmoid(x*1.2); y=y**(1.6**(on(.6)*A*pm()))+on(.6)*(.07*A*pm()*torch.sin(math.pi*y)+.03*A*pm()*torch.sin(2*math.pi*y)); x=std(y,m) ; ax=torch.linspace(-1,1,x.shape[-1],device=dev).half(); d=on(.4)*A; x=x*(1+d*.12*(pm()*ax.view(1,1,1,-1)+pm()*ax.view(1,1,-1,1)))
        nz=torch.randn(x.shape,device=dev,generator=gen,dtype=torch.half); c=r(1).item(); nz=nz if c<.5 else std(blur(nz,K[0 if c<.75 else 1]),torch.ones_like(m)); x=x+on(.5)*A*.35*e4()*nz; x=x*(1+.25*pm())+.3*pm()
    return (x*m).float(),L
def main(f):
    torch.manual_seed(1000*a.seed+f); gen=torch.Generator(device=dev).manual_seed(77*a.seed+f); rg=np.random.default_rng([a.seed,f]); T={}
    dr=None; SOFT=set()
    if a.draw:   # how many scrolls: from the six (of split --split) of the fold's that hold 400 cells, the first three (a), the other three (b), all six (ab); or every unit (all); --total cells in all, equal numbers of each
        L=[n for n in N if U[n]["fold"]!=f and U[n]["train"]>=400]; L=[L[i] for i in np.random.default_rng([11,a.split,f]).permutation(len(L))]; dr={"a":L[:3],"b":L[3:6],"ab":L[:6],"all":[n for n in N if U[n]["fold"]!=f]}[a.draw]; nu=len({n[:4] if n.startswith("frag") else n for n in dr})
    def some(q,cl,c,od):   # whole clusters of cells until there are q cells
        s=0; k=0; al=np.zeros(len(c),bool)
        while s<q and k<len(od): z=cl==od[k]; al|=z; s+=len(np.unique(c[z],axis=0)); k+=1
        return al
    for n in N:
        c=TR[n][2]; keep=np.ones(len(c),bool)
        cl=np.unique(c//2,axis=0,return_inverse=True)[1].ravel(); od=np.random.default_rng([5,*n.encode()]).permutation(cl.max()+1)
        if U[n]["fold"]==f or (a.units and n not in a.units.split(",")): continue
        if dr is not None:
            if n not in dr: continue
            keep=some(a.total/nu/(4 if n.startswith("frag") else 1),cl,c,od)
        elif a.cells<1: keep=np.isin(cl,od[:max(1,int(a.cells*len(od)))])
        T[n]=np.nonzero(keep)[0]
    if a.own:   # beside all that: --own cells of each scroll left out, a share each as for a whole scroll, or --own-share of it (own.py). --own-kind hand: the bench's labels; teach: the teachers' votes there; soft: the mean of the three teachers' maps there, every pixel known; half0, half1: of every other one of them alone; ctl: of as many scrolls that are trained on instead. Those cells are taken from these in every kind, so that all kinds hold as many
        L=[n for n in N if U[n]["fold"]==f and not n.startswith("frag")]; C=[n for n in T if not n.startswith("frag") and n!="1447"]; C=[C[i] for i in np.random.default_rng([13,f]).permutation(len(C))[:len(L)]]
        for n in C: m=OW.own(n,TR[n][2],a.own); T[n]=T[n][~m[T[n]]]
        for i,n in enumerate(C if a.okind=="ctl" else L):
            if a.okind in ("half0","half1") and i%2!=int(a.okind[4]): continue
            k=n+"+"; TR[k]=TR[n]; m=OW.own(n,TR[n][2],a.own)
            if a.okind=="soft": TR[k]=(TR[n][0],np.memmap(f"{a.slabs}/{n}-tr.slab","u1","r",shape=TR[n][1].shape),TR[n][2]); SOFT.add(k)
            if a.okind=="teach": l=np.memmap(f"{a.slabs}/{n}-tr.tlab","u1","r",shape=TR[n][1].shape); TR[k]=(TR[n][0],l,TR[n][2]); m&=np.array([m[q] and (l[q]>0).sum()>=1500 for q in range(len(m))])
            T[k]=np.nonzero(m)[0]
    M=list(T); wt=np.array([{"equal":.25 if n.startswith("frag") else a.oshare if n.endswith("+") else 1.,"ph2":PH.get(n,0),"sqrt":PH.get(n,0)**.5*(.5 if n.startswith("frag") else 1),"cells":len(T[n])}[a.mix] for n in M]); wt/=wt.sum(); print(f"fold {f}:",{n:(len(T[n]),round(float(w),3)) for n,w in zip(M,wt)},flush=True); W=[wt.copy()]
    Qs=[]
    for n in M:   # each unit's greys at 256 even ranks, standardised
        s=torch.from_numpy(np.stack([TR[n][0][i,8:24,64:192,64:192] for i in T[n][::max(1,len(T[n])//24)][:24]])).to(dev).float()/255; m=(s>0).float(); v=std(s,m)[m>0]; Qs.append(torch.quantile(v[torch.randperm(len(v),device=dev)[:200000]],torch.linspace(0,1,256,device=dev)))
    Qs=torch.stack(Qs); S=min(256,int(a.P*1.25)//2*2); q=queue.Queue(12); stop=[0]
    HARD=np.array([0,1,255],"u1")
    def work(k):
        r=np.random.default_rng([a.seed,f,k])
        while not stop[0]:
            X=np.empty((a.batch,32,S,S),"u1"); Y=np.empty((a.batch,S,S),"u1"); I=r.choice(len(M),a.batch,p=W[0])
            for b,i in enumerate(I):
                n=M[i]; j=r.choice(T[n]); l=TR[n][1][j]; y=x=0
                if S<256: p=np.argwhere(l[::4,::4]>0); p=p[r.integers(len(p))]*4; y,x=[int(np.clip(v+r.integers(-a.P//3,a.P//3+1)-S//2,0,256-S)) for v in p]
                X[b]=TR[n][0][j,:,y:y+S,x:x+S]; Y[b]=l[y:y+S,x:x+S] if n in SOFT else HARD[l[y:y+S,x:x+S]]   # 0 unknown, else 1 + 254 p(ink)
            q.put((torch.from_numpy(X).pin_memory(),torch.from_numpy(Y),I))
    for k in range(6): threading.Thread(target=work,args=(k,),daemon=True).start()
    net=Net(a.w).to(dev); [m.to(memory_format=torch.channels_last) for m in net.modules() if isinstance(m,nn.Conv2d)]
    if f==0: print(sum(p.numel() for p in net.parameters())/1e6,"M",flush=True)
    dec=[p for p in net.parameters() if p.dim()>1]; opt=torch.optim.AdamW([{"params":dec,"weight_decay":a.wd},{"params":[p for p in net.parameters() if p.dim()<=1],"weight_decay":0}],lr=a.lr,eps=1e-8,fused=True); P0=list(net.parameters()); R=(99,30,9,3); av=[[p.detach().clone() for p in P0] for _ in R]; tl=0; t0=time.time(); ul=np.zeros(len(M)); un=np.zeros(len(M)); G=np.zeros(len(M))
    net.train()
    for s in range(a.steps):
        if a.prof: torch.cuda.synchronize(); t1=time.time()
        X,Y,I=q.get(); t2=time.time(); x,L=prep(X.to(dev,non_blocking=True),Y.to(dev,non_blocking=True),True,Qs,gen); lr=a.lr*min(1,(s+1)/200)*(1 if s<a.flat*a.steps else .01+.99*.5*(1+math.cos(math.pi*(s-a.flat*a.steps)/((1-a.flat)*a.steps))))
        for g in opt.param_groups: g["lr"]=lr
        if a.prof: torch.cuda.synchronize(); t3=time.time()
        k=(L>0).float(); y=(L.float()-1).clamp(min=0)/254; ys=y*(1-a.smooth)+a.smooth/2
        with torch.autocast("cuda",torch.bfloat16): z=net(x)
        z=z.float(); e=F.binary_cross_entropy_with_logits(z,ys,reduction="none")*k; p=torch.sigmoid(z); l=e.sum()/k.sum().clamp(min=1)
        if a.dice: l=l+a.dice*(1-(2*(p*ys*k).sum()+1)/((p*p*k).sum()+(ys*ys*k).sum()+1))
        opt.zero_grad(set_to_none=True); l.backward(); (a.prof and torch.cuda.synchronize()); t4=time.time(); torch.nn.utils.clip_grad_norm_(P0,5.); opt.step()
        for r,v in zip(R,av): torch._foreach_lerp_(v,P0,r/(s+r)) if s else [b.copy_(p) for b,p in zip(v,P0)]
        tl+=l.detach()
        if a.prof: torch.cuda.synchronize(); s%20==0 and print(f'wait {t2-t1:.3f} prep {t3-t2:.3f} net {t4-t3:.3f} opt {time.time()-t4:.3f}',flush=True)
        if a.dro and s%10==0:   # scrolls with the higher loss drawn more often
            b=(e.sum((1,2))/k.sum((1,2)).clamp(min=1)).detach().cpu().numpy(); 
            for i,v in zip(I,b): ul[i]=.95*ul[i]+.05*v if un[i] else v; un[i]=1
            if s>300: w=wt*np.exp(a.dro*(ul-ul.mean())); W[0]=w/w.sum()
        if (s+1)%a.say==0: print(f"{a.arm} f{f} step {s+1} loss {tl.item()/a.say:.4f} {(time.time()-t0)/(s+1)*1e3:.0f} ms, queue {q.qsize()}",flush=True); tl=0
        if a.evals and (s+1)%a.evals==0 and s+1<a.steps:
            keepw=[p.detach().clone() for p in P0]; [p.data.copy_(b) for p,b in zip(P0,av[0])]; score(net,f"{a.runs}/{a.arm}-f{f}",s+1,gen); [p.data.copy_(b) for p,b in zip(P0,keepw)]
    stop[0]=1
    while not q.empty(): q.get()
    d=f"{a.runs}/{a.arm}-f{f}"; own=[p.detach().clone() for p in P0]
    for i,v in enumerate(av):
        [p.data.copy_(b) for p,b in zip(P0,v)]; score(net,d+("" if i==0 else f".e{i+1}"),a.steps,gen)
        if a.save and i==0: torch.save(net.state_dict(),d+"/net.pt")
        if a.save and i==2: torch.save(net.state_dict(),d+"/net-r9.pt")
    print(f"{a.arm} f{f} done {time.time()-t0:.0f} s",flush=True)
@torch.no_grad()
def score(net,d,step,gen):
    nets=net if isinstance(net,list) else [net]; os.makedirs(d,exist_ok=True); [n.eval() for n in nets]; o=open(f"{d}/val-{step}.bin","wb"); S=a.feed or (256 if a.P==256 else a.P); vx=[]
    for i,n in enumerate(VA):
        ct,lab,C=VA[n]; c0=128-S//2
        for b in range(0,len(C),16):
            u=torch.from_numpy(np.ascontiguousarray(ct[b:b+16,:,c0:c0+S,c0:c0+S])).to(dev); x,_=prep(u,None,False,None,gen)
            z=0
            for t in range(a.tta):   # several looks: the 8 ways to lay the picture, from 9 on with the other side up
                y=x.flip(1) if t&8 else x; y=y.flip(2) if t&1 else y; y=y.flip(3) if t&2 else y; y=y.transpose(2,3) if t&4 else y
                for net in nets:
                    with torch.autocast("cuda",torch.bfloat16): w=net(y)
                    w=w.float(); w=w.transpose(1,2) if t&4 else w; w=w.flip(2) if t&2 else w; w=w.flip(1) if t&1 else w; z=z+w/(a.tta*len(nets))
            g=(torch.sigmoid(z.float())*255+.5).byte().cpu().numpy(); q=S//2-64 if S>=128 else 0; g=g[:,q:q+128,q:q+128]; l=np.asarray(lab[b:b+16,64:192,64:192])
            for k in range(len(g)): h=np.zeros((3,256),"<i4"); h[0]=np.bincount(g[k][l[k]==2],minlength=256); h[1]=np.bincount(g[k][l[k]==1],minlength=256); np.array([i,*(C[b+k]*128)],"<i4").tofile(o); h.tofile(o)
            if a.vox: vx.append(g)
    o.close(); [n.train() for n in nets]
    if a.vox: np.concatenate(vx).tofile(f"{d}/val-{step}.vox")
if a.again:   # the arm's trained nets once more, without training: on other scans (--q8 1), or with --cf 1 on the scrolls kept from every choice; into runs/ARM_AGAIN-fF; --with B,C: the mean of several arms' nets; --tta 8|16: of several looks
    for f in a.folds.split(","): score([(lambda n:(n.load_state_dict(torch.load(f"{a.runs}/{b}-f{f}/net.pt")),n)[1])(Net(a.w).to(dev)) for b in [a.arm]+a.more.split(",")*(a.more!="")],f"{a.runs}/{a.arm}_{a.again}-f{f}",0,torch.Generator(device=dev))
else:
    for f in a.folds.split(","): main(int(f))
