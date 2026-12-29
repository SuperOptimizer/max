"""rule.py STEP STAGE SECOND LAST: the stops of docs/ink-train.md, "Phase 2", at the first look (STAGE 1), at those before the rate falls (2) and after (3, and 4 at the end; SECOND, LAST: the steps of the second look and of the one before), from this look's files beside the start's; prints every figure, then GO, or STOP and why; or ENOUGH, from the third look on, when the best mean of the unseen scrolls gained under GAIN in the steps between two looks (LONGER: from the third look to the fifth it gained that much). In /root/ph2/run:
STAGE 0: between two looks (step 9,000), p4h and the unseen scrolls alone: the stop on p4h, nothing else.
Names: m-STEP, the mean of the averaged weights over the last 1,500 steps, the net that is judged; s-STEP, the save itself, told beside it.
look-NAME.txt (ev.sh's table of p4h: name, all, .., ink, blank, air), unseen/NAME.bin (first24 score on 0306B and 0343), floor-NAME.txt (its last line), the start's under the name "start"; reach-NAME.txt (reach24.py's lines "gain MM VALUE ERROR"); unseen/NAME-cut.bin, p-NAME.bin, p-NAME-cut.bin (p2.sh's cut)"""
import sys,os,re,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+"/../ph1"); import unseen as U
BAR=float(os.environ.get('BAR','.725')); LOW=float(os.environ.get('LOW','.705')); GAIN=float(os.environ.get('GAIN','.006'))
def gain(step,u):
    """the best mean of the unseen scrolls so far less the best up to u steps before: (under GAIN, from 3 u on; the gain since 3 u at 5 u, if it is GAIN or more)"""
    L={k:np.mean([v[0] for v in rec(f"{c}-{k}")]) for k in range(u//2,step+1,u//2) for c in "sm" if os.path.exists(f"unseen/{c}-{k}.bin")}; L[0]=np.mean([v[0] for v in rec("start")]); best=lambda k: max(v for q,v in L.items() if q<=k)   # (the start is look 0; the mean of the weights where there is one)
    g=best(step)-best(step-u); print("the best mean of the unseen scrolls by look: "+", ".join(f"{k} {L[k]:.4f}" for k in sorted(L))+f"; gained in the last {u}: {g:+.4f} (asked from {3*u} on: {GAIN})")
    z=best(step)-best(3*u); return step>=3*u and g<GAIN,z if step==5*u and z>=GAIN else 0
def low():
    """the stop on p4h, as changed after the look at 6,000 and before any later one: under .77 in any case; under .80 only if the unseen scrolls have not gained by more than one paired error since the look before (LAST; the start for the first)"""
    for k in sorted((int(x[7:-4]) for x in os.listdir(".") if re.fullmatch(r"look-m-\d+\.txt",x))):
        if k<=step: v=p4h(f"m-{k}"); print(f"p4h by step: {k} {v['score']:.3f}, ink {v['ink']}, blank {v['blank']}, air {v['air']}")
    q=rec("m-"+sys.argv[4]) if int(sys.argv[4]) else S; dl,el=pair(N,q,0); s=f"the unseen scrolls {dl:+.3f} +- {el:.3f} since the look before ({sys.argv[4]})"
    if b["score"]<.77: why.append(f"p4h {b['score']:.3f}, under .77")
    elif b["score"]<.80: (tell if dl>el else why).append(f"p4h {b['score']:.3f}, under .80, {s}"+(": gained, so on" if dl>el else ": no gain"))
def rec(k,hid=0):
    x=np.fromfile(f"unseen/{k}.bin",U.D); x=x[x["item"]//1000==2*hid]; R=[]
    for i in np.unique(x["item"]):
        m=x["item"]==i; r=np.random.default_rng(1); g=np.unique(x["at"][m]//512,axis=0,return_inverse=True)[1].ravel(); G=g.max()+1; W=np.stack([np.bincount(r.integers(0,G,G),minlength=G) for _ in range(2000)]); h=np.zeros((G,3,256)); np.add.at(h,g,x["h"][m]); B=np.tensordot(W,h,1); s=h.sum(0); o=lambda q: q[...,1,128:].sum(-1)/np.maximum(q[...,1,:].sum(-1),1)
        R.append((U.auc(s[0],s[1]),U.auc(B[:,0],B[:,1]),o(s),o(B),U.at5(s[0],s[1]),U.at5(B[:,0],B[:,1]),U.cut5(s[1])))
    return R
step,stage=int(sys.argv[1]),int(sys.argv[2]); n=f"m-{step}"; why=[]; tell=[]   # (the mean of the last saves' weights; the save itself is s-STEP)
def p4h(k):
    for l in open(f"look-{k}.txt"):
        w=l.split()
        if w and w[0]==k: v=[float(x) for x in w[1:]]; return dict(score=v[0],ink=v[5],blank=v[6],air=v[7])
    sys.exit("STOP no p4h figures for "+k)
a,b=p4h("start"),p4h(n); print("p4h   start",a,"\np4h  ",n,b)
def pair(x,y,j): return np.mean([p[j]-q[j] for p,q in zip(x,y)]),np.mean([p[j+1]-q[j+1] for p,q in zip(x,y)],0).std()
S,N=rec("start"),rec(n); m=np.mean([v[0] for v in N]); d,e=pair(N,S,0); f0,f1=[np.mean([v[2] for v in q]) for q in (S,N)]; f,fe=pair(N,S,2)
print(f"0306B, 0343: {' '.join('%.3f'%v[0] for v in N)}, mean {m:.3f}, less the start's {d:+.3f} +- {e:.3f}; blank papyrus over .5: {100*f1:.2f} % (start {100*f0:.2f}, {100*f:+.2f} +- {100*fe:.2f})"); a5,e5=pair(N,S,4); print(f"ink found at 5 % of the blank: {' '.join('%.1f'%(100*v[4]) for v in N)} %, less the start's {100*a5:+.1f} +- {100*e5:.1f}; the cut there: {' '.join('%.2f'%v[6] for v in N)}")
P1=rec(f"s-{step}"); dq,eq=pair(P1,N,0); print(f"the save itself: {' '.join('%.3f'%v[0] for v in P1)}, mean {np.mean([v[0] for v in P1]):.3f}, less the mean of the weights {dq:+.3f} +- {eq:.3f}; blank {100*np.mean([v[2] for v in P1]):.2f} %, ink at 5 % of the blank {100*np.mean([v[4] for v in P1]):.1f} %")
if stage==0:
    low(); print("TOLD: "+"; ".join(tell)) if tell else None; print("STOP: "+"; ".join(why) if why else "GO"); sys.exit()
H=rec(n,1); hb=ho=None
if H and np.isfinite(H[0][0]): hb=np.mean([v[2] for v in H]); print(f"their hidden cells: {' '.join('%.3f'%v[0] for v in H)}; hidden blank over .5 {100*hb:.2f} %, open {100*f1:.2f} %")
fl=open(f"floor-s-{step}.txt").read().strip().split("\n")[-1]; print(fl[:200])
if not fl.startswith("MOVES"): tell.append("a layer stands still")
CUT=[]   # what the blocks at the bottom are worth: the same places with and without what they add
for what,x,h in (("0306B, 0343 open","",0),("0306B, 0343 hidden","",1),("Paris 4 open","p-",0),("Paris 4 hidden","p-",1)):
    X,Y=rec(x+n,h),rec(x+n+"-cut",h); dc,ec=pair(X,Y,0); CUT.append(dc>2*ec); print(f"the bottom's blocks are worth, {what}: {dc:+.4f} +- {ec:.4f}")
RG=[l.split() for l in open(f"reach-{n}.txt") if l.startswith("gain ")]; print("reach, the whole window over other papyrus beyond: "+", ".join(f"{r[1]} mm {float(r[2]):+.3f} +- {float(r[3]):.3f}" for r in RG))
if not any(CUT): print("NOTHING: the blocks at the bottom are worth nothing (told, not a stop: somebody decides whether they go, and the run goes on meanwhile)")
low()
if b["score"]<a["score"]-.02: tell.append(f"p4h {a['score']-b['score']:.3f} under the start")
if stage>1:
    q=rec("m-"+sys.argv[4]); dl,el=pair(N,q,0); fl_,fe_=pair(N,q,2); print(f"{'RISES' if dl>2*el and fl_<=2*fe_ else 'STILL'} since the look before ({sys.argv[4]}): {dl:+.3f} +- {el:.3f}, blank {100*fl_:+.2f} +- {100*fe_:.2f}")
if stage<2:
    q=rec("p1best"); dp,ep=pair(N,q,0); print(f"less phase 1's best on them ({np.mean([v[0] for v in q]):.3f}): {dp:+.3f} +- {ep:.3f}")
    if dp<=2*ep: tell.append("the unseen scrolls are not over phase 1's best by 2 errors")
    h=step//2; m0=np.mean([v[0] for v in rec(f"s-{h}")]) if os.path.exists(f"unseen/s-{h}.bin") else 1.; print(f"the unseen scrolls at step {h}: {m0:.4f}, now {m:.4f}")
    if m<LOW and m<=m0: why.append(f"the unseen scrolls are under {LOW} and not over their glance at step {h}")
    elif m<BAR: print(f"WAIT: under {BAR}, where the trial stood after 2,400 windows with its rate down; on to step {step+h}, where they must have reached it, or a branch with the rate down must beat it")
    if b["blank"]>8: why.append("p4h blank over 8 %")
else:
    if d<2*e: tell.append("the unseen scrolls are not over the start by 2 errors")
    if b["blank"]>6.7 or b["air"]>3: why.append("p4h blank over 6.7 % or air over 3 %")
    if f1>1.5*f0: why.append("blank on the unseen scrolls over 1.5 times the start's")
    if hb is not None and hb>2*f1: why.append("hidden blank called ink twice as often as open blank")
    if stage>=3:
        if b["score"]<.84: tell.append("p4h under .84")
        if m<.767: tell.append("the unseen scrolls under .767, the 9.6 um net's mark")
        if b["blank"]>5.7: why.append("p4h blank over 5.7 %")
        ok=any(float(r[1])>=.3 and float(r[2])>2*float(r[3]) for r in RG); hs=[(v[0]-.5)>2*v[1].std() for v in H]; g8=rec("m-"+sys.argv[3]); d8,e8=pair(N,g8,0); print(f"reach: a gain from beyond .3 mm: {ok}; hidden places over .5: {hs}; since the second look: {d8:+.3f} +- {e8:.3f}")
        if not ok and not any(hs) and d8<2*e8: tell.append("no reach, and no gain on the unseen scrolls since the second look")
U_=int(sys.argv[3])//2; enough=False
if stage>1:
    enough,LONG=gain(step,U_)
    if LONG and not enough and not why: print(f"LONGER: gained since {3*U_}: {LONG:+.4f}")
if tell: print("TOLD: "+"; ".join(tell))
print("STOP: "+"; ".join(why) if why else f"ENOUGH: under {GAIN} gained in {U_} steps" if enough else "GO")
