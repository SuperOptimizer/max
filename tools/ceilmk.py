"""ceilmk.py: the throwaway test of docs/ink-train.md, "Why does 1451 not move?": 1451's labels in two far-apart parts, and two patches of 0814 of as many cells (a seed), each as a training list and a list to score; nothing of it ever goes into a run's list"""
import sys,glob,os,json,numpy as np
from numcodecs import Zstd
S=os.path.expanduser("~/labels/set/"); CT=os.path.expanduser("~/labels/dl/ct/"); O=os.path.expanduser("~/ink/ceil/"); Z=Zstd(3)
rd=lambda f:np.frombuffer(Zstd().decode(open(f,"rb").read()),np.uint8).reshape(128,128,128)
def cells(L):
    C={}
    c8=L[:-5]+"-c8.zarr"
    for f in glob.glob(c8+"/*.*.*"):
        k=np.array(list(map(int,os.path.basename(f).split(".")))); v=rd(f).reshape(8,16,8,16,8,16)
        n=(v>0).sum((1,3,5)); i=(v==255).any((1,3,5))
        for a in np.argwhere(n>0): C[tuple(k*8+a)]=(int(n[tuple(a)]),bool(i[tuple(a)]))
    return C
def sub(L,out,keep):
    keep=set(keep)
    for s,o in ((L,out),(L[:-5]+"-c8.zarr",out[:-5]+"-c8.zarr")): os.makedirs(o,exist_ok=True); open(o+"/.zarray","w").write(open(s+"/.zarray").read())
    for k in keep:
        n=".".join(map(str,k))
        if os.path.exists(f"{L}/{n}"): open(f"{out}/{n}","wb").write(open(f"{L}/{n}","rb").read())
    for f in glob.glob(L[:-5]+"-c8.zarr/*.*.*"):
        k=tuple(map(int,os.path.basename(f).split("."))); v=rd(f).copy(); m=np.zeros((8,8,8),bool)
        for a in np.ndindex(8,8,8): m[a]=tuple(8*q+r for q,r in zip(k,a)) in keep
        v*=np.repeat(np.repeat(np.repeat(m,16,0),16,1),16,2)
        if v.any(): open(out[:-5]+"-c8.zarr/"+".".join(map(str,k)),"wb").write(Z.encode(v))
def fold(name,L,ct,um,A,B):
    """trained on A and scored on B, and the other way round; a hold-out box a cell of the other part"""
    for t,h,x in ((A,B,"p"),(B,A,"q")):
        sub(L,f"{O}{name}-{x}.zarr",t); h=np.array(sorted(h)); box=[]   # boxes: by z rows of the held part, at most 64
        for z in np.unique(h[:,0]): r=h[h[:,0]==z]; box.append([z*128,*(r[:,1:].min(0)*128),(z+1)*128,*((r[:,1:].max(0)+1)*128)])
        assert len(box)<=64; open(f"{O}{name}-hold-{x}.txt","w",newline="\n").write("".join(" ".join(map(str,b))+"\n" for b in box))
        w=lambda f,l,hh:open(O+f,"w",newline="\n").write(f"{name}{x}\t{CT}{ct}/0\t-\t-\t{hh}\t1\t{um}\tthrowaway: tests what can be learnt, never a list of the run\t{l},{l[:-5]}-c8.zarr\t1\n")
        w(f"{name}-train-{x}.tsv",f"{O}{name}-{x}.zarr",f"{O}{name}-hold-{x}.txt"); w(f"{name}-val-{'q' if x=='p' else 'p'}.tsv",f"{O}{name}-{'q' if x=='p' else 'p'}.zarr","-")
L=S+"val-pherc1451-strips.zarr"; C=cells(L); P=[k for k in C if 11000<=k[0]*128<13320 and not(k[0]*128>=13056 and k[1]*128>=3400)]; Q=[k for k in C if k[0]*128>=13568]
print("1451: P",len(P),"Q",len(Q),"cells"); fold("1451",L,"20250521151225-8.640um-1.2m-116keV-masked.zarr",8.64,P,Q)
# the control: 0814, which arm C never saw: two patches of as many cells, by a seed, over 10 mm apart, with ink and blank
L=S+"all-pherc0814.zarr"; C=cells(L); K=np.array(sorted(C)); ink=np.array([C[tuple(k)][1] for k in K]); r=np.random.RandomState(20261224); G=[]
while len(G)<2:
    c=K[r.randint(len(K))]; d=np.abs(K-c).max(1); o=np.argsort(d,kind="stable")[:len(P)]; g=K[o]
    if not .2<ink[o].mean()<.95: continue
    if G and np.min(np.abs(g[:,None]-G[0][None]).max(2))*128*9.362/1000<10: continue
    G.append(g); print("0814 patch",g.min(0)*128,(g.max(0)+1)*128,"cells with ink",ink[o].mean())
fold("0814",L,"20250804134230-9.362um-1.2m-113keV-masked.zarr",9.362,[tuple(k) for k in G[0]],[tuple(k) for k in G[1]])
