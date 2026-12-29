"""do the 3D net's lines already run over the cracks at which flat lines break? By gap length; control: the same distance inside single flat lines"""
import sys, numpy as np; import os; B=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0]=[B+"/fib"]; from flatjudge import *
G=Ground("s0139",B+"/contest/0139-umb.txt"); z=np.load("s0139/f3.npz"); X=[]; zP,zo=z["P"],z["off"]
for a,b in zip(zo,zo[1:]):
    p=zP[a:b].astype("f8"); l=arc(p)
    if l[-1]>=.39: X.append(even((l,p),.075))
id=np.repeat(np.arange(len(X)),[len(x) for x in X]); X=np.concatenate(X); r,c,n=G.lay(X); k=abs(n-.2)<4.5; r,c,id=r[k],c[k],id[k]; o=np.argsort(c*1000+r); r,c,id=r[o],c[o],id[o]; key=c*1000+r
def ids(row,col,half=2):   # the 3D lines within half cells (.15 mm) of a place, over 3 columns
    s=set()
    for d in (-1,0,1): a,b=np.searchsorted(key,[(col+d)*1000+row-half,(col+d)*1000+row+half+1]); s|=set(id[a:b].tolist())
    return s
Z=dict(np.load("s0139/lines0.npz")); off,Q,J,good=Z["off"],Z["P"],Z["J"],Z["good"]; R=[]
def ask(u,v,L):
    a,b=ids(int(round(u[1]/8)),int(u[0]//8)),ids(int(round(v[1]/8)),int(v[0]//8)); return [L,bool(a),bool(b),bool(a&b)]
for i,ei,j,ej in J:
    if good[i] and good[j]:
        A=Q[off[i]:off[i+1]]; C=Q[off[j]:off[j+1]]; A=A if ei else A[::-1]; C=C if ej else C[::-1]; u,v=A[-1],C[-1]; L=np.hypot(*(v-u)[:2])*.009362; R.append(ask(A[-4],C[-4],L))
R=np.array(R,float); S=[]
rr=np.random.default_rng(0)
for i in np.flatnonzero(good):
    q=Q[off[i]:off[i+1]]
    if len(q)>14: s=int(rr.integers(0,len(q)-10)); S.append(ask(q[s],q[s+9],.2))
S=np.array(S,float)
def t(n,W): k=(W[:,1]+W[:,2])>0; b=(W[:,1]*W[:,2])>0; print(f"{n}: {len(W)}, a 3D line at one end at least {k.mean():.2f}, at both {b.mean():.2f}; the same line at both {W[:,3].mean():.3f}, of those with one at both ends {W[b,3].mean():.3f}")
for a,b in ((0,.15),(.15,.3),(.3,.5),(.5,1.2)): t(f"cracks of {a} to {b} mm",R[(R[:,0]>=a)&(R[:,0]<b)])
t("all cracks",R); t("no crack, .7 mm apart inside a flat line",S)
