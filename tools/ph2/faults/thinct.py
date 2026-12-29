"""thinct.py: does the scan at the strongest layer tell false ink from right ink, without a surface? For the columns with ink (.5): the scan 2 to 4 layers inside and outside the peak, by the sheet's own normal; feature = inside - outside, and the brightness at the peak"""
import glob,os,numpy as np
from readlayers import auc
for n in ("n24","n96"):
    X=[];Y=[];A=[];S=[];PK=[]
    for f in sorted(glob.glob("deep/*.npz")):
        k=os.path.basename(f); d=np.load(f)
        if n not in d.files or k.rsplit(".",2)[1][0]!="R": continue
        z=np.load("pts/"+k); L=d[n].astype(np.float32); L=np.where(L>0,1/(1+np.exp(-(L-128)/16)),0); M=np.concatenate([L[:1],(L[:-2]+L[1:-1]+L[2:])/3,L[-1:]]); tb=(z['v3']<.28)&(z['v4']<.28)&(z['st']<.21); ti=(z['v3']>.70)&(z['v4']>.57)&(z['st']>.85); m=(tb|ti)&(M.max(0)>=.5)
        if not m.any(): continue
        P=z["prof"][:,m].astype(np.float32); st=M[:,m].argmax(0)-7; c=np.arange(m.sum()); g=lambda l:(lambda u:P[np.floor(u).astype(int),c]*(1-u%1)+P[np.minimum(np.floor(u).astype(int)+1,12),c]*(u%1))(np.clip((st+l+12)/2,0,12)); sd=P.std()+1e-3; i=(g(-4)+g(-3)+g(-2))/3; o=(g(4)+g(3)+g(2))/3
        X.append(np.stack([(i-o)/sd,np.abs(i-o)/sd,(g(0)-P.mean())/sd,(np.maximum(i,o)-P.mean())/sd])); Y.append(ti[m]); A.append(z["mm"][m].astype(float)**2); S.append(st); PK.append(M[:,m].max(0))
    X=np.concatenate(X,1); Y=np.concatenate(Y); S=np.concatenate(S); PK=np.concatenate(PK); r=np.random.default_rng(1).permutation(len(Y))[:2000000]; X,Y,S,PK=X[:,r],Y[r],S[r],PK[r]
    print(n,"columns",len(Y),"right %.3f"%Y.mean(),"| AUC right against false: face the right way %.3f, any face %.3f, bright at the peak %.3f, bright beside it %.3f, the net's own answer %.3f, distance from the known sheet %.3f"%(*[auc(x,Y) for x in X],auc(PK,Y),auc(-np.abs(S-1).astype(float),Y)))
    from scipy.stats import rankdata
    R=lambda v:rankdata(v)/len(v); a,b,e=R(PK),R(X[0]),R(-np.abs(S-1).astype(float)); print("   net and face together %.3f; net and distance %.3f; all three %.3f; face alone among peaks within 3 layers %.3f, further off %.3f"%(auc(a+b,Y),auc(a+e,Y),auc(a+b+e,Y),auc(X[0][abs(S)<=3],Y[abs(S)<=3]),auc(X[0][abs(S)>3],Y[abs(S)>3])))
