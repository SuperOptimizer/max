"""reach24.py sites OUT N SEED: N scored points of the held-out p4h boxes, ink and blank by turns, each neighbour from another box, whose window of 1024^3 lies wholly in the scan's shards at hand.
reach24.py table TSV..: order of ink and blank (AUC) for the whole window and with everything beyond each distance replaced by other papyrus; errors by drawing the points afresh; the lines "gain MM VALUE ERROR" are for tools/ph2/rule.py"""
import sys,os,numpy as np
sys.path.insert(0,os.environ.get("MAXTOOLS","/root/ph/tools")); from p4h import *
if sys.argv[1]=="sites":
    O={l.split("\t")[0]:np.array(list(map(float,l.split("\t")[1:4]))) for l in open("/root/ph/data/p4h-boxes.tsv")}; g=np.random.default_rng(int(sys.argv[4])); L={}
    ok=lambda c:all(os.path.exists("/root/p4h24/0/c/%d/%d/%d"%(z,y,x)) for z in range(int(c[0]-512)//1024,int(c[0]+511)//1024+1) for y in range(int(c[1]-512)//1024,int(c[1]+511)//1024+1) for x in range(int(c[2]-512)//1024,int(c[2]+511)//1024+1))
    for k in range(4):
        p,n,y=surf(f"/root/p4h/b{k}/p4h-b{k}"); c=((O[f"b{k}"]+p*R)+.5)*4-.5
        for v in (1,0):
            q=g.permutation(np.nonzero(y==v)[0]); L[k,v]=[(c[i],n[i]) for i in q[:4000] if ok(c[i])]; print("box",k,"ink" if v else "blank",len(L[k,v]),"of 4000 have their whole window")
    f=open(sys.argv[2],"w"); m=int(sys.argv[3])
    for i in range(m+1):
        k,v=i%4,(i//4)%2; c,n=L[k,v].pop(); f.write("b%d\t"%k+"\t".join("%.2f"%a for a in c)+"\t"+"\t".join("%.4f"%a for a in n)+"\t%d\n"%v)
else:
    for t in sys.argv[2:]:
        a=[l.split("\t") for l in open(t)]; y=np.array([int(r[1]) for r in a])>0; S=np.array([[float(x) for x in r[2:]] for r in a]); r=np.random.default_rng(1); n=len(y)
        auc=lambda s,i:auc_ap(s[i],y[i])[0]; I=[r.integers(0,n,n) for _ in range(1000)]; w=auc(S[:,0],np.arange(n)); print("%s: %d sites, whole %.3f +- %.3f"%(t,n,w,np.std([auc(S[:,0],i) for i in I])))
        for j,m in enumerate((.15,.3,.6,1.)):
            s=S[:,j+1]
            if np.isfinite(s).all(): d=[auc(S[:,0],i)-auc(s,i) for i in I]; print("  beyond %.2f mm other papyrus: %.3f; the whole window gains %+.3f +- %.3f; answer's mean change %.3f"%(m,auc(s,np.arange(n)),w-auc(s,np.arange(n)),np.std(d),np.abs(S[:,0]-s).mean())); print("gain %.2f %.4f %.4f"%(m,w-auc(s,np.arange(n)),np.std(d)))
