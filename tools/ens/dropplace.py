"""dropplace.py ALL.tsv OUT.tsv SCAN PLACE.npz ZONE.npz: a test place leaves the stock of a running long run. PLACE: P, the place's own points (voxels of SCAN); every piece whose crop could show one of them (its cube of 1.23 mm, turned any way about the axis) goes, whatever it is labelled by. ZONE: P and the bits H, the ground round it whose labels cutpts.py has taken out: pieces that touch it are counted anew, and go if fewer than 8,000 labelled cells are left. After cutball.py: ZONE the same points, RIM its radius"""
import sys,os,re,numpy as np; from scipy.spatial import cKDTree
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.abspath(__file__))+"/../ph2","/root/ph2"]; from handens import look
allf,out,scan,pl,zo=sys.argv[1:6]; RIM=float(os.environ.get("RIM","0")); T=cKDTree(np.load(pl)["P"].astype("f4")); z=np.load(zo); Z=cKDTree((z["P"][np.unpackbits(z["H"])[:len(z["P"])]>0] if "H" in z.files else z["P"]).astype("f4")); n=dict(place=0,empty=0,counted=0,same=0); O=[]
def cells(t):
    d=int(t[3]); um=float(t[6]); A=np.array(t[8:20],float).reshape(3,4); e=9.6/um; c=(d-1)/2+e*(np.arange(128)-63.5); g=np.stack(np.meshgrid(c,c,c,indexing="ij"),-1)+np.array(t[:3],int); x=look(t[7],g,A).reshape((128,)*3); return int(((x>0)&(x!=2)).sum()),int((x>=128).sum())
for l in open(allf):
    k,s,K,I,m=l.rstrip("\n").split("\t"); t=m.split()
    if "/scans/"+scan not in t[4]: O.append(l); continue
    c=np.array(t[:3],float)+(int(t[3])-1)/2; h=614.4/float(t[6])
    if T.query(c,p=np.inf,distance_upper_bound=h*2**.5+1)[0]<1e9: n["place"]+=1; continue
    if not Z.query(c,p=np.inf,distance_upper_bound=h*2**.5+1+RIM)[0]<1e9: O.append(l); n["same"]+=1; continue
    K,I=cells(t)
    if K<8000: n["empty"]+=1; continue
    n["counted"]+=1; O.append(f"{k}\t{s}\t{K}\t{I}\t{m}\n")
open(out,"w").writelines(O); print(n,len(O),"pieces left")
