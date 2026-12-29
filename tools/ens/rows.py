# rows.py: the crops of the two strips whose middle lies on a column of writing (colpts.npz, within 40 voxels): rows.lst, longlist.py's kind "rows"
import numpy as np; from scipy.spatial import cKDTree
z=np.load("colpts.npz"); o=open("rows.lst","w")
for s,f in (("0211","../cols/pieces.lst"),("1447","../w1447/pieces.lst")):
    L=[l.rstrip("\n") for l in open(f)]; c=np.array([[float(v)+float(l.split()[3])/2 for v in l.split()[:3]] for l in L]); k=np.zeros(len(L),bool); T=cKDTree(z["p"+s].astype("f4")); k=T.query(c,distance_upper_bound=40)[0]<40; o.writelines(l+"\n" for l,q in zip(L,k) if q); print(s,len(L),"crops, in columns %.3f"%k.mean())
