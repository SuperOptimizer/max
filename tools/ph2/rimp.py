"""rimp.py MAP REF: a map of windows side by side (every 256 cells) against the same net's 50 % blended one, by the distance of a papyrus cell of the p4h boxes from the nearest window face, in cells of 9.6 um"""
import sys,numpy as np; sys.path.insert(0,"/root/max/tools"); from zr import read
B=[[int(float(v)) for v in l.split("\t")[1:4]] for l in open("/root/ph/data/p4h-boxes.tsv")]; n=319; E=[0,1,2,3,4,6,8,12,16,24,32,48,64,128]; T=np.zeros((len(E)-1,6))
for o in B:
    a,b=[read(p,*o,n,n,n).astype(np.float32)/255 for p in sys.argv[1:3]]; c=read("/root/p4/ct/2",*o,n,n,n)>56; d=[np.minimum((np.arange(n)+q)%256,255-(np.arange(n)+q)%256) for q in o]; d=np.minimum(np.minimum(d[0][:,None,None],d[1][None,:,None]),d[2][None,None])
    k=np.digitize(d[c],E)-1; a,b=a[c],b[c]
    for j,x in enumerate((np.ones_like(a),np.abs(a-b),a>.5,b>.5,(a>.5)&(b>.5),(a>.5)!=(b>.5))): T[:,j]+=np.bincount(k,x,len(E)-1)
print("cells from the face\tpapyrus cells\tmean difference\tcalled ink, % (side by side / blended)\tcalled differently, % of what either calls ink")
for i,t in enumerate(T): print(f"{E[i]} to {E[i+1]-1}\t{t[0]/1e6:.2f} M\t{t[1]/t[0]:.4f}\t{100*t[2]/t[0]:.2f} / {100*t[3]/t[0]:.2f}\t{100*t[5]/(t[2]+t[3]-t[4]):.0f}")
