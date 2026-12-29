"""patches.py DIR NAME=FILE:KEY ..: how much of the held-out ground lies in dark patches wider than a pen stroke, which an AUC does not show. The map over .5, opened with a disk 1 mm wide (what a disk of 1 mm fits into stays); 'mean' first averages the map over .25 mm, so that a patch with fine holes counts as well. The readers' mean is stretched as in training (.276 to .76).
PHerc0211 columns 4, 8 and PHerc1447 11, 39; FILE and KEY as in lookbands.py, 'start:tea' is the readers"""
import sys,numpy as np; from scipy import ndimage as nd
D=sys.argv[1]+"/"; f=lambda v: np.where(v>0,(v.astype("f4")-1)/254,np.nan)
def disk(r): k=int(r); y,x=np.mgrid[-k:k+1,-k:k+1]; return y*y+x*x<=r*r
def op(b,px,mm): r=mm/2/px; e=nd.distance_transform_edt(b)>r; return b&(nd.distance_transform_edt(~e)<=r) if e.any() else np.zeros_like(b)
print("share of the ground, %: all over .5 | in patches over 1 mm, as read | in patches over 1 mm, mean over .25 mm | where the mean over 1 mm is over .3")
for sc,px in (("0211",37.45e-3),("1447",34.56e-3)):
    for a in sys.argv[2:]:
        n,w=a.split("=",1); F,k=w.split(":"); Z=np.load(D+f"pts{sc}-{F}.npz"); T=np.load(D+f"pts{sc}-start.npz"); s=np.zeros(5); per=[]
        for j in (0,1):
            v=f(Z[f"{k}_{j}"]); v=np.clip((v-.276)/.484,0,1) if k=="tea" else v; e=np.isfinite(v)&(T[f"tea_{j}"]>0); c=.5; g=.25/px/2.355; m=nd.gaussian_filter(np.where(e,np.nan_to_num(v),0),g)/np.maximum(nd.gaussian_filter(e.astype("f4"),g),1e-3); q=np.array([e.sum(),(e&(np.nan_to_num(v)>c)).sum(),op(e&(np.nan_to_num(v)>c),px,1.).sum(),op(nd.binary_closing(e,disk(3))&(m>c),px,1.)[e].sum(),(e&(nd.uniform_filter(np.where(e,np.nan_to_num(v),0),round(1/px))/np.maximum(nd.uniform_filter(e.astype('f4'),round(1/px)),.2)>.3)).sum()],float); s+=q; per.append(100*q[1:]/q[0])
        print("PHerc%s %-14s %5.2f | %5.2f | %5.2f | %5.2f    columns apart %s"%(sc,n,*(100*s[1:]/s[0])," ; ".join(" ".join("%.2f"%x for x in p) for p in per)))
