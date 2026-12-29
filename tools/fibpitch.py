"""fibpitch.py FIBRES.npz UMB.txt: how thick a wrap is, from no winding field at all: traced H fibres that go round the scroll once or more, and how far further out they come back (level-2 voxels a turn)"""
import sys, numpy as np
F=np.load(sys.argv[1]); P,O,fam=F['pts'],F['off'],F['fam']; U=np.loadtxt(sys.argv[2])
n=np.diff(O); print('H fibres longest, points of 6 voxels',np.sort(n[fam=='H'])[-10:])
R=[]; Z=[]
for i in np.nonzero((fam=='H')&(n>60))[0]:
    p=P[O[i]:O[i+1]]; y=p[:,1]-np.interp(p[:,0],U[:,0],U[:,1]); x=p[:,2]-np.interp(p[:,0],U[:,0],U[:,2]); r=np.hypot(y,x); a=np.unwrap(np.arctan2(y,x))
    if r.min()<40 or abs(a[-1]-a[0])<2*np.pi: continue
    if a[-1]<a[0]: a,r,z=a[::-1],r[::-1],p[::-1,0]
    else: z=p[:,0]
    j=np.maximum.accumulate(a); b=np.arange(j[0],j[-1]-2*np.pi,.05)
    d=np.interp(b+2*np.pi,j,r)-np.interp(b,j,r); dz=np.interp(b+2*np.pi,j,z)-np.interp(b,j,z); R.append((np.median(np.abs(d)),np.median(dz),np.median(r),len(b)))
R=np.array(R); print(len(R),'fibres go round once or more; radial step a turn, voxels: 10 25 50 75 90 %',np.percentile(R[:,0],[10,25,50,75,90]).round(1) if len(R) else ''); print(R[:12].round(1))
for a,b in ((0,200),(200,500),(500,2000)):
    k=(R[:,2]>=a)&(R[:,2]<b)
    if k.any(): print('radius',a,b,k.sum(),np.percentile(R[k,0],[25,50,75]).round(1))
