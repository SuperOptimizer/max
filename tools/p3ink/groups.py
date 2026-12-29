"""groups.py: does a strip of papyrus hold a group of three or more separate shapes of a letter's height side by side on one line? Rule and settings in the diary
find(m [H][W] u8 map of 18.7 um pixels, ok, thr) -> the longest chain [(row, col, height, width)] in mm.  groups.py calib DIR: settings tried on PHerc0139's known writing alone"""
import sys,glob,numpy as np,scipy.ndimage as ndi
PX=18.724e-3
def find(m,ok,thr=128,hmin=1.3,hmax=3.3,wmax=4.,dy=.8,gap=2.5,px=PX):
    b=ndi.binary_opening((m>=thr)&ok,iterations=4); L,n=ndi.label(b,np.ones((3,3))); S=[]
    for s in ndi.find_objects(L):
        h,w=(s[0].stop-s[0].start)*px,(s[1].stop-s[1].start)*px
        if hmin<=h<=hmax and .3<=w<=wmax: S.append(((s[0].start+s[0].stop)/2*px,s[1].start*px,s[1].stop*px,h,w))
    S.sort(key=lambda t:t[1]); best=[[t] for t in S]
    for i,t in enumerate(S):
        for j in range(i):
            u=S[j]
            if abs(t[0]-u[0])<=dy and -.3<=t[1]-u[2]<=gap and len(best[j])+1>len(best[i]): best[i]=best[j]+[t]
    return max(best,key=len) if best else []
def strips(H,W,h=7.5,w=33.,px=PX):
    a,b=int(h/px),int(w/px)
    for y in range(0,H-a+1,a):
        if W<b: yield y,0,a,W
        else:
            for x in range(0,W-b//2,b): yield y,min(x,W-b),a,b
if __name__=='__main__' and sys.argv[1]=='calib':
    hq=lambda v:v[:v.shape[0]//2*2,:v.shape[1]//2*2].reshape(v.shape[0]//2,2,v.shape[1]//2,2); T=[]
    for f in sorted(glob.glob(sys.argv[2]+'/w0*.npz')):
        d=np.load(f); ok=hq(ndi.binary_erosion(d['ct']>0,iterations=24)).all((1,3)); M={o:hq(d[f'v5_{o}_full']).astype(np.float32).mean((1,3)) for o in 'rf'}
        for y,x,h,w in strips(*ok.shape,px=19.2e-3): s=(slice(y,y+h),slice(x,x+w)); T.append((f[-10:-4],M['r'][s],M['f'][s],ok[s]))
    print(len(T),'strips, cm2 %.0f'%sum(t[3].sum()*(19.2e-4)**2 for t in T))
    for thr in (100,128,150):
        for dy in (.6,.8,1.):
            for gap in (1.5,2.5): r=[len(find(a,k,thr,dy=dy,gap=gap,px=19.2e-3)) for _,a,_,k in T]; f=[len(find(b,k,thr,dy=dy,gap=gap,px=19.2e-3)) for _,_,b,k in T]; print('thr',thr,'dy',dy,'gap',gap,'| three or more: right order',sum(v>=3 for v in r),'wrong',sum(v>=3 for v in f),'of',len(T),'| four or more',sum(v>=4 for v in r),sum(v>=4 for v in f))
