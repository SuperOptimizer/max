"""rowlen.py ID-56.npy OUT.json [C0:C1]: how long the rows of writing run on a strip without a break, by a fixed rule and no eye: a yardstick for the same scroll before and after its surface is mended. The rule was written on 29 December 2026, 05:40 UTC, before it was run on any strip; do not change it between a before and an after.
In: the three nets' maps at 56 um a pixel (shiftm.py). Stroke: the mean of the nets over .3 and .13 over its surroundings of .8 mm (gauss). Letter: strokes that hang together, 1 to 5 mm high, up to 6 mm wide, .25 mm2 and more, and not in a patch where strokes fill over .45 of 5 mm x 5 mm (grids of fibres). A letter's right neighbour: the next one within 2.2 mm that shares half the height of the lower of the two. Row: 3 letters and more in one chain; its length from the first to the last.
Control: the same rule on the map turned by 90 degrees (rows that run up the sheet), which is what chance and fibres give."""
import sys,json,numpy as np; from scipy import ndimage as ndi
P=6*9.362e-3   # mm a pixel
def rows(M,ok):
    k=ndi.gaussian_filter(ok.astype("f4"),14)+1e-3; S=ok&(M>.3)&((ndi.gaussian_filter(M,1)-ndi.gaussian_filter(M,14)/k)>.13); d=int(5/P); f=ndi.uniform_filter(S.astype("f4"),d)/np.maximum(ndi.uniform_filter(ok.astype("f4"),d),.05); L,n=ndi.label(S,np.ones((3,3))); B=ndi.find_objects(L); a=np.bincount(L.ravel(),minlength=n+1); C=[]
    for i,b in enumerate(B):
        h,w=[(s.stop-s.start)*P for s in b]
        if 1<=h<=5 and w<=6 and a[i+1]*P*P>=.25 and f[(b[0].start+b[0].stop)//2,(b[1].start+b[1].stop)//2]<=.45: C.append((b[1].start*P,b[1].stop*P,b[0].start*P,b[0].stop*P))
    C=np.array(sorted(C)).reshape(-1,4); nx=np.full(len(C),-1); pv=nx.copy()
    for i in range(len(C)):
        best=9
        for j in range(i+1,len(C)):
            if C[j,0]>C[i,1]+2.2: break
            g=C[j,0]-C[i,1]; o=min(C[i,3],C[j,3])-max(C[i,2],C[j,2])
            if g>-.5 and pv[j]<0 and o>=.5*min(C[i,3]-C[i,2],C[j,3]-C[j,2]) and abs(g)<best: best=abs(g); nx[i]=j
        if nx[i]>=0: pv[nx[i]]=i
    R=[]
    for i in np.flatnonzero(pv<0):
        c=[i]
        while nx[c[-1]]>=0: c.append(nx[c[-1]])
        if len(c)>=3: q=C[c]; R.append((float(q[0,0]),float(q[-1,1]),float(q[:,2].mean()),float(q[:,3].mean()),len(c)))
    return R,len(C)
def tell(n,R,letters,cm2):
    l=np.sort([r[1]-r[0] for r in R])[::-1]; c=np.cumsum(l); d=dict(letters=letters,rows=len(l),row_cm_per_100cm2=round(l.sum()/10/cm2*100,1),half_of_all_length_in_rows_over_mm=round(float(l[np.searchsorted(c,c[-1]/2)]),1) if len(l) else 0,**{f"rows_over_{k}mm_per_100cm2":round(float((l>k).sum()/cm2*100),2) for k in (10,20,30,40)}); print(n,json.dumps(d)); return d
if __name__=="__main__":
    A=np.load(sys.argv[1],mmap_mode="r"); c0,c1=[int(float(v)*10/P) for v in sys.argv[3].split(":")] if len(sys.argv)>3 else (0,A.shape[2]); step=int(400/P); T={"rows":[],"control":[]}; nl={"rows":0,"control":0}; cm2=0
    for x in range(c0,c1,step):   # 40 cm at a time; a row over the edge is cut, the same before and after
        V=np.array(A[:,:,x:min(x+step,c1)]); ok=V.min(0)>0; M=np.where(ok,(V.astype("f4").mean(0)-1)/254,0); cm2+=ok.sum()*P*P/100
        R,n=rows(M[:,::-1],ok[:,::-1]); w=V.shape[2]*P; T["rows"]+=[(x*P+w-b,x*P+w-a,t,u,k) for a,b,t,u,k in R]; nl["rows"]+=n; R,n=rows(M.T,ok.T); T["control"]+=R; nl["control"]+=n
    print("read %.0f cm2"%cm2); json.dump(dict(cm2=cm2,**{k:tell(k,T[k],nl[k],cm2) for k in T},list=T["rows"]),open(sys.argv[2],"w"))
