"""scout.py MAP_URL PLAN.json OUT: the boxes of a strip in the order of the small net's strokes. A piece's own ground (80 nodes a side) on the small net's map (map.json, map.u8.zst: 9.362 um a pixel); a stroke: marks over .5 that hang together, 30 to 320 pixels long at half size and thin or bent (area under .6 of their box). OUT: a line a box: name, strokes in mm2, cm2 read, pieces. On a rented machine, a band of rows at a time"""
import sys,json,io,collections,urllib.request as u,numpy as np,zstandard; from scipy import ndimage as ndi
from concurrent.futures import ProcessPoolExecutor
U,P,O=sys.argv[1:4]; um=float(sys.argv[4]); J=json.load(open("map.json")); H,W=J["rows"],J["columns"]; f=8*um/J["pixel_um"]; Z=open("map.u8.zst","rb").read()
def band(k):   # half size, strokes only: bits
    r,n,o,b=J["frames"][k]; a=np.frombuffer(zstandard.ZstdDecompressor().decompress(Z[o:o+b],max_output_size=n*W),"u1").reshape(n,W); n2=n//2; a=a[:n2*2,:W//2*2].reshape(n2,2,W//2,2).max((1,3)); b=a>127; L,m=ndi.label(b,np.ones((3,3))); s=ndi.sum(b,L,range(1,m+1)); ok=np.zeros(m+1,bool)
    for q,(sl,c) in enumerate(zip(ndi.find_objects(L),s)): h,w=(z.stop-z.start for z in sl); ok[q+1]=20<=max(h,w)<=320 and c/(h*w)<=.6
    return r//2,np.packbits(ok[L],axis=1),np.packbits(a>0,axis=1)
if __name__=="__main__":
    S=np.zeros((H//2+1,(W//2+7)//8),"u1"); G=S.copy()
    with ProcessPoolExecutor(6) as e:
        for r,s,g in e.map(band,range(len(J["frames"]))): S[r:r+len(s)]=s; G[r:r+len(g)]=g
    T=collections.defaultdict(lambda:[0,0,0])
    for c in json.load(open(P)):
        for t in c["t"]:
            r,k=divmod(t["row"],1000000); y0,y1,x0,x1=(int(v*f/2) for v in (r+6,r+86,k+6,k+86)); q=lambda M:int(np.bitwise_count(M[y0:y1,x0//8:x1//8]).sum()); b=T[c["box"]]; b[0]+=q(S); b[1]+=q(G); b[2]+=1
    a=(2*J["pixel_um"]*1e-3)**2
    with open(O,"w") as g:
        for b,(s,n,m) in sorted(T.items(),key=lambda v:-v[1][0]/max(v[1][1],1)): g.write(f"{b}\t{s*a:.1f}\t{n*a/100:.1f}\t{m}\n")
    print("SCOUT",len(T),"boxes")
