"""twoways.py: which way up, a forced choice for an eye. Each scrap read by wayup.py (OUT = way/) both ways round, A above B, which is which by lot; shuffled and numbered: way/two-N.jpg; the key goes to way/key.json, not printed"""
import numpy as np,json,secrets; from PIL import Image,ImageDraw,ImageFont; from scipy import ndimage as ndi
A=np.load("way/ans.npz"); B={}
for f in ("strip.txt","known.txt"):
    for l in open(f):
        if l.strip(): B[l.split()[0]]=[float(v) for v in l.split()[1:]]
g=np.random.default_rng(secrets.randbits(64)); N=list(A.files); g.shuffle(N); key={}; T=[]; F=ImageFont.load_default(24)
for i,n in enumerate(N):
    q=ndi.gaussian_filter(A[n].astype("f4").mean(0),.8); H,W=q.shape; b,a,t0,t1=B[n]; hh,ww=(t1-t0)*1e4/9.362/2+70,min((b-a)*1e4/9.362/2+45,W/2); q=q[int(H/2-hh):int(H/2+hh),int(W/2-ww):int(W/2+ww)]; u=bool(g.integers(2)); q=q[::-1,::-1] if u else q; key[i]=[n,u]   # u: A is the turned one
    lo,hi=np.percentile(q,(20,99.3)); v=(255-np.clip((q-lo)/(hi-lo),0,1)*225).astype("u1"); s=min(.55,740/v.shape[1]); r=lambda z:Image.fromarray(np.ascontiguousarray(z)).resize((int(v.shape[1]*s),int(v.shape[0]*s)),Image.LANCZOS); T.append((i,r(v),r(v[::-1,::-1])))
json.dump(key,open("way/key.json","w")); k=0; page=[]; h=0
def out():
    global page,h,k
    P=Image.new("L",(1570,h+8),255); D=ImageDraw.Draw(P); y=4
    for i,m,o in page: D.text((4,y+m.height//2-12),str(i),fill=0,font=F); P.paste(m,(40,y)); P.paste(o,(815,y)); D.line((0,y+m.height+5,1570,y+m.height+5),fill=170); D.line((795,y,795,y+m.height),fill=170); y+=m.height+11
    P.save(f"way/two-{k}.jpg",quality=87); k+=1; page=[]; h=0
for i,m,o in T:
    if h+m.height>1350: out()
    page.append((i,m,o)); h+=m.height+11
out(); print(k,"pages, A left, B right")
