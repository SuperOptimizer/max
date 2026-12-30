"""stackout.py ID [-up]: the read pieces of a stack's sheets (stackin.py's strip) laid back sheet by sheet and packed for ash2txt: new/ID/out/{maps/SHEETS.parquet,sheets.tsv,files.tsv,README.md,overview-*.jpg}, both faces; -up: sent there (pub.py, login on stdin). The three nets apart, never averaged in the files"""
import sys,os,json,glob,hashlib,subprocess,numpy as np,pyarrow as pa,pyarrow.parquet as pq; from PIL import Image,ImageDraw,ImageFont; from scipy import ndimage as ndi
I=sys.argv[1]; H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); D=f"new/{I}"; J=json.load(open(f"strips/{I}/spec.json")); SC,um,SET=J["scroll"],J["um"],J["set"]; f=8*um/9.362; O=D+"/out"; os.makedirs(O+"/maps",exist_ok=True); W="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"
B=[l.split("\t") for l in open(D+"/blocks.tsv").read().split("\n")[1:] if l]; ORG={b[0]:tuple(map(float,b[6:8])) or (0.,0.) for b in B}; B=[(b[0],*map(int,b[1:4]),*map(float,b[4:6])) for b in B]; ROT=J.get("rot",0.); CORE=J.get("face")=="core"; ONE=CORE or J.get("face")=="large_y"; ce,si=np.cos(np.radians(ROT)),np.sin(np.radians(ROT)); TS={l.split("\t")[0]:l.split("\t") for l in open(D+"/in/sheets.tsv").read().split("\n")[1:] if l}
NOTE=J.get("note",""); NOTE=NOTE and "\n"+NOTE+"\n"
NM={"core":"core" if CORE else "large_y","outer":"small_y"}; ONE and NM.pop("outer"); C=[(n,s) for s in NM for n in ("v3","v4","st")]; left={s:round(a*f) for s,a,*_ in B}; seen=set(); twice=0; put=0; K=6; TH={q:[] for q in NM}
X=[]   # where each piece lies: file, row in it, its corner and size
for p in sorted(glob.glob(f"strips/{I}/maps/*.parquet")): t=pq.read_table(p,columns=["top","left","height","width"]).to_pylist(); X+=[(p,i,r["top"],r["left"],r["height"],r["width"]) for i,r in enumerate(t)]
XL=np.array([x[3] for x in X]); XR=XL+np.array([x[5] for x in X]); files={}; answers={}
def table(p):
    if p not in files:
        if len(files)>6: files.pop(next(iter(files)))
        files[p]=pq.read_table(p)
    return files[p]
def sheet(s,h,w):   # the six maps of a sheet from the pieces over it (a piece may begin in the gap before its sheet)
    global twice,put
    M={c:np.zeros((round(h*f),round(w*f)),"u1") for c in C}; H_,W_=M[C[0]].shape; l=left[s]
    for j in np.flatnonzero((XL<l+W_)&(XR>l)):
        p,i,y,x,h,w=X[j]; x-=l; q0,p0=max(0,-y),max(0,-x); q1,p1=min(h,H_-y),min(w,W_-x)
        if q1<=q0 or p1<=p0: continue
        t=table(p); n=0
        for c in C:
            v=np.frombuffer(t[f"{c[0]}_{c[1]}"][i].as_buffer(),"u1").reshape(h,w)
            if j not in seen: n+=int((v>0).sum())
            z=M[c][y+q0:y+q1,x+p0:x+p1]; v=v[q0:q1,p0:p1]; twice+=int(((z>0)&(v>0)).sum()); put+=int((v>0).sum()); np.copyto(z,v,where=v>0)
        if j not in seen: seen.add(j); answers[j]=n
    return M
def thumbs(s,M):
    for q in TH:
        V=[M[n,q] for n in ("v3","v4","st")]; ok=np.minimum.reduce(V)>0; hh,ww=(d//K*K for d in ok.shape); v=np.zeros((hh,ww),"f4")
        for x in V: v+=x[:hh,:ww]
        v-=3; v[~ok[:hh,:ww]]=0; n=ok[:hh,:ww].reshape(hh//K,K,ww//K,K).sum((1,3)); g=v.reshape(hh//K,K,ww//K,K).sum((1,3))/np.maximum(n,1)/762; i=np.where(n>K*K*.3,255-215*np.clip((g-.1)/.8,0,1),200).astype("u1"); TH[q].append((s,i if q=="core" else i[:,::-1]))
LUT=np.array([0]+[1+((m-1)*63+127)//254*4 for m in range(1,256)],"u1"); q64=lambda m:LUT[m]; cm=(9.362e-4)**2
S=pa.schema([("id",pa.string()),("height",pa.int32()),("width",pa.int32()),("read_cm2",pa.float32())]+[(f"{n}_{NM[q]}",pa.binary()) for n,q in C]+[("mask",pa.binary())]); R=[]; rows=[]; k=0
def flush():
    global rows,k
    if rows: n=f"{rows[0]['id']}_{rows[-1]['id']}.parquet"; pq.write_table(pa.Table.from_pylist(rows,schema=S),f"{O}/maps/{n}",compression="zstd",compression_level=9,use_dictionary=False); [R.append((r["id"],n,r["height"],r["width"],r["read_cm2"])) for r in rows]
    rows=[]; k=0
for s,a,h,w,sr,sc in B:
    M=sheet(s,h,w); thumbs(s,M); on=np.maximum.reduce(list(M.values()))>0; m=np.where(on,2,0).astype("u1"); m[on&(ndi.uniform_filter(on.astype("f4"),17)<.999)]=1; z={f"{n}_{NM[q]}":q64(M[n,q]).tobytes() for n,q in C}; rows.append(dict(id=s,height=on.shape[0],width=on.shape[1],read_cm2=float(on.sum()*cm),mask=m.tobytes(),**z)); k+=on.size
    if k>4e7: flush()
flush(); A=sum(r[4] for r in R)
for j in sorted(set(range(len(X)))-seen):   # (a piece whose ground lies in the gap between two sheets: it must hold no answer)
    p,i,y,x,h,w=X[j]; t=table(p); v=sum(int((np.frombuffer(t[f"{c[0]}_{c[1]}"][i].as_buffer(),"u1")>0).sum()) for c in C); q=min(((max(l-x-w,x-l-round(b[3]*f)),b[0]) for b,l in zip(B,left.values()))); print("a piece on no sheet at row",y,"column",x,h,w,"answers",v,"; nearest sheet",q); seen.add(j); answers[j]=v
assert put==sum(answers.values()) and len(seen)==len(X),("answers beyond their sheet",put,sum(answers.values()),len(seen),len(X)); print(len(X),"pieces on",len(R),"sheets, %.0f cm2 read; pixels answered twice"%A,twice)
sr={b[0]:b for b in B}
if ROT: open(O+"/sheets.tsv","w",newline="\n").write("sheet\tfile\theight\twidth\tread_cm2\trow_0\trow_r\trow_c\tcol_0\tcol_r\tcol_c\tmesh_rows\tmesh_cols\n"+"".join(f"{i}\t{n}\t{h}\t{w}\t{a:.2f}\t{ORG[i][0]/sr[i][4]:.3f}\t{ce/(f*sr[i][4]):.6f}\t{si/(f*sr[i][4]):.6f}\t{ORG[i][1]/sr[i][5]:.3f}\t{-si/(f*sr[i][5]):.6f}\t{ce/(f*sr[i][5]):.6f}\t{TS[i][2]}\t{TS[i][3]}\n" for i,n,h,w,a in R))
else: open(O+"/sheets.tsv","w",newline="\n").write("sheet\tfile\theight\twidth\tread_cm2\tmesh_rows_a_pixel\tmesh_cols_a_pixel\tmesh_rows\tmesh_cols\n"+"".join(f"{i}\t{n}\t{h}\t{w}\t{a:.2f}\t{1/(f*sr[i][4]):.6f}\t{1/(f*sr[i][5]):.6f}\t{TS[i][2]}\t{TS[i][3]}\n" for i,n,h,w,a in R))
F=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",26)   # overviews: all sheets, mean of the nets, 56 um a pixel, as one outside that face sees it, dark on light
for q,P in TH.items():
    X,Y,x,y,hm,pos=7600,0,20,20,0,[]
    for s,i in P:
        if x+i.shape[1]+20>X: x=20; y+=hm+50; hm=0
        pos.append((x,y,s,i)); x+=i.shape[1]+20; hm=max(hm,i.shape[0])
    Z=Image.new("L",(X,y+hm+100),200); d=ImageDraw.Draw(Z)
    for x,y_,s,i in pos: Z.paste(Image.fromarray(i),(x,y_+30)); d.text((x,y_),s,fill=0,font=F)
    c=1e4/(9.362*K); b=Z.size[1]-30; d.line((20,b,20+5*c,b),fill=0,width=5); d.text((40+5*c,b-20),"5 cm   answers of three nets, mean; not checked",fill=0,font=F); k_=min(1,7800/max(Z.size)); Z=Z.resize((int(Z.size[0]*k_),int(Z.size[1]*k_)),Image.LANCZOS) if k_<1 else Z; Z.save(f"{O}/overview.jpg" if CORE else f"{O}/overview-{NM[q].replace('_','-')}.jpg",quality=90); print("overview",q,Z.size)
READ=f"""# Ink maps of {SC}: Reader V3, Reader V4 and Studio on {len(R)} sheets, {A:,.0f} cm2

**These are answers of nets, not checked ink.** A mark here is no proof of a letter: these nets also mark fibres, cracks and the backs of sheets. Everything is here as it came out. We give no reading here.
{NOTE}
- **Surface:** our own unwrap [{SET}]({W}{SC}/segments/{SET}/); the sheets have its names. Its guessed ground (`filled.png` 210) is not answered.
- **Read:** both faces of every sheet, 17 layers along the normal, 9.362 um apart. `_large_y`: the face towards large y of the scan, `_small_y`: the one towards small y. Which one is written has not been settled.
- **Which way round:** all maps of a sheet lie on the same grid. Shown as stored (rows down, columns to the right) you see the face `_large_y` as someone before it sees it. For `_small_y` turn the columns round (`[:, ::-1]`), otherwise it is a mirror image.
- **Trained on this papyrus?** {J.get('trained') or 'Not as far as we know from what the authors name.'}
- **A new kind of ground for the nets:** loose sheets in a stack are not what the three were made for, as far as we know, so nothing shows how far their answers can be trusted here.

## Files
- `maps/*.parquet`: a row a sheet: `id`, `height`, `width`, `read_cm2`, `v3_large_y`, `v4_large_y`, `st_large_y`, `v3_small_y`, `v4_small_y`, `st_small_y` and `mask`. Each map is `height` x `width` bytes, row by row, a pixel 9.362 um. 0: not read, else `p = (value - 1) / 252`, in 64 steps. `mask`: 0 not read, 1 near the edge of what was read (less certain), 2 read.
- `sheets.tsv`: every sheet with its file, and how many mesh rows and columns a pixel is: pixel (r, c) lies at node (r x `mesh_rows_a_pixel`, c x `mesh_cols_a_pixel`) of its tifxyz.
- `overview-large-y.jpg`, `overview-small-y.jpg`: all sheets, mean of the three nets, each face as someone before it sees it; dark is ink in the nets' eyes.
- `boxes/`: the parts of the sheets as the rented machines read them.
- `files.tsv`: sha256, bytes and path of every file but the boxes.

```python
# pip install pyarrow numpy
import numpy as np, pyarrow.parquet as pq
r = pq.read_table("maps/{R[0][1]}").slice(0, 1).to_pylist()[0]
nets = [np.frombuffer(r[k + "_large_y"], np.uint8).reshape(r["height"], r["width"]) for k in ("v3", "v4", "st")]
mean = np.where(np.min(nets, 0) > 0, (np.mean(nets, 0) - 1) / 252, 0)
```

## Credit
[Reader V3](https://huggingface.co/domenicor046/reader-v3) and [Reader V4](https://huggingface.co/domenicor046/reader-v4) by Domenico Russo (MIT); [Studio](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), soft-loss release of 23 October 2026, by Priyank Aranke: the `st_` maps are CC BY-NC 4.0, for non-commercial use with credit. Scan: Vesuvius Challenge, under its data terms. Run with [nwc](https://github.com/SuperOptimizer/nwc), December 2026.
"""
def swap(a,b):
    global READ
    assert READ.count(a)==1,(READ.count(a),a[:80]); READ=READ.replace(a,b)
if ONE:
    swap("- **Read:** both faces of every sheet, 17 layers along the normal, 9.362 um apart. `_large_y`: the face towards large y of the scan, `_small_y`: the one towards small y. Which one is written has not been settled.","- **Read:** one face of every sheet, the one towards large y of the scan, 17 layers along the normal, 9.362 um apart. "+J["why"])
    swap("Shown as stored (rows down, columns to the right) you see the face `_large_y` as someone before it sees it. For `_small_y` turn the columns round (`[:, ::-1]`), otherwise it is a mirror image.","Shown as stored (rows down, columns to the right) you see the face as someone before it sees it, no mirror image."+(f" The sheets were laid turned by {abs(ROT):.0f} degrees against their mesh, so that the fibres of the written face, and with them the lines, run from left to right; the lines may still stand on their head." if ROT else ""))
    swap(", `v3_small_y`, `v4_small_y`, `st_small_y`",""); swap("- `overview-large-y.jpg`, `overview-small-y.jpg`: all sheets, mean of the three nets, each face as someone before it sees it;","- `overview-large-y.jpg`: all sheets, mean of the three nets, the face as someone before it sees it;")
if CORE:   # the sheets of a rolled scroll
    swap("the one towards large y of the scan, 17 layers","the one towards the scroll's core, 17 layers"); swap("you see the face as someone before it sees it, no mirror image.","you see the face as someone at the core sees it, no mirror image, with z growing downwards. Which end was up when it was written is not known: turn a picture by half a turn, never mirror it.")
    swap("- **A new kind of ground for the nets:** loose sheets in a stack are not what the three were made for, as far as we know, so nothing shows how far their answers can be trusted here.","- **New ground for the nets:** "+J["ground"]); swap("- `overview-large-y.jpg`: all sheets, mean of the three nets, the face as someone before it sees it;","- `overview.jpg`: all sheets, mean of the three nets, the face as someone at the core sees it;"); READ=READ.replace("_large_y","_core")
if J.get("boxes"): swap("- `boxes/`:",f"- `{J['boxes']}/`:")
if ROT: swap("and how many mesh rows and columns a pixel is: pixel (r, c) lies at node (r x `mesh_rows_a_pixel`, c x `mesh_cols_a_pixel`) of its tifxyz.","and where its pixels lie: pixel (r, c) is at node row `row_0` + r x `row_r` + c x `row_c`, node column `col_0` + r x `col_r` + c x `col_c` of its tifxyz.")
open(O+"/README.md","w",newline="\n",encoding="utf8").write(READ)
P=sorted(os.path.relpath(os.path.join(d,g),O).replace(os.sep,"/") for d,_,l in os.walk(O) for g in l if g!="files.tsv"); open(O+"/files.tsv","w",newline="\n").write("sha256\tbytes\tpath\n"+"".join(f"{hashlib.sha256(open(O+'/'+p,'rb').read()).hexdigest()}\t{os.path.getsize(O+'/'+p)}\t{p}\n" for p in P)); print(len(P),"files, %.0f MB"%(sum(os.path.getsize(O+"/"+p) for p in P)/1e6))
if "-pub" in sys.argv: r=subprocess.run([sys.executable,H+"/max-wt/atlas/tools/atlas/pub.py",O,J["maps"],"-n","8","--readall","--grow","README.md,files.tsv,sheets.tsv"],stdin=sys.stdin,capture_output=True,text=True); print((r.stdout.strip().split("\n") or [""])[-1][-300:]); sys.exit(r.returncode)   # (on a rented machine: the login is on stdin)
if "-up" in sys.argv: r=subprocess.run(["sh","new/up.sh",O,J["maps"],"--grow","README.md,files.tsv,sheets.tsv"],capture_output=True,text=True); print(r.stdout.strip()[-300:])
