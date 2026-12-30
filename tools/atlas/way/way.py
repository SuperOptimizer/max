"""way.py: from an unwrap on ash2txt to ink pictures without a hand on it.
way.py in ID STOP      strips/ID/spec.json (or strip.json in the unwrap's folder, whose address is in strips/ID/url.txt) -> the map fetched, checked and unpacked (new/ID), pieces planned, air threshold measured, box files made, README and boxes up, and the list for the cards: win/spot/in/NAME.txt. If the price comes out above STOP nothing is listed
way.py outer ID CM,..  a second, small list: these places on both sides, to compare the two
way.py follow ID JOB   finished maps fetched every five minutes, pictures drawn as their ground is whole; they go up when somebody has looked and touched strips/ID/GO (seen()); after the last box the overview, the rows search and a note NOTE.txt; ends then
ID: the scroll's number, with R behind it for a reserved part: then everything goes to RESERVED folders, no search is made and nothing is said of places"""
import os; HOME=os.path.expanduser("~").replace(chr(92),"/")
import csv,glob,hashlib,json,os,re,shutil,subprocess,sys,tarfile,time,urllib.request
os.chdir(HOME+"/inkgen/atlas"); Y=os.environ.get("WAYPY") or os.getcwd().replace("\\","/")+"/venv/Scripts/python.exe"; M=HOME+"/max-wt/atlas/tools/atlas/"; W="https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; PRICE=.028   # dollars for 100 cm2 of one side, from 1447 and 0211
run=lambda *a,**k: subprocess.run([Y,*map(str,a)],check=True,text=True,capture_output=True,encoding="utf8",errors="replace",**k).stdout.strip()
say=lambda *a: print(time.strftime("%H:%M",time.gmtime()),*a,flush=True); FAR=os.environ.get("FAR")   # (this runs on a rented machine, for farplan.py. 1: up to the bits on which the air threshold is measured; 2: from the box files on)
def get(u,f=None):   # a connection that ends early gives a short file and no error: the length is checked, and the rest fetched from where it broke off
    f and os.path.exists(f+".t") and os.remove(f+".t")
    for i in range(12):
        try:
            n=os.path.getsize(f+".t") if f and os.path.exists(f+".t") else 0
            with urllib.request.urlopen(urllib.request.Request(u,headers={"Range":f"bytes={n}-"} if n else {}),timeout=60) as r:
                if not f: return r.read()
                n=n if r.status==206 else 0; N=r.headers.get("Content-Length"); N=N and n+int(N)
                with open(f+".t","ab" if n else "wb") as g: shutil.copyfileobj(r,g,1<<20)
            if N and os.path.getsize(f+".t")!=N: raise OSError(f"{os.path.getsize(f+'.t')} of {N} bytes")
            return os.replace(f+".t",f)
        except OSError as e: err=e; time.sleep(5*i)
    raise SystemExit(f"{u}: {type(err).__name__} {getattr(err,'code','')}")
PRIVATE=()   # scrolls whose ink stays with us: none since 28 December 2026
CARD="file:///root/atlas/priv"
NOLABELS=("PHerc1451","PHerc0332","PHerc0306B","PHerc0343")   # scrolls that nets are judged on: read and published, never made into labels
def room(gb=15 if os.environ.get("FAR") else 40):   # the laptop's disk: a program that writes much waits while less is free (28 December 2026: 50 GB went and came back within ten minutes)
    import shutil,time; t=0
    while shutil.disk_usage(os.path.expanduser("~")).free<gb*1e9:
        if t%20==0: print("waiting: under",gb,"GB free",flush=True)
        t+=1; time.sleep(30)
def spec(i):
    f=f"strips/{i}/spec.json"
    if not os.path.exists(f): u=open(f"strips/{i}/url.txt").read().strip().rstrip("/"); J=json.loads(get(u+"/strip.json")); J["url"]=u; json.dump(J,open(f,"w"),indent=1)
    J=json.load(open(f)); J={**json.load(open("strips/extra.json")).get(J["scroll"],{}),**J}; J["R"]=J["part"]=="reserved"; J["nolabels"]=J["scroll"] in NOLABELS; assert J["R"]==i.endswith("R"),"part and name do not agree"; J["unwrap"]=J["url"].split("/")[-1]; J["name"]=J["scroll"]+("-RESERVED" if J["R"] else ""); assert J["R"]==("RESERVED" in J["unwrap"]),"a reserved part must lie in a RESERVED folder"
    q=re.search(r"-([\d.]+)um-.*/(\d)/?$",J["scan"]); assert q and abs(float(q[1])*2**int(q[2])/J["um"]-1)<.01,f"the strip's voxel is {J['um']} um, but its scan {J['scan'][-60:]} is another size: the wrong level?"   # (PHercMANB, 29 December 2026: strip.json named level 0 for places on level 2)
    J["maps"]=f"{J['scroll']}/representations/predictions/ink/reader-v3-v4-studio-{J['unwrap']}"; J["seg"]=f"{J['scroll']}/segments/{J['unwrap']}/ink/reader-v3-v4-studio"; return J
BUCKET="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
def copy(u):   # which copy of a scan the nets read: ours if it was packed at volcomp q 2 or finer; else the bucket's lossless one of the same scan (ct.url), or an end: q 8 costs ink (docs/ink3d.md), and PHerc0826 was listed on it
    if "ash2txt" not in u: return u
    c=json.loads(get(u.rstrip("/")+"/zarr.json"))["codecs"][0]["configuration"].get("codecs",[{}])[0]; q=c.get("configuration",{}).get("q") if c.get("name")=="volcomp" else 0
    if q is not None and q<=2: return u
    b=BUCKET+u.split("/volcomp/")[1].rstrip("/"); get(b.replace(".zarr/","-fast-q1-c64-v0.3.2.vcd3d.zarr/")+"/zarr.json"); say(f"our copy of this scan is q {q}: the bucket's lossless one is read instead"); return b
def fill(t,o,J):
    s=open(t,encoding="utf8").read()
    for k,v in J.items(): s=s.replace("@"+k+"@",str(v))
    assert not re.search(r"@[A-Z0-9]+@",s),(t,re.findall(r"@[A-Z0-9]+@",s)); assert not re.search(os.path.basename(HOME)+"|/root|C:/",s); os.makedirs(os.path.dirname(o),exist_ok=True); open(o,"w",encoding="utf8",newline="\n").write(s)
def conf(i,J):
    h,w=open(f"new/{i}/s.txt").read().split()[:2]; cm=8e-4*J["um"]; L=J.get("leave") or []; w=int(w); why=J.get("leave_why") or [""]*len(L); L=[(a,w if b<0 else b) for a,b in L]
    lv="".join(("; " if n else ", except ")+f"columns {a:,} to {b:,} ({(b-a)*cm:.0f} cm{', '+y if y else ''})" for n,((a,b),y) in enumerate(zip(L,why))); bar=J.get("bar"); fall=J.get("z_along_rows")=="falling"
    return dict(SCROLL=J["scroll"],UNWRAP=J["unwrap"],LEAVE=lv,BAR=f"{bar:,}" if bar else "",ROWS=f"{int(h):,}",COLS=f"{w:,}",UM="%.3f"%J["um"],SCAN=J["scan"].split("/volumes/")[1].split(".zarr")[0]+(f", level {J['scan'][-1]}" if J["scan"][-1]!="0" else ""),PX="%.2f"%(8*J["um"]/9.362),
        FIRST=open(f"new/{i}/pieces.txt").readline().split("\t")[0][4:],SEEN="",PART="lower strip" if bar else "strip",ZDIR="falling" if fall else "rising",FOLDER="reader-v3-v4-studio-"+J["unwrap"],
        HELD=f"**Nothing here comes from the top third held back for the Grand Prize.** On the scan that was read the bar lies at z {bar:,}; no window of any net reached up to it." if bar else "This scroll has no part that is held back for the Grand Prize.",
        HELDS=f"Nothing here comes from the top third held back for the Grand Prize (it begins at z {bar:,})." if bar else "This scroll has no part that is held back for the Grand Prize.",TRAINED=J.get("trained") or "None of the three nets is known to have been trained on this papyrus, by what their authors name.")
def lower(J):   # the strip on which the part below the bar was read: the newest of the scroll's public unwraps that has ink and is no reserved one; None: that part was not read
    def there(u):
        for k in range(4):
            try:
                with urllib.request.urlopen(u,timeout=60) as r: return r.read()
            except urllib.error.HTTPError as e:
                if e.code==404: return b""
            except OSError: time.sleep(5)
        raise SystemExit(u+": no answer")
    for g in sorted(re.findall(r'href="(max-unroll[^"/]+)/"',there(W+J["scroll"]+"/segments/").decode()),reverse=True):
        if "RESERVED" not in g and there(f"{W}{J['scroll']}/segments/{g}/ink/reader-v3-v4-studio/README.md"): return g
def tolower(i,J):   # the two READMEs of a reserved part name that strip
    if not J["R"]: return
    if J.get("whole"):   # the only unwrap of the scroll, read over its whole height, the held-back third with it
        third=f"This strip goes through the whole height of the papyrus. Its top third (z {J['bar']:,} and above in the scan that was read) is held back for the Vesuvius Challenge's Grand Prize."
        R=((r"(# RESERVED: ink maps of )the top part of (.*)",r"\1\2, whole height"),(r"\*\*RESERVED\. This is the top third .*? held back for the Vesuvius Challenge's Grand Prize\. Nobody who enters the ink prize may train on it: not on these maps","**RESERVED. "+third+" Nobody who enters the ink prize may train on that part: not on its maps"),(r"on pictures of them, not on anything made with them","on pictures of it, not on anything made with them"),(r" Read here is its ground above the bar.*?Read the unwrap's README first"," All of it was read. Read the unwrap's README first")),((r"\*\*RESERVED: the top third .*? Nobody who enters the ink prize may train on these pictures or on anything made with them","**RESERVED. "+third+" Nobody who enters the ink prize may train on pictures of that part or on anything made with them"),(r", and only the ground from z .*?\)\.\n",".\n"))
        for f,q in zip((f"strips/{i}/live/README.md",f"strips/{i}/seg/README.md"),R):
            s=open(f,encoding="utf8").read()
            for x,y in q: s,k=re.subn(x,lambda m:m.expand(y),s,count=1,flags=re.S if "Read here" in x or "only the ground" in x else 0); assert k==1,(f,x)
            open(f,"w",encoding="utf8",newline="\n").write(s)
        return
    g=lower(J); q=f"an unwrap of its own, which lies in [the same scroll's folder]({W}{J['scroll']}/segments/)"
    for f,t in ((f"strips/{i}/live/README.md",f"an unwrap of its own: [reader-v3-v4-studio-{g}]({W}{J['scroll']}/representations/predictions/ink/reader-v3-v4-studio-{g}/)"),(f"strips/{i}/seg/README.md",f"[an unwrap of its own]({W}{J['scroll']}/segments/{g}/ink/reader-v3-v4-studio/)")):
        s=open(f,encoding="utf8").read()
        if q not in s: continue   # (written by hand)
        s=s.replace(q,t) if g else s.replace("The part below the bar was read on "+q,"The part below the bar has not been read").replace("it was read on "+q,"it has not been read"); assert g or q not in s; open(f,"w",encoding="utf8",newline="\n").write(s)
def readme(i,J,state):
    C=conf(i,J); C["STATE"]=state.replace(", `volumes/`","") if J["nolabels"] else state; C["KNOWN"]=J["known"]+"\n\n" if J.get("known") else ""; C["VCT"]=" (vctomo)" if "vctomo" in J["scan"] else ""; C["HOLDV"]=" Ground on which nets are tested, as listed in the unwrap's `never-train.tsv` or known from elsewhere, and "+(f"{J['holdmm']:g} mm" if J.get("holdmm") else "2.5 to 3 mm")+" round it, is left unknown (0) in the volumes; the maps and pictures show it."+(" So are 2 mm to each side of the flat planes at which the count of the turns slips (the unwrap's `flat-slips.tsv`)." if J.get("slips") else "")+("" if J.get("holdmm") else WARN) if J.get("holdbox") else ""; C["HOLDV"]+=" So is a strip of 2 mm to each side of places where the count of the turns jumps." if os.path.exists(f"new/{i}/s.jump.u8") else ""; f=f"strips/{i}/SEEN.txt"; C["SEEN"]="\n\n"+open(f,encoding="utf8").read().strip() if os.path.exists(f) else ""; f=f"strips/{i}/TEAM.txt"; C["TEAM"]=open(f,encoding="utf8").read().strip()+"\n\n" if os.path.exists(f) else ""
    E=json.load(open(f"strips/{i}/end.json")) if os.path.exists(f"strips/{i}/end.json") else {}; gap=(J["bar"]-E["end"])*J["um"]/1000 if E else 0
    if gap>1: C["HOLDV"]+=f" The unwrap ends at z {E['end']:,}, about {gap:.0f} mm below the part held back for the Grand Prize (z {J['bar']:,} and up); what lies between was not laid."
    if E.get("slab",9)<5: pass   # (nothing of the slab is in this strip)
    elif J.get("bar") and J.get("top") and not J["nolabels"]: a,b=map(int,J["top"].split(":")); C["HOLDV"]+=f" **The 6 mm of the papyrus right below the part held back for the Grand Prize (z {a:,} to {b:,}) are kept apart: their labels lie in `volumes/HELDOUT-TOP/`, and we never teach a net on them. They are there to judge a net on ground above what it was taught on. The volumes in `volumes/` itself end 3 mm below that slab.** Inside the slab, places within 3 mm of ground that a net was taught on before are left unknown. The maps go up to the bar."
    elif J.get("top") and not J["nolabels"]: C["HOLDV"]+=f" **The highest third of the scroll (z {J['top']:,} and more on the scan that was read) is kept apart: its labels lie in `volumes/HELDOUT-TOP/`, and we never teach a net on them. They are there to judge a net on ground above what it was taught on, as the prize does. The volumes in `volumes/` itself end 3 mm below that height.**"
    own=os.path.exists(f"strips/{i}/README.tpl") and os.path.exists(f"strips/{i}/conf.json")   # its text was written by hand
    if own: run("strips/rdme.py",i,state); C["SEEN"]="\n\n"+json.load(open(f"strips/{i}/conf.json",encoding="utf8")).get("SEEN","").strip()
    else: fill("strips/reserved.tpl" if J["R"] else "strips/lower.tpl",f"strips/{i}/live/README.md",C)
    if J["nolabels"] and not own:
        f=f"strips/{i}/live/README.md"; L=[l for l in open(f,encoding="utf8").read().split("\n") if not l.startswith("A volume holds")]; k=[n for n,l in enumerate(L) if l.startswith("- `volumes/BOX.tar`")]; assert len(k)==1; L[k[0]]="- **No label volumes: ink nets are judged on this scroll, so please do not train them on these maps.**"; assert L[0].startswith("# "); L[1:1]=["","**Nets are judged on this scroll: it is a test, not training data.** Nothing of it goes into our own training, no label volumes are made of it, and nobody should teach an ink or fibre net on these maps."]; open(f,"w",encoding="utf8",newline="\n").write("\n".join(L).replace("So the `st_` maps, and the volumes made with them, are","So the `st_` maps are"))
    if J.get("gaps") and not own:   # gaps.py's sentence
        f=f"strips/{i}/live/README.md"; L=open(f,encoding="utf8").read().split("\n"); k=[n for n,l in enumerate(L) if l.startswith("- `boxes.csv`")]; assert len(k)==1; L.insert(k[0],f"- `filled-gaps{'-RESERVED' if J['R'] else ''}.png`: **narrow gaps that were read as well, {J['gaps']:.0f} cm2 on the whole strip.** The unwrap marks single nodes as uncertain in the midst of good ground. Where such a gap is one or two nodes wide and the surface runs straight through it (within 1 voxel), and no cut, fold or step of the turn's number lies there, it was read like the ground beside it. The picture has the rows and columns of the unwrap's map, a bit a node, white where a gap was filled: leave these nodes out and you have the unwrap's own grades."); open(f,"w",encoding="utf8",newline="\n").write("\n".join(L))
    rg=(json.load(open(f"strips/{i}/far.json")).get("regraded") if os.path.exists(f"strips/{i}/far.json") else None)
    if rg and not own:   # early.py: read before the unwrap's last check
        un=json.load(open(f"strips/{i}/early.json"))["now_good_not_read_cm2"]
        f=f"strips/{i}/live/README.md"; L=open(f,encoding="utf8").read().split("\n"); k=[n for n,l in enumerate(L) if l.startswith("- `boxes.csv`")]; assert len(k)==1; L.insert(k[0],f"- **Read before the unwrap's last check.** These maps were read while the last check of the unwrap's geometry was still running. It marked {rg[1]:.0f} cm2 of what was read as uncertain. The pictures leave that ground out; the files in `maps/` still hold it. Lay the unwrap's layer `g` over them, where only grades 2 and 3 count, and you have what the pictures show, {rg[0]:.0f} cm2. The check also found {un:.0f} cm2 good that had been left out before, mostly narrow gaps and rims: they were not read, and are mid grey."); open(f,"w",encoding="utf8",newline="\n").write("\n".join(L))
    if os.path.exists(f"strips/{i}/WALL.txt"): import wallnote; f=f"strips/{i}/live/README.md"; s=wallnote.put(open(f,encoding="utf8").read(),open(f"strips/{i}/WALL.txt",encoding="utf8").read()); open(f,"w",encoding="utf8",newline="\n").write(s)
    fill("strips/segR.tpl" if J["R"] else "strips/segL.tpl",f"strips/{i}/seg/README.md",C)
    tolower(i,J)
    if J["nolabels"]: f=f"strips/{i}/seg/README.md"; s=open(f,encoding="utf8").read(); q="**Answers of nets, not checked ink.**"; assert s.count(q)==1; s=s.replace(q,"**Nets are judged on this scroll: it is a test, and nobody should train a net on it.** Nothing of it goes into our own training.\n\n"+q); open(f,"w",encoding="utf8",newline="\n").write(s.replace("with the label volumes and how it all was made","and how it all was made (no label volumes: nets are judged on this scroll)"))
    if os.path.exists(f"strips/{i}/NEAR.txt"): f=f"strips/{i}/seg/README.md"; L=open(f,encoding="utf8").read().split("\n"); k=[n for n,l in enumerate(L) if l.startswith("- `overview-grades.jpg`")]; assert len(k)==1; L[k[0]+1:k[0]+1]=open(f"strips/{i}/NEAR.txt",encoding="utf8").read().strip().split("\n"); open(f,"w",encoding="utf8",newline="\n").write("\n".join(L))   # close pictures
    k=json.load(open(f"strips/{i}/far.json")).get("rims",0) if os.path.exists(f"strips/{i}/far.json") else 0
    if not own: seams(i,k,C) if k else lines(i)
    from words import words
    for d in ("live","seg"): f=f"strips/{i}/{d}/README.md"; s=open(f,encoding="utf8").read(); open(f,"w",encoding="utf8",newline="\n").write(words(s,J["scroll"]))   # the sentences on readings
def lines(i):   # no piece of the strip kept its rims: both READMEs say what the straight lines are
    for d,q,t in (("live","The plain mean of the three nets is not stored: take it from the three.","\n\nPieces were read 736 pixels wide, one every 640, and near its rim a net answers a little differently. Faint straight lines every 640 pixels (6 mm), up and down and across, in the maps and in the pictures, come from that and not from the papyrus."),("seg","Half size, 18.7 um a pixel."," The faint straight lines every 6 mm come from the reading, which goes piece by piece, and not from the papyrus.")):
        f=f"strips/{i}/{d}/README.md"; s=open(f,encoding="utf8").read()
        if s.count(q)==1: open(f,"w",encoding="utf8",newline="\n").write(s.replace(q,q+t))
def seams(i,k,C):   # the maps keep the pieces' rims and the pictures were drawn from maps faded over them (fade.py): said in both READMEs; k: map files with rims
    n=len(open(f"strips/{i}/maps.txt").read().split()); some="" if k==n else f" {k} of the {n} files have these columns; between pieces of the others the lines still show."+(" "+open(f"strips/{i}/SEAMS.txt",encoding="utf8").read().strip() if os.path.exists(f"strips/{i}/SEAMS.txt") else "")
    f=f"strips/{i}/live/README.md"; s=open(f,encoding="utf8").read(); L=s.split("\n"); a=[m for m,l in enumerate(L) if l.startswith(("| `v3_core`","| `v3_outer`"))]; assert a
    L.insert(a[-1]+1,"| `v3_core_rim`, `v4_core_rim`, `st_core_rim` | what the nets answered round the piece's own ground, on a raster of `pheight` x `pwidth` pixels whose corner lies at `ptop`, `pleft` of the whole map; 0 on the piece's own ground |"); s="\n".join(L); q="The plain mean of the three nets is not stored: take it from the three."; assert s.count(q)==1
    s=s.replace(q,q+f"\n\nPieces were read 736 pixels wide, one every 640, and near its rim a net answers a little differently. `*_core` maps laid side by side therefore show faint straight lines every 640 pixels. The pictures do not: there neighbours are faded into one another over the 96 pixels they share, with the `*_rim` columns (weights rising from 0 at a piece's rim to 1 at 96 pixels in, on the logits).{some}"); open(f,"w",encoding="utf8",newline="\n").write(s)
    f=f"strips/{i}/seg/README.md"; s=open(f,encoding="utf8").read(); q="Half size, 18.7 um a pixel."; assert s.count(q)==1; open(f,"w",encoding="utf8",newline="\n").write(s.replace(q,q+" Neighbouring pieces of the reading are faded into one another over .9 mm"+(", where both were kept whole." if some else ".")))
up=lambda d,f: subprocess.run(["sh","new/up.sh",d,f,"--grow","README.md"],capture_output=True,text=True).stdout.strip().split("\n")[-1]
WARN=" **A warning for whoever trains on them: the labels begin 2.5 mm from that ground, on the same turn of the sheet and on the turns beside it. If a net is to be tested there and your rule asks for more distance (ours is 3 mm), cut them back first.**"
HOLDUM=3000   # labels stay at least this far from held-out ground, whatever the list says: the trainer's rule (the volumes of before 28 Dec 2026 have the list's 2,500)
def drawn(J,scan,q):   # the windows of the drawn-ink judge (data/drawn-judge.tsv: first corner and side in voxels of a scan's level) as boxes with HOLDUM round them: no label volume of any scroll may teach them. Windows on another scan cannot be placed here: then no strip with volumes is listed, unless spec.json says "drawn_elsewhere": why
    B=[]; far=set()
    for l in open(HOME+"/max-wt/atlas/data/drawn-judge.tsv",encoding="utf8"):
        c=l.rstrip("\n").split("\t")
        if l[0]=="#" or c[0]=="label" or "PHerc"+re.search(r"pherc(\d{4}[a-z]?)",c[0]).group(1).upper()!=J["scroll"]: continue
        if c[1].split("-")[0]!=scan: far.add(c[1]); continue
        k=2**int(c[2])/q; m=HOLDUM/J["um"]+8; z=[float(v)*k for v in c[4:7]]; B.append([v-m for v in z]+[v+float(c[7])*k+m for v in z])
    assert not far or J.get("drawn_elsewhere"),f"{J['scroll']}: places of the drawn-ink judge lie on another scan and cannot be cut out here: {sorted(far)}"
    B and say(len(B),"places of the drawn-ink judge left out of the label volumes"); return B
def side(J,i,f): p=f"strips/{i}/side/{f}"; return open(p,"rb").read() if os.path.exists(p) else get(J["url"]+"/"+f)   # a file beside the unwrap's map; at home as long as the folder is not public yet
def hold(i,J):   # ground nets are judged on (data/heldout-ink.tsv and the unwrap's own never-train.tsv), as boxes on the level that is read, wider all round by what the list asks for (round_um), as in the layer "hold" of the unwrap: strips/i/hold.json
    q=2**int(J["scan"][-1]); scan=J["scan"].split("/volumes/")[1].split("-")[0]; B=[]
    pr=HOME+"/ink/private/heldout-ink.tsv"; own=os.path.exists(pr) and J["scroll"] in open(pr,encoding="utf8").read()   # a scroll whose places stay out of the repository
    for l in open(pr if own else HOME+"/max-wt/atlas/data/heldout-ink.tsv",encoding="utf8"):
        c=l.rstrip("\n").split("\t")
        if l[0]=="#" or c[0]=="not_for" or c[1]!=J["scroll"] or c[2] not in (scan,"*") or "ink" not in c[0]: continue
        assert c[4]!="-",f"{J['scroll']}: the whole scan is held out: {c[-1]}"; m=max(float(c[10]),HOLDUM)/J["um"]+8; B.append([float(v)/q-m for v in c[4:7]]+[float(v)/q+m for v in c[7:10]])
    B+=drawn(J,scan,q)
    if os.path.exists(f"strips/{i}/side/never-train.tsv") or "never-train.tsv" in open(f"new/{i}/files.tsv").read():
        L=[l.rstrip("\n").split("\t") for l in side(J,i,"never-train.tsv").decode().splitlines() if l and l[0]!="#"]; H=L[0]; k=[H.index(n) for n in ("z0","y0","x0","z1","y1","x1")]; n=[([float(c[j]) for j in k],max(float(c[H.index("round_um")]),HOLDUM)/J["um"]+8) for c in L[1:]]; assert n; B+=[[v-m for v in b[:3]]+[v+m for v in b[3:]] for b,m in n]
    if J.get("bar"):
        J["top"]=f"{J['bar']-int(6000/J['um'])}:{J['bar']}"   # the 6 mm below the bar stay a judge for ever: the card cuts the volumes there (ink.py's TOP), 3 mm between them and what is taught
        t=HOME+"/ink/tch/arm/slab-taught.tsv"; z0=J["bar"]-int(6000/J["um"]); m=HOLDUM/J["um"]+8; k=0   # cubes in or near that slab that nets were taught on already: blank in the slab, with 3 mm round them
        for l in open(t,encoding="utf8"):
            c=l.rstrip("\n").split("\t")
            if l[0]=="#" or c[0]!=J["scroll"]: continue
            assert c[1]==scan,(J["scroll"],"places taught before are listed for scan",c[1],"and not for",scan); p=[float(v) for v in c[2:5]]; h=float(c[5])+m; k+=1
            if p[0]+h>z0: B.append([max(z0,p[0]-h),p[1]-h,p[2]-h,p[0]+h,p[1]+h,p[2]+h])
        say(k,"places that nets were taught on near the slab under the bar")
    if J.get("flat_slips"):   # flat planes at which the count of the turns slips (the unwrap's own search): 2 mm to each side of the plane, inside its box
        L=[l.split("\t") for l in side(J,i,J["flat_slips"]).decode().splitlines() if l and l[0]!="#"]; H=L[0]; k=[H.index(n) for n in ("z0","y0","x0","z1","y1","x1")]; m=2000/J["um"]+8
        for c in L[1:]: b=[float(c[j]) for j in k]; a="zyx".index(c[H.index("axis")]); p=float(c[H.index("plane")]); b[a]=max(b[a],p-m); b[a+3]=min(b[a+3],p+m); B.append(b)
        say(len(L)-1,"places where the count slips along a plane"); J["slips"]=len(L)-1
    if B: json.dump(B,open(f"strips/{i}/hold.json","w")); J["holdbox"]="hold.json"; J["holdmm"]=HOLDUM/1000; say(len(B),"boxes that labels leave out")
def plan(i,J,d,leave):   # strip.py's plan of new/i in new/i/d; leave: columns that are context only
    N=f"new/{i}"; w=int(open(N+"/s.txt").read().split()[1]); A=[J["scroll"],copy(J["scan"]),J["um"],"--core",J.get("core","-n")]
    if J["R"]: A+=["--reserved"]+([] if J.get("whole") else ["--above",J["bar"]-320])
    elif J.get("bar"): A+=["--bar",J["bar"]]
    if leave: A+=["--leave",",".join(f"{a}:{w if b<0 else b}" for a,b in leave)]
    if J.get("holdbox"): A+=["--holdbox",os.path.abspath(f"strips/{i}/{J['holdbox']}")]
    if J["nolabels"]: A+=["--nolabels"]
    if os.path.exists(N+"/s.air.u8"): A+=["--blank","s.air.u8"]   # (where the scan shows nothing: the unwrap's layer. Its layer "jump", 2 mm round a place where another count steps to the next sheet, is not left out: the readers agree there nearly as well, docs/labels.md)
    A+=["--jobs",os.environ.get("JOBS","6")]; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); say(run(M+"strip.py","s",d,*A,cwd=N))
    if d=="d" and os.path.exists(f"strips/{i}/need.npz"): say(run(M+"way/again.py","cut",f"{N}/d",f"strips/{i}/need.npz",f"{N}/keep"))   # (a strip laid once more: only ground whose old answers do not hold is read; the rest is moved over, move.py)
    P=json.load(open(f"{N}/{d}/plan.json")); return P,sum(t["a"] for c in P for t in c["t"])*(80/92)**2
def boxup(D,F):   # the box files of D/pub/boxes up to folder F of ash2txt; all there or an end
    if FAR: return   # (farplan.py sends them)
    n=len(open(D+"/pieces.txt").readlines())
    for _ in range(4):
        say(up(D+"/pub",F)); k=len(set(re.findall(r'href="([^"]*\.npz)"',get(W+F+"/boxes/").decode())))
        if k==n: return n
    raise SystemExit(f"{k} of {n} boxes up")
def outer(i,cms):
    """places CM,CM,.. (middles) of a strip read on the core side, once more on both sides, 7.5 cm each: a list of its own, NAME-outer.txt"""
    J=spec(i); assert not J["R"]; w=int(open(f"new/{i}/s.txt").read().split()[1]); cm=8e-4*J["um"]; K=sorted((max(0,round((c-3.75)/cm)),min(w,round((c+3.75)/cm))) for c in map(float,cms.split(","))); L=[]; a=0
    for b,e in K: L+=[[a,b]] if b>a else []; a=max(a,e)
    L+=[[a,w]] if a<w else []; P,g=plan(i,J,"dout",L); O=f"new/{i}o"; os.makedirs(O+"/pub/boxes",exist_ok=True); shutil.rmtree(O+"/d",ignore_errors=True); shutil.move(f"new/{i}/dout",O+"/d"); F=J["maps"]+"/both-sides"; say(f"{g:.0f} cm2, both sides ${2*g*PRICE/100:.2f}")
    say(run(M+"boxes.py",O+"/d",O+"/pub/boxes",J["air"],W+F+"/boxes")); os.replace(O+"/pub/pieces.txt",O+"/pieces.txt"); open(O+"/pub/README.md","w",newline="\n").write(f"Places of {J['scroll']}'s strip {J['unwrap']} that were read on both sides as a check of the ink maps in the folder above: {cms} cm from the core, 7.5 cm each. `boxes/` holds their part of the unwrap's map.\n")
    n=boxup(O,F); shutil.copy(O+"/pieces.txt",f"{HOME}/win/spot/in/{J['name']}-outer.txt"); say("LISTED",J["name"]+"-outer.txt",n,"boxes; to be read on BOTH sides (no ONESIDE)")
def team(i,J):   # the scroll's published surfaces on our strip, and whether both count the same turns: strips/i/team, TEAM.txt for the README
    m,k,by=J["team"]; f=f"strips/{i}/centre.txt"
    try:
        os.path.exists(f) or get(J["url"]+"/centre-line-z-y-x.txt",f); say(run("strips/published.py","get",i,m,k,by).strip().split("\n")[-1]); run("strips/published.py","place",i,m,k,by); say([l for l in run("strips/upcount.py",i,by).split("\n") if l.startswith("all")])
    except (subprocess.CalledProcessError,OSError,AssertionError,SystemExit) as e: say("the team's surfaces did not work:",str(getattr(e,"stderr","") or e)[-400:])
def start(i,stop):
    if os.path.exists("strips/FARPLAN") and not FAR: sys.path.insert(0,"strips"); import farplan; return farplan.main(i,stop)
    room(); J=spec(i); N=f"new/{i}"; [os.makedirs(p,exist_ok=True) for p in (N+"/in",N+"/pub/boxes",f"strips/{i}/maps",f"strips/{i}/live",f"strips/{i}/seg")]; say(J["name"],J["unwrap"])
    if not os.path.exists(N+"/s.txt"):
        get(J["url"]+"/files.tsv",N+"/files.tsv"); get(J["url"]+"/strips.tsv",N+"/strips.tsv"); F=[l.split("\t") for l in open(N+"/files.tsv").read().splitlines()]; H={c[0]:next(x for x in c if re.fullmatch("[0-9a-f]{64}",x)) for c in F if c[0].startswith("map/unroll.map")}; P=[]
        for f in sorted(H):
            p=N+"/in/"+os.path.basename(f); P.append(p)
            for k in range(4):   # (PHerc1203's first part came short once and without an error: what has the wrong sum is fetched anew)
                os.path.exists(p) or get(J["url"]+"/"+f,p); h=hashlib.sha256()
                with open(p,"rb") as g:
                    while b:=g.read(1<<22): h.update(b)
                if h.hexdigest()==H[f]: break
                say(p,os.path.getsize(p),"bytes with the wrong sum, fetched anew"); os.remove(p); time.sleep(20)
            else: raise SystemExit(p+" has the wrong sum")
        with open(N+"/unroll.map","wb") as g:
            for p in P:
                with open(p,"rb") as r: shutil.copyfileobj(r,g,1<<22)
        [os.remove(p) for p in P]; run(M+"unmap.py","unroll.map","s","6",cwd=N); os.remove(N+"/unroll.map"); say("map here",open(N+"/s.txt").read().strip())
        if any(c[0]=="wall.npz" for c in F):   # (the scan's own wall is no papyrus: no ink and no "no ink" is written there)
            import numpy as np; get(J["url"]+"/wall.npz",N+"/wall.npz"); w=np.load(N+"/wall.npz",allow_pickle=False)["wall"]>0; g=np.memmap(N+"/s.g.u8","u1","r+",shape=w.shape); assert g.size==os.path.getsize(N+"/s.g.u8"); say("on the scan's wall, left out:",int((w&(g>1)).sum()),"places"); g[w]=0; g.flush(); g=None
        if J.get("gaps") is True: t=run(M+"way/gaps.py",N,J["um"],N+"/filled.png"); say(t); q=re.search(r"GAPS ([\d.]+) cm2",t); J["gaps"]=float(q.group(1)) if q else 0; q and os.replace(N+"/filled.png",N+"/pub/filled-gaps"+("-RESERVED" if J["R"] else "")+".png")
    if FAR!="2":
     T,Z=map(float,re.findall(r" on (\d\.\d+)",run(M+"way/hand.py",i))); z="rising" if Z>.5 else "falling"; say(f"a true view from the core side on {T:.2f}, z {z} down the rows ({Z:.2f})"); assert T>=.8 and J.get("core","-n")=="-n","the pictures of this strip would be mirror images: look"; assert max(Z,1-Z)>=.8 and J.setdefault("z_along_rows",z)==z,"which way z runs down the rows is not what the unwrap says: look"
     if not (J["R"] or J["nolabels"]): hold(i,J)
     P,a=plan(i,J,"d",J.get("leave")); f=f"{N}/d/strip.json"; q=json.load(open(f)); q["z_down"]=z=="rising"; json.dump(q,open(f,"w")); J["cm2"]=round(a); J["price"]=round(a*PRICE/100,2)
    if FAR=="1":   # 30 pieces for the air threshold, as airt.py draws them, in one small file: the scan's bits are read at home
        import numpy as np; sys.path.insert(0,M); import strip; S=strip.Strip(N+"/d"); q=[t for c in P for t in c["t"] if t["a"]>.2]; q=[q[int(k)] for k in np.random.default_rng(0).permutation(len(q))[:30]]; open(f"strips/{i}/bits.npz","wb").write(strip.box(S,[dict(P[0],t=q)]))
        json.dump({k:v for k,v in J.items() if k not in ("R","unwrap","name","maps","seg","nolabels")},open(f"strips/{i}/spec.json","w"),indent=1); return say(f"PLANNED {a:.0f} cm2, one side ${J['price']}")
    a=J["cm2"]; air=J.get("air")
    if not air: os.environ["AIRSCAN"]=J["scan"]; t=run("new/airt.py",N+"/d",30,f"{N}/air"); say(t); air=int(re.search(r"Otsu (\d+)",t).group(1)); shutil.rmtree(f"{N}/air")
    J["air"]=air; json.dump({k:v for k,v in J.items() if k not in ("R","unwrap","name","maps","seg","nolabels")},open(f"strips/{i}/spec.json","w"),indent=1); say(f"{a:.0f} cm2, one side ${J['price']}, air below {air}"); assert 60<=air<=130,"an odd air threshold: look"
    if J["price"]>stop: raise SystemExit(f"above the stop of ${stop}: not listed")
    if J.get("bar") and J.get("top") and not (J["R"] or J["nolabels"]):   # how much papyrus the slab under the bar has, and where the strip ends: those that open only files of the scan wholly below the bar end some mm short of it (PHerc0813, 0191), and the judge then comes from the whole strip
        import numpy as np; os.makedirs(f"strips/{i}/maps",exist_ok=True); t=run(M+"way/slab.py",i); say(t); sh=tuple(map(int,open(N+"/s.txt").read().split()[:2])); x=np.memmap(N+"/s.xyz.f4","f4","r",shape=(*sh,3))[::4,::4,0]; g=np.memmap(N+"/s.g.u8","u1","r",shape=sh)[::4,::4]
        E=dict(end=int(np.quantile(x[g>1]*2-.5,.9995)),slab=float(re.search(r"held-out places ([\d.]+)",t).group(1))); json.dump(E,open(f"strips/{i}/end.json","w")); x=g=None; say("counted ground ends at z",E["end"],"; the bar",J["bar"])   # (Windows removes no file that is still mapped: 0257 stopped at its very end on 28 December)
    room(); pr=J["scroll"] in PRIVATE; say(run(M+"boxes.py",N+"/d",N+"/pub/boxes",air,(CARD if pr else W+J["maps"])+"/boxes")); os.replace(N+"/pub/pieces.txt",N+"/pieces.txt"); n=len(open(N+"/pieces.txt").readlines())
    if not J["R"]: order(i,N,J)
    readme(i,J,f"being made. 0 of {n} boxes are read; pictures and maps follow"); shutil.copy(f"strips/{i}/live/README.md",N+"/pub/README.md")
    if pr:
        with tarfile.open(N+"/priv.tar","w") as t: [t.add(f,"boxes/"+os.path.basename(f),filter=lambda m: (setattr(m,"uid",0),setattr(m,"gid",0),setattr(m,"uname",""),setattr(m,"gname",""),m)[-1]) for f in sorted(glob.glob(N+"/pub/boxes/*.npz"))]
        say("PRIVATE:",N+"/priv.tar",os.path.getsize(N+"/priv.tar"),"bytes for the private store, to be unpacked in /root/atlas/priv")
    else: boxup(N,J["maps"])
    wait=os.path.exists(f"strips/{i}/WAIT"); wait or shutil.copy(N+"/pieces.txt",f"{HOME}/win/spot/in/{J['name']}.txt"); shutil.copy(N+"/pieces.txt",f"strips/{i}/order.txt"); run("strips/pics.py",i); [gone(p) for q in ("kind.u8","sup.u8","two.u8","ct.u8")+(("xyz.f4","grit.u8") if J["R"] else ("xyz.f4",) if os.path.exists(f"strips/{i}/slab-ground.npz") else ()) if os.path.exists(p:=f"{N}/s.{q}")]; say("READY, not listed (file WAIT): the side is looked at first;" if wait else "LISTED",J["name"]+".txt",n,"boxes",*([f"for the card: TOP={J['top']}"] if J.get("top") and not (J["R"] or J["nolabels"]) else []))
    if J.get("team") and not J["R"]: say("the team's surfaces are not laid on it here") if FAR else team(i,J)
def gone(p):   # a file that another program still reads stays: no reason to stop a list that is ready
    try: os.remove(p)
    except PermissionError: say("still in use, not removed:",p)
def order(i,N,J):   # what closes a picture first: boxes in the order of the pictures' centimetres with whole boxes of 1 or 2 chunks last, so that all cards end together
    L=open(N+"/pieces.txt").read().splitlines(); big=[l for l in L if int(l.split("\t")[2])>2]; L=big+[l for l in L if l not in big]; t=str(J.get("top") or "").split(":")[0]; e=int(t)+1 if J.get("bar") else 1<<30
    if t: Z=lambda l:int(re.search(r"-z(\d+)-",l.split("\t")[0]).group(1)); L.sort(key=lambda l:not (Z(l)+1536>int(t) and Z(l)<e+6000/J["um"]))   # the held-out part first: nets are judged on it before they are taught what lies below
    open(N+"/pieces.txt","w",newline="\n").write("".join(f"{n:03d}-{l[4:]}\n" for n,l in enumerate(L)))
def seen(i,J):   # what may go up: pictures drawn before strips/ID/GO was last touched (touch it after looking at them; "ALWAYS" in it: a scroll whose text is published). Staged as links in strips/ID/up, on reserved ground with RESERVED in each name. Readable text of an unpublished scroll is looked at here first
    D=f"strips/{i}/"; g=os.path.getmtime(D+"GO") if os.path.exists(D+"GO") else 0; g=1e12 if g and "ALWAYS" in open(D+"GO").read() else g; go=[]; wait=[]
    for k in ("live","seg"):
        for f in sorted(glob.glob(D+k+"/**/*.jpg",recursive=True)):
            r=f.replace("\\","/")[len(D):]; h,t=os.path.split(r); t=t.replace("ink-","ink-RESERVED-").replace("overview","overview-RESERVED") if J["R"] and "RESERVED" not in t+h else t; h=h+"-RESERVED" if J["R"] and h.endswith("-cm") else h; q=f"{D}up/{h}/{t}"
            if os.path.getmtime(f)<=g:
                go.append(r); os.makedirs(os.path.dirname(q),exist_ok=True); os.path.exists(q) or os.link(f,q)
            else: wait.append(r)
        os.makedirs(D+"up/"+k,exist_ok=True)
    return go,wait
def away(i,job):   # the pictures are drawn and sent by a verified rented machine once every box is public (autoup.py sends them); no map comes over the laptop's line
    J=spec(i); D=f"strips/{i}/"; every=lambda:{l.split("\t")[0] for l in open(f"new/{i}/pieces.txt") if l.strip()}; told=0; bad=0; rd=lambda f:set(open(D+f).read().split()) if os.path.exists(D+f) else set(); [os.makedirs(D+k,exist_ok=True) for k in ("live","seg","up/live","up/seg")]
    while not (A:=every())<=(k:=A&rd("sent.txt")):   # (read anew each time: a box may be taken out)
        if len(k)>=told+len(A)/3 and not os.path.exists(D+"HOLD"):
            told=len(k); readme(i,J,f"partial. {told} of {len(A)} boxes are read; `maps/` holds them, and the pictures follow when all are"+("" if J["R"] or J["nolabels"] else ", the label volumes after them")); [shutil.copy(D+q+"/README.md",D+"up/"+q+"/README.md") for q in ("live","seg")]; say(up(D+"up/seg",J["seg"])); say(up(D+"up/live",J["maps"]))
        time.sleep(15)
    say("every box is public"); 
    while not os.path.exists(D+"far.json"):
        with open(D+"far.log","a") as g: c=subprocess.run([Y,"-u","strips/far.py",i],stdout=g,stderr=g).returncode
        if c: bad+=1; say("not drawn, once more in ten minutes: strips/"+i+"/far.log"); assert bad<9,"too many faults"; time.sleep(600)
    say("ALL READ",J["name"])
def follow(i,job):
    if os.path.exists("strips/FAR"): return away(i,job)   # (28 December 2026: the laptop's line falls out of the chain)
    sys.path.insert(0,"strips"); from pdone import done; J=spec(i); D=f"strips/{i}/"; P=json.load(open(D+"pics.json")); B=set().union(*P.values()); [os.makedirs(D+k,exist_ok=True) for k in ("tmp","live/pictures")]; T={r["name"]:r for r in csv.DictReader(open(f"new/{i}/strips.tsv"),delimiter="\t")}; H=list(next(iter(T.values())))
    bad=0; last=False; n=[]
    while 1:
      try:
        l=subprocess.run([Y,"strips/joblinks.py",job,D[:-1]],capture_output=True,text=True).stdout; r=subprocess.run([Y,"strips/getspot.py",D[:-1],"--maps"],input=l,capture_output=True,text=True); open(D+"fetch.log","a").write(r.stdout+r.stderr[-300:]) if "[" in l else say("no links yet")
        h=done(i)&B; N=[m for m,b in P.items() if set(b)<=h and not os.path.exists(D+"live/pictures/"+m.replace("strip","ink")+".jpg")]; end=len(h)==len(B)
        if N:
            open(D+"one.tsv","w").write("\t".join(H)+"\n"+"".join("\t".join(T[m][k] for k in H)+"\n" for m in N)); run(M+"strippic.py",D+"maps",f"new/{i}/d/strip.json",D+"tmp","--strips",D+"one.tsv","--tmp",D+"tmp")
            for m in N: f=m.replace("strip","ink")+".jpg"; os.replace(D+"tmp/"+f,D+"live/pictures/"+f); os.path.exists(D+"seg/"+f) or os.link(D+"live/pictures/"+f,D+"seg/"+f)
        if end and not os.path.exists(D+"live/overview.jpg"): run("strips/whole8.py",i,D+"live/overview.jpg","core",max(4,round(json.load(open(f"new/{i}/d/strip.json"))["w"]*8*J["um"]*1e-4/125))); os.replace(D+"live/overview.jpg.npz",D+"overview.npz"); run("strips/ovsend.py",i); run("strips/grades.py",i,D+"live/overview-grades.jpg",max(4,round(json.load(open(f"new/{i}/d/strip.json"))["w"]*8*J["um"]*1e-4/125))); os.link(D+"live/overview-grades.jpg",D+"seg/overview-grades.jpg"); os.link(D+"live/overview.jpg",D+"seg/overview.jpg"); N.append("overview")
        go,wait=seen(i,J)
        if N: say("DRAWN",*N,len(h),"of",len(B),"boxes; to be looked at before they go up:",len(wait))
        if J["scroll"] in PRIVATE or os.path.exists(D+"HOLD"): go=n; last=end and J["scroll"] in PRIVATE
        if go!=n:
            k=sum("pictures" in f for f in go); vol="" if J["R"] else ", `volumes/`"; readme(i,J,f"whole. All {len(B)} boxes are read, all {len(P)} pictures and the overview are here; `maps/`{vol} and `boxes.csv` hold what has gone up so far, and grow until every box is there" if end and k==len(P) else f"partial. {len(h)} of {len(B)} boxes are read, {k} of {len(P)} pictures are here; `maps/`{vol} and `boxes.csv` follow"); [shutil.copy(D+k+"/README.md",D+"up/"+k+"/README.md") for k in ("live","seg")]; say(up(D+"up/seg",J["seg"])); say(up(D+"up/live",J["maps"])); n=go; last=end and not wait
      except (subprocess.CalledProcessError,OSError,ValueError) as e: say("once more in five minutes:",type(e).__name__,str(getattr(e,"stderr","") or e)[-300:]); bad+=1; assert bad<12,"too many faults"
      if last: break
      time.sleep(120)
    if not J["R"]: say(run("strips/search1.py",i))
    if J.get("team"): say(run("strips/compare.py",i))
    say("ALL READ",J["name"])
if __name__=="__main__": dict([("in",lambda i,s:start(i,float(s))),("follow",follow),("outer",outer)])[sys.argv[1]](*sys.argv[2:4])
