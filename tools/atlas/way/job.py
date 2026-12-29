"""job.py ID STOP [RANK] [rest] [go]: the rented job of a strip that way.py has listed: win/spot/in/pIDink.{json,txt} after PHerc0191's; with 'go' it is added to the queue (spot.py add), else only written.
TOP from spec.json (the slab under a bar, or the held-out top third), BLANK=0; reserved parts: no TOP, no volumes go anywhere; another copy of the scan than the box files name: ct in spec.json -> SCAN. PHerc1218 and 0211 are never listed from here.
A tenth of the boxes stands first in the list and is tested for writing (trial.py). A strip that has no ink yet is listed whole at once, up to 8 cards ; of a second reading, or where the file strips/ID/TENTH stands, only the tenth goes in, "rest" adds the others (boxes named in strips/ID/ALSO come with the tenth: known text), "more" a second tenth; with a file strips/ID/WHOLE there is no tenth"""
import sys,os,json,time,subprocess
a=[x for x in sys.argv[1:] if x not in ("go","rest","more")]; i,stop=a[0],float(a[1]);  H=os.path.expanduser("~").replace(chr(92),"/"); I=H+"/win/spot/in/"; J=json.load(open(f"{H}/inkgen/atlas/strips/{i}/spec.json")); R=i.endswith("R"); rank=float(a[2]) if len(a)>2 else float(open(q).read()) if os.path.exists(q:=f"{H}/inkgen/atlas/strips/{i}/RANK") else 7.0 if R else 1.2 if i=="0800" else 1.3 if J.get("bar") else 1.75   # contest scrolls (they have a bar) first; the queue keeper asks for 1.75 and 3 cards for the others
assert J["scroll"] not in ("PHerc1218","PHerc0211"),"by hand"
lst=f"{I}{J['scroll']}{'-RESERVED' if R else ''}.txt"; lst=lst if os.path.exists(lst) else f"{I}{J['scroll']}.txt"; assert os.path.exists(lst),"not listed: "+lst
L=[l for l in open(lst).read().splitlines() if l.strip()]; n=sum(int(l.split("\t")[2]) for l in L); pcs=sum(len(c["t"]) for c in json.load(open(f"{H}/inkgen/atlas/new/{i}/d/plan.json"))); cost=pcs*5e-5+n*1.7e-3; assert R or not any("RESERVED" in l for l in L),"reserved boxes in an open list"; assert not any(p in l for l in L for p in ("PHerc1218","PHerc0211")),"by hand"
print(len(L),"boxes",n,"chunks",pcs,"pieces; reckoned $%.2f, stop $%.2f"%(cost,stop)); assert cost<=stop,"above the stop"
if __import__("re").search(r"v\d+R?$",i) and "rest" not in sys.argv and "more" not in sys.argv:   # a strip that is read a second time (0846Av2): the price stands in strips/again.tsv before it starts, and all of them together stay under AGAIN_LIMIT
    g=f"{H}/inkgen/atlas/strips/again.tsv"; A=[l.split("\t") for l in open(g).read().splitlines()] if os.path.exists(g) else []; was=sum(float(l[2]) for l in A if l[1]!=i); print("read again, so far $%.2f, with this $%.2f"%(was,was+cost)); lim=float(os.environ.get("AGAIN_LIMIT",10)); assert was+cost<=lim,"all second readings together: above their limit"
    if "go" in sys.argv and not any(l[1]==i for l in A): open(g,"a",newline="\n").write("%s\t%s\t%.2f\t%.2f\n"%(time.strftime("%Y-%m-%d %H:%M",time.gmtime()),i,cost,was+cost))
    if was+cost>=.7*lim: open(f"{H}/inkgen/atlas/strips/AGAIN7","w").write("%.2f"%(was+cost)); print("the sum's limit is reached")
D=f"{H}/inkgen/atlas/strips/{i}/"; first=not ("rest" in sys.argv or os.path.exists(D+"WHOLE"))
if first:   # (the names keep their numbers: the whole list adds the others later)
    import trial; B=set(trial.rd(D+"trial.txt").split() if "more" in sys.argv else trial.pick(i))|set(trial.rd(D+"ALSO").split()); F=[l for l in L if l.split("\t")[0].split("-",1)[1] in B]; assert len(F)==len(B),"boxes of the trial that are not listed"; again_=__import__("re").search(r"v\d+R?$",i) or os.path.exists(D+"TENTH"); L=F if again_ else F+[l for l in L if l not in set(F)]; n=sum(int(l.split("\t")[2]) for l in L); print("two tenths:" if "more" in sys.argv else "a tenth:" if again_ else f"{len(F)} boxes of the tenth first, all:",len(L),"boxes",n,"chunks")
N=("r" if R else "p")+i.rstrip("R").lower()+"ink"; K=json.load(open(H+"/win/spot/jobs/p0191ink/job.json")); O=os.environ.get("OUT",I); again="rest" in sys.argv or "more" in sys.argv; assert O!=I or again or not os.path.exists(f"{H}/win/spot/jobs/{N}"),N+" is a job already"
K.update(name=N,min_cpu=90,dollars=round(min(stop,max(.4,cost*1.45,.036*len(L))),2),rank=rank,price_max=9.9,gb_hour=30,group_cards=40,ahead_min=45,cards=2 if first and __import__("re").search(r"v\d+R?$",i) else max(1,min(8,n//25)),end=time.strftime("%Y-%m-%dT%H:%MZ",time.gmtime(time.time()+40*3600)))
if again and os.path.exists(q:=f"{H}/win/spot/jobs/{N}/job.json"): q=json.load(open(q)); K.update({k:q[k] for k in ("rank","price_max","group_cards") if k in q})   # (what the queue keeper has set since stays)
for f in K["files"]:
    if f.get("store","").rpartition("/")[2] in ("ink11.tgz","ink12.tgz","ink13.tgz","ink14.tgz","ink15.tgz","ink19.tgz"): f.update(store="pkg/c/ink20.tgz",sha256="4616d6034762286b1d57397fd72943cb74fde0b351416512b9493c70e8fa9a3f",size=167095)   # (14: the pieces' rims are kept, fade.py; 15: a label volume that a restart cut off is made up for; 20: a piece that reaches past the end of the scan fails no box)
E=K["env"]; E.pop("TOP",None)
if not R:
    if J.get("top"): E["TOP"]=str(J["top"])
    assert J.get("top") or not J.get("bar"),"a contest scroll without its slab"
else: E.pop("BLANK",None)
if J.get("ct"): E["SCAN"]=J["ct"]
json.dump(K,open(f"{O}{N}.json","w",newline="\n"),indent=1); open(f"{O}{N}.txt","w",newline="\n").write("\n".join(L)+"\n"); print("written",N,"$",K["dollars"],"cards",K["cards"],"TOP",E.get("TOP"))
C=open(H+"/win/spot/looked.tsv").read().splitlines(); bad=[f["store"] for f in K["files"] if f.get("store") and not any(f["sha256"] in l and "CLEAN" in l for l in C)]; assert not bad,("not looked at:",bad)
if "go" in sys.argv:
  S=[sys.executable,H+"/max-wt/spot/tools/rent/spot.py"]; print(subprocess.run([*S,"add",f"{I}{N}.json",f"{I}{N}.txt"],capture_output=True,text=True).stdout[-600:])
  r=subprocess.run([*S,"look",N],capture_output=True,text=True); print("look:",r.returncode,r.stdout[-300:]); assert r.returncode==0,"the look found something"
  if first: subprocess.Popen([sys.executable,"-u",H+"/inkgen/atlas/strips/trial.py","follow",i,str(stop),str(rank)],stdout=open(D+"trial.log","a"),stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,cwd=H+"/inkgen/atlas",env={**os.environ,"PYTHONPATH":H+"/inkgen/atlas/pmk"},creationflags=0x08000200); print("trial.py waits for them")   # (its own group, no window: it outlives this program)
