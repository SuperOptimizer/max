"""learned.py RUN=LIST[,LIST ..] ..   everything a line of nets has learned from, for the release of its training data: a row for every label set on every scan, in the order of the RUNs (a list as first24 reads it: z y x side, scan's array, map or -, um, label set or -, ..)
Columns: set, scan, scroll, crops in every RUN, lowest and highest voxel (level 0 of the scan) a crop reaches, the scroll's bar and how far under it, volumes, kind and nets (data/label-nets.tsv), what is still to be written by hand: authors, licence, public or not
Rows with "OVER" in them must not exist: a crop above a bar. A set that data/label-nets.tsv does not name says "nets not listed"."""
import sys,os,re,collections
H=os.path.dirname(os.path.abspath(__file__))+"/../../data/"; rows=lambda f: [l.rstrip("\n").split("\t") for l in open(H+f,encoding="utf8") if l[0]!="#"]
B={v[0]:(v[1],v[2]) for v in rows("reserved.tsv") if v[0].isdigit()}; N={v[0]:v for v in rows("label-nets.tsv")[1:]}; R=[a.split("=",1) for a in sys.argv[1:]]; T={}
def name(p):
    q=re.sub(r"^/root/(lab|arm)/","",p).split(".zarr")[0]; return (q.rsplit("/",1)[0]+"/*",q) if re.search(r"/(s|t|lab|w1447|p3|p358)/",q+"/") and "/set/" not in q and q.count("/")>1 or q.startswith("cols/") or q.startswith("s/p") else (q,q)
for i,(r,fs) in enumerate(R):
    for f in fs.split(","):
        for l in open(f):
            v=l.split()
            if len(v)<6 or l[0]=="#": continue
            P=[p for p in v[5:] if "/" in p]; g=re.search(r"20\d{12}",v[4]); g=g[0] if g else v[4].split("/")[-3]; lv=v[4].split("/")[-1]; k=2**int(lv) if lv.isdigit() else 1
            for p in P or ["(no label)"]:
                s,vol=name(p); t=T.setdefault((s,g),[collections.Counter(),1e9,0,set()]); t[0][i]+=1; t[1]=min(t[1],float(v[0])*k); t[2]=max(t[2],(float(v[0])+float(v[3]))*k); t[3].add(vol)
print("\t".join(["set","scan","scroll"]+["crops: "+r for r,_ in R]+["z from","z to","bar","under it by","volumes","kind and nets","authors","licence","public"]))
for (s,g),t in sorted(T.items(),key=lambda x: (B.get(x[0][1],("~",))[0],x[0])):
    sc,b=B.get(g,(g,"none")); u="" if b=="none" else str(int(float(b)-t[2])); one=sorted(t[3])[0]; n=next((v for k,v in N.items() if k.split(".zarr")[0]==one or k.split(".zarr")[0].split(".")[0]==one.split(".")[0]),None)
    print("\t".join([s,g,sc]+[str(t[0][i]) for i in range(len(R))]+["%d"%t[1],"%d"%t[2],b,u if not u.startswith("-") else "OVER "+u,str(len(t[3])),f"{n[2]}: {n[3]}{', drawn over '+n[4] if n[4] else ''}" if n else "nets not listed","","",""]))
