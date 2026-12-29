"""pics.py NUM: strips/NUM/pics.json, the ground (cm2) of each strip picture by box; prints how much of each is read"""
import sys; sys.path.insert(0,"strips"); from pdone import done
import os,json,csv,collections
N=sys.argv[1]; J=json.load(open(f"new/{N}/d/strip.json")); cm=8e-4*J["um"]; S=[(r["name"],round(J["w"]-(float(r["start_cm"])+float(r["length_cm"]))/cm),round(J["w"]-float(r["start_cm"])/cm)) for r in csv.DictReader(open(f"new/{N}/strips.tsv"),delimiter="\t")]
A=collections.defaultdict(collections.Counter)
for c in json.load(open(f"new/{N}/d/plan.json")):
    b=c["name"].rsplit("-",1)[0]
    for t in c["t"]:
        for n,a,e in S:
            if a-46<=t["row"]%1000000+46<e+46: A[n][b]+=t["a"]
json.dump({n:dict(A[n]) for n in sorted(A)},open(f"strips/{N}/pics.json","w")); D=done(N)
for n in sorted(A): g=sum(A[n].values()); print(n,"%.0f cm2, %d boxes, read %.3f, boxes missing: %d"%(g,len(A[n]),sum(v for b,v in A[n].items() if b in D)/g,sum(b not in D for b in A[n])))
print(len(S),"strips",len(D),"boxes read")
