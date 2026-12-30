"""bysize.py JOB: the job's own list, the largest box files first (time goes with their size), to ~/inkgen/atlas/tmpv5/size-JOB.txt for `spot.py list JOB FILE`"""
import sys,os,json
H=os.path.expanduser("~"); j=sys.argv[1]; L=[l for l in open(f"{H}/win/spot/jobs/{j}/pieces.txt",encoding="utf8").read().splitlines() if l.strip()]
s=lambda l: json.loads(l.split("\t")[1])["size"]
D=[l.split("\t") for l in open(f"{H}/win/spot/jobs/{j}/done.tsv")] if os.path.exists(f"{H}/win/spot/jobs/{j}/done.tsv") else []
S={l.split("\t")[0]:l for l in L}; import statistics as t
if len(D)>9: print("seconds with size r %.2f, with chunks r %.2f"%(t.correlation([float(r[3]) for r in D],[s(S[r[1]]) for r in D]),t.correlation([float(r[3]) for r in D],[float(S[r[1]].split("\t")[2]) for r in D])))
L.sort(key=lambda l:-s(l)); open(f"{H}/inkgen/atlas/tmpv5/size-{j}.txt","w",newline="\n",encoding="utf8").write("\n".join(L)+"\n"); print(j,len(L),"boxes, MB",[round(s(l)/1e6) for l in L[:3]],"..",[round(s(l)/1e6,1) for l in L[-3:]])
