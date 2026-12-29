"""boxescsv.py ID: strips/ID/up/live/boxes.csv, every box with its low corner and what of it is public (area.json, volumes.txt: the uploader's own ledger)"""
import sys,json,csv,os
i=sys.argv[1]; D=f"strips/{i}/"; C=json.load(open(D+"area.json")); V=set(open(D+"volumes.txt").read().split()) if os.path.exists(D+"volumes.txt") else set(); B=sorted(l.split("\t")[0][4:] for l in open(f"new/{i}/pieces.txt") if l.strip()); R=[]
for b in B:
    m=[C[f] for f in C if f.rsplit("-",1)[0]==b]; z,y,x=[int(q[1:]) for q in b.split("-")[-3:]]; R.append([b,z,y,x,len(m),sum(q[0] for q in m),"%.1f"%sum(q[1] for q in m),int(b+".tar" in V)])
os.makedirs(D+"up/live",exist_ok=True)
with open(D+"up/live/boxes.csv","w",newline="") as f: w=csv.writer(f,lineterminator="\n"); w.writerow(["box","z","y","x","files_here","pieces_here","cm2_here","labels"]); w.writerows(R)
print(i,len(B),"boxes,",sum(r[4]>0 for r in R),"with maps,",sum(r[7] for r in R),"with volumes, %.0f cm2"%sum(float(r[6]) for r in R))
