"""strips.py: the windows of all label volumes that were made elsewhere, a box at a time (/root/ph2/p3 if p3/use is there, /root/ph2/p3?*: BOX.lst), each naming its stretched copy (/root/lab/s/DIR, stretch.sh); a box without one is left out and named on stderr"""
import glob,os,sys
P="/root/ph2/"; no=[]; n=0
for d in sorted(glob.glob(P+"p3*/")+glob.glob(P+"u[0-9]*/")):   # (u0358, u1447 ..: boxjoin.py's)
    k=os.path.basename(d[:-1])
    if os.path.exists(P+"u0"+k[1:]) and k!="p3" or os.path.exists(P+"u"+k[1:]) and k[0]=="p": continue   # (p358, the first 23 boxes: superseded once u0358 is there)
    if k=="p3" and not os.path.exists(d+"use") or not os.path.exists(d+"got.tsv"): continue
    for f in sorted(glob.glob(d+"*-z*-y*-x*.lst")):
        for l in open(f):
            w=l.split(); w[7]=w[7].replace(f"/root/lab/{k}/",f"/root/lab/s/{k}/")
            if not os.path.exists(w[7]+".txt"): no.append(os.path.basename(f)[:-4]); break
            print(" ".join(w)); n+=1
print(f"strips: {n} windows; {len(no)} boxes not stretched yet",*no[:5],file=sys.stderr)
