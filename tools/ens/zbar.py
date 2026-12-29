"""zbar.py [--check] JUDGE-THIRDS.tsv LIST ..: takes out of lists (all.tsv, rows.lst, n-KK.lst: the crop's line is the last tab-separated field) every crop that ends above a scroll's bar (data/judge-thirds.tsv: scan, first barred voxel, scroll), and every crop of such a scroll on a scan that the table does not know. The list before stays as LIST.zbar. --check: changes nothing, ends with 1 if a crop is over a bar"""
import sys,os,shutil
a=sys.argv[1:]; check=a[0]=="--check"; a=a[check:]; R=[l.rstrip("\n").split("\t") for l in open(a[0]) if l.strip() and l[0]!="#"]; B={r[0]:int(r[1]) for r in R}; W={r[2].lower().removeprefix("pherc") for r in R}; bad=0; new=set()
def over(l):
    t=l.rstrip("\n").split("\t")[-1].split()
    if len(t)<20: return False
    s=[b for k,b in B.items() if "/"+k in t[4]]
    if s: return float(t[0])+int(t[3])>s[0]
    w=[w for w in W if w in t[7].split("/")[-1].lower().split("-z")[0].split(".")[0]]   # a judged scroll on a scan without a bar here: refused
    if w: new.add((w[0],t[4].split("scans/")[-1][:14]))
    return bool(w)
for f in a[1:]:
    L=open(f).readlines(); K=[l for l in L if not over(l)]; n=len(L)-len(K); bad+=n; print(f"{f}: {n} of {len(L)} crops end above a bar"+(", taken out" if n and not check else ""))
    if n and not check: shutil.copyfile(f,f+".zbar"); open(f+".t","w").writelines(K); os.replace(f+".t",f)
if new: print("REFUSED, a judged scroll on a scan that has no bar in the table:",sorted(new))
sys.exit(1 if check and bad else 0)
