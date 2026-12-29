"""unclearat.py READ ROOT: READ is faults.py's folder; for unclear.sh, ROOT/SET.SCAN.at: a line z y x for each window, the first cell's centre in the scan's voxels, in packdeep.py's order"""
import sys
READ,ROOT=sys.argv[1:3]
import glob,os,numpy as np
W={}
for l in open(f"{READ}/windows.tsv"): f=l.rstrip().split("\t"); W[f"{f[1]}.{f[0]}"]=f
for s in ("PHerc1756p.20261205132653","P139r.20261223220525"):
    o=open(ROOT+f"/{s}.at","w",newline="\n"); n=0
    for f in sorted(glob.glob(f"{READ}/deep/{s}.*.npz")):
        if "n24" not in np.load(f).files: continue
        r=W[os.path.basename(f)[:-4]]; us=float(r[3]); c=np.array(r[4:7],float)-127.5*9.6/us; o.write("%.3f %.3f %.3f\n"%tuple(c)); n+=1
    print(s,n)
