"""mend.py: the test of a mend on PHerc0139 (rows 276:660, columns 19140:20000 of max-unroll-20261228-vctomo): three surfaces, old, mended, wrong-way, as box files of one list; grades, grit and blank ground from the strip as it lies, the same for all, so that pieces and windows are the same and only x y z differ"""
import os,sys,json,subprocess,shutil,hashlib,tarfile,glob,numpy as np
os.chdir(os.path.expanduser("~/inkgen/atlas")); sys.path.insert(0,os.path.expanduser("~/max-wt/atlas/tools/atlas/way")); import way
Y=os.getcwd()+"/venv/Scripts/python.exe"; M=os.path.expanduser("~/max-wt/atlas/tools/atlas/"); S=os.path.expanduser("~/fibre/flat2d/box0139/"); H,W=map(int,open("new/0139/s.txt").read().split()[:2]); J=json.load(open("new/0139/d/strip.json")); air=json.load(open("strips/0139/spec.json"))["air"]; r0,c0,h,w=276,19140,384,860; R="new/mend0139/"; shutil.rmtree(R,ignore_errors=True); os.makedirs(R+"boxes"); L=[]; A=[]
for t,n in (("mend0","old"),("mend1","mended"),("mend2","wrong-way")):
    D=R+t; os.makedirs(D); shutil.copy(S+n+".xyz.f4",D+"/s.xyz.f4"); open(D+"/s.txt","w").write(f"{h} {w}\n")
    for k in ("g","grit","jump"): np.array(np.memmap(f"new/0139/s.{k}.u8","u1","r",shape=(H,W))[r0:r0+h,c0:c0+w]).tofile(f"{D}/s.{k}.u8")
    r=subprocess.run([Y,M+"strip.py","s","d","PHerc0139",way.copy(J["scan"]),"9.362","--core","-n","--known","--nolabels","--blank","s.jump.u8","--jobs","2"],cwd=D,capture_output=True,text=True); print(n,r.stdout.strip()[-300:],r.stderr[-300:]); P=json.load(open(D+"/d/plan.json"))
    for c in P:
        for k in ("name","box"): c[k]=c[k].replace("PHerc0139-",f"PHerc0139-{t}-")
    json.dump(P,open(D+"/d/plan.json","w")); A.append({x["row"]:x["a"] for c in P for x in c["t"]}); os.makedirs(D+"/pub/boxes"); r=subprocess.run([Y,M+"boxes.py",D+"/d",D+"/pub/boxes",str(air),"file:///root/atlas/mend/boxes"],capture_output=True,text=True); print(r.stdout.strip(),r.stderr[-300:])
    for l in open(D+"/pub/pieces.txt"): b=l.rstrip("\n").split("\t"); L.append(b); f=b[0][4:]+".npz"; assert hashlib.sha256(open(D+"/pub/boxes/"+f,"rb").read()).hexdigest()==json.loads(b[1])["sha256"]; shutil.copy(D+"/pub/boxes/"+f,R+"boxes/"+f)
print("pieces",[len(a) for a in A],"the same rows",set(A[0])==set(A[1])==set(A[2]),"cm2 %.1f"%sum(A[0].values()),"chunks",sum(int(b[2]) for b in L)); assert set(A[0])==set(A[1])==set(A[2])
open(R+"pieces.txt","w",newline="\n").write("".join(f"{i:03d}-{b[0][4:]}\t{b[1]}\t{b[2]}\n" for i,b in enumerate(L)))
def z(m): m.uid=m.gid=0; m.uname=m.gname=""; return m
with tarfile.open(R+"mend0139-boxes.tar","w") as t: [t.add(f,"boxes/"+os.path.basename(f),filter=z) for f in sorted(glob.glob(R+"boxes/*.npz"))]
print(len(L),"boxes,",os.path.getsize(R+"mend0139-boxes.tar"),"bytes")
