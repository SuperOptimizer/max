"""lookline.py DIR NN: one line for a look of the long run (bigrun.sh): the unseen pair, 0306B, 0343, blank called ink, Paris 4's boxes and the held-out pieces by kind of label, beside step 9,000 and the 9.6 um net "now" (docs/ink3d.md; it has trained on the pieces' sheets, so it has no figure there)"""
import sys,os,re,subprocess
D,k=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); U=D+"/un/"; T=open(f"{U}big-{k}.txt").read()
g=lambda n,p: re.search(rf"^.*?\b{n}\s.*?{p}",T,re.M)
v={n:g(n,r"(0\.\d+)")[1] for n in ("0306B","0343","MEAN")}; m=g("MEAN",r"less first ([+-]\S+)\s+blank\s+(\S+) % \((\S+)\)"); a=re.search(r"mean (\S+) %, less first (\S+)",T)
p=re.search(rf"^big-{k}\s+(\S+)",open(f"{U}look-{k}.txt").read(),re.M)[1]
P=lambda x: {l[:10].strip():re.findall(r"0\.\d{3}",l[44:])[:2] for l in subprocess.run([sys.executable,H+"/bysets.py",f"{D}/{x}.lst",f"{U}{x}-s-9000.bin",f"{U}{x}-big-{k}.bin"],capture_output=True,text=True).stdout.splitlines() if "mean of" in l}
f,s=P("far"),P("seen"); q=lambda d,n: "%s (%s)"%(d[n][1],d[n][0])
print(f"part {k}: unseen pair {v['MEAN']} ({m[1]} on .721; 9.6 um net .766) | 0306B {v['0306B']} (.663; .744) | 0343 {v['0343']} (.780; .789) | blank {m[2]} % (9.6; 15.9) | ink at 5 % blank {a[1]} % (23.6; 32.3) | p4h {p} (.824; .86) | held out, by hand {q(f,'by hand')}, over maps {q(f,'over maps')}, Paris 4 {q(f,'paris 4')} | trained, by hand {q(s,'by hand')}, over maps {q(s,'over maps')}")
