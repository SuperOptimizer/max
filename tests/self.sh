#!/bin/bash
# self.sh [DIR]: first24's self-taught mode on made-up papyrus: a list of labelled and unlabelled crops together, both targets; the labelled crops' first losses are the same whatever is asked of the others; two crops over and over are learnt; --feat's rows.
# Runs on the processor (some 2 minutes with an empty kernel cache); PY: a python with numpy
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
set -e; cd "$(dirname "$0")/.."; [ -n "$NWC_MCC" ] || export NWC_MCC=$HM/win/mcc/mcc.exe; export MCUDA_BACKEND=${MCUDA_BACKEND:-cpu} NWC_TUNE=0 NWC_SEARCH=0; D=${1:-out/self}; PY=${PY:-python3}; X=; [ -f out/first24.exe ] && X=.exe; mkdir -p "$D"
$PY - "$D" <<'P'
import json,os,sys,numpy as np; d=os.path.abspath(sys.argv[1]).replace("\\","/"); r=np.random.default_rng(1); S=128
def put(n,a): os.makedirs(f"{d}/{n}",exist_ok=True); json.dump({"zarr_format":2,"shape":[S]*3,"chunks":[S]*3,"dtype":"|u1","compressor":None,"fill_value":0,"order":"C","filters":None},open(f"{d}/{n}/.zarray","w")); a.astype(np.uint8).tofile(f"{d}/{n}/0.0.0")
la,un=[],[]
for i in range(4):
    z,y,x=np.mgrid[:S,:S,:S]; c=np.clip(120+50*np.sin(x/3+i)+r.normal(0,8+20*(np.sin(z/9+i)>0),(S,)*3),1,255); put(f"c{i}",c); put(f"l{i}",np.where((y//12)%2,255,1))
    un.append(f"0 0 0 {S} {d}/c{i} - 9.6 -"); la.append(f"0 0 0 {S} {d}/c{i} - 9.6 {d}/l{i} 1 0 0 0 0 1 0 0 0 0 1 0")
open(d+"/mix","w").write("\n".join(la+un)+"\n"); open(d+"/un","w").write("\n".join(un)+"\n"); open(d+"/la","w").write("\n".join(la)+"\n"); open(d+"/hold","w").write("0 0 0 1 1 1 1 none\n")
P
N="--net24 8,16,32,48,64/0,1,1,1,1/0,0,1,1,1 --out 2.4 --dense 4.8 --p 128 --workers 2 --seed 5 --hold $D/hold --cut 0"
for k in texture grey; do rm -rf "$D/m-$k"; out/first24$X train "$D/mix" "$D/m-$k" $N --self $k --steps 8 --save 8 > "$D/m-$k.log" 2>&1 || { tail -3 "$D/m-$k.log"; exit 1; }; done
if out/first24$X train "$D/mix" "$D/no" $N --steps 1 > "$D/no.log" 2>&1; then echo "FAIL: a crop without a target taken without --self"; exit 1; fi
rm -rf "$D/f"; out/first24$X train "$D/un" "$D/f" $N --self texture --fixed 2 --steps 120 --save 120 --warmup 10 --blur 0 > "$D/f.log" 2>&1 || { tail -3 "$D/f.log"; exit 1; }
out/first24$X score "$D/la" "$D/s" $N --rim 4 --feat 50 > "$D/s.log" 2>&1 || { tail -3 "$D/s.log"; exit 1; }
$PY - "$D" <<'P'
import re,sys,numpy as np; d=sys.argv[1]; L=lambda n:np.array([float(l.split("\t")[1]) for l in open(f"{d}/{n}/train.tsv") if l[0].isdigit()]); a,b,f=L("m-texture"),L("m-grey"),L("f"); k=0
while k<len(a) and a[k]==b[k]: k+=1
F=np.fromfile(d+"/s/feat.bin",np.float32).reshape(-1,int(re.search(r"rows of (\d+)",open(d+"/s.log").read())[1])); ok=[len(a)==8 and np.isfinite(a).all() and np.isfinite(b).all() and k<8, f[-20:].mean()<.5*f[:5].mean(), len(F)==400 and sorted(set(F[:,1]))==[0,1] and np.isfinite(F).all() and F[:,2:5].min()>=4]
print(f"mixed lists: 8 steps each, first self-taught crop at step {k+1}  {'ok' if ok[0] else 'FAIL'}\ntwo crops over and over: loss {f[:5].mean():.3f} to {f[-20:].mean():.3f}  {'ok' if ok[1] else 'FAIL'}\nfeatures: {len(F)} rows  {'ok' if ok[2] else 'FAIL'}"); sys.exit(not all(ok))
P
