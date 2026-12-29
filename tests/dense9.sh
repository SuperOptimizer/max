#!/bin/bash
# dense9.sh [DIR]: another net's map on a coarse scan, from infer --raw's windows (tools/ph2/teach.py) into first24's crops: the same crops with the same ink as a map, as labels, and as both (the map is asked nowhere then); --look's pictures side by side
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
set -e; cd "$(dirname "$0")/.."; [ -n "$NWC_MCC" ] || export NWC_MCC=$HM/win/mcc/mcc.exe NWC_CACHE=$HM/ink/cache NWC_TUNE=0 NWC_SEARCH=0; D=${1:-out/dense9}; PY=${PY:-python3}; X=; [ -f out/first24.exe ] && X=.exe; mkdir -p "$D"; [ -d "$D/t" ] || { $PY tests/dense9.py "$D"; JOBS=4 $PY tools/ph2/teach.py map "$D/at" "$D/raw" "$D/t"; }
for l in map blocks both; do out/first24$X train "$D/$l" "$D/look-$l" --hold "$D/hold" --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384 --out 2.4 --dense 4.8 --p ${P:-512} --look 4 --cut 0 --hide 0 > "$D/$l.log" 2>&1 || { tail -3 "$D/$l.log"; exit 1; }; done
$PY - "$D" $((${P:-512} / 4)) <<'P'
import sys,re,numpy as np; d=sys.argv[1]; N=int(sys.argv[2]); S={l:[int(x) for x in re.findall(r"slice (\d+)",open(f"{d}/{l}.log").read())] for l in ("map","blocks","both")}; ok=0
def pic(l,i): b=open(f"{d}/look-{l}/look-{i}.pgm","rb").read().split(b"\n",3)[3]; return np.frombuffer(b,np.uint8).reshape(N,3,N).astype(float)/255
for i in range(4):
    m,l,b=pic("map",i)[:,2],pic("blocks",i)[:,1],pic("both",i)[:,2]
    if S["map"][i]!=S["blocks"][i]: print(i,"other slices",S["map"][i],S["blocks"][i]); continue
    x=(m>.02)&(abs(l-.3)>.02); a,c=m>.5,l>.9; j=(a&c&x).sum()/max(((a|c)&x).sum(),1); s=[((np.roll(a,k,e)&c&x).sum()/max(((np.roll(a,k,e)|c)&x).sum(),1)) for e in (0,1) for k in (-1,1)]
    print(i,"slice",S["map"][i],"ink of the map %.4f, of the labels %.4f of the places both know (%.2f of all); common share of ink %.3f, moved by a cell %.3f at best; the map asked beside labels: %.4f"%(a[x].mean(),c[x].mean(),x.mean(),j,max(s),(b>.02).mean())); ok+=j>.9 and j>max(s) and not (b>.02).any()
print("PASS" if ok>=2 else "FAIL"); sys.exit(ok<2)
P
