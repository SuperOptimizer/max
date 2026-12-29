#!/bin/sh
# moveline.sh KIT NAME.. : laid strips on to their written face one after the other, at most AT (2) side by side (docs/fibre.md, 15). KIT: this repo's tools with mend, settle.so and geocheck's scan.so built. Work folder: the one it is started in.
# Each strip's kit lies in IN/NAME (IN: /root/in): unroll.map, s.txt, s.centre.txt, strip.json (scan, um), thick.f4, s.LAYER.u8.zst (g0, ct, rim, imp, kind, air), scan.json, thick.json, slant.json, case.json (geocheck's bounds for the strip as laid; it is judged by the same after), s.g0pre.u8.zst (the grades from before geocheck's marks; with a file "pre-not-exact" ground a mark had lowered comes back as likely at most), sums.txt.
# It waits until a kit is whole. Results: out/NAME, log g-NAME.log ("go-ended" at the end). Nothing in IN is changed. SHARE="python3 /root/bin/share.py 24": tools/rent/share.py, on a machine that others use too; a strip over its share of memory then ends alone. A strip needs 24 threads, 30 GB of memory, 45 GB of disk.
K=$1; shift; AT=${AT:-2}; IN=${IN:-/root/in}; H=$(pwd)
busy() { n=0; for l in $H/g*.log; do grep -q "stretches, to do" $l && ! grep -q "go-ended" $l && n=$((n+1)); done; echo $n; }
for N in "$@"; do
  D=$IN/$N; until [ -e $D/s.g0pre.u8.zst ] && (cd $D && sha256sum -c sums.txt > /dev/null 2>&1); do sleep 30; done
  until [ $(busy) -lt $AT ] && [ $(df --output=avail -BG $H | tail -1 | tr -dc 0-9) -gt ${ROOM:-45} ]; do sleep 20; done
  mkdir -p in/$N/map; ln -sf $D/unroll.map in/$N/map/unroll.map; cp $D/s.centre.txt in/$N/centre-line-z-y-x.txt; nice -n 19 python3 $K/tools/bench/fib/takemap.py in/$N in/$N/s > in/$N/get.log 2>&1 || { echo "$N: takemap failed"; exit 1; }
  for e in hold sure; do rm -f in/$N/s.$e.u8; done; for e in ct rim imp kind air; do zstd -d -q -f $D/s.$e.u8.zst -o in/$N/s.$e.u8; done; zstd -d -q -f $D/s.g0.u8.zst -o in/$N/s.g.u8; zstd -d -q -f $D/s.g0pre.u8.zst -o in/$N/s.pre.u8; ln -sf $D/thick.f4 in/$N/thick.f4
  [ -e $D/pre-not-exact ] && python3 -c "import numpy as np; i=np.fromfile('in/$N/s.imp.u8','u1'); p=np.memmap('in/$N/s.pre.u8','u1','r+'); p[(i>0)&(p[:]==3)]=2; p.flush()"
  U=$(python3 -c "import json; j=json.load(open('$D/strip.json')); u=j['scan'].rstrip('/'); print(u+'/0' if u.endswith('.zarr') else u, j['um'])"); set -- $U; LIKE=; [ -e $D/case.json ] && [ -e $D/slant.json ] && LIKE="LIKE=$D"; echo "$(date -u +%H:%M) $N starts: $U"
  (NAME=PHerc$N UM=$2 STRETCH=${STRETCH:-14336} THREADS=${THREADS:-24} JOBS=${JOBS:-6} GB=${GB:-16} BEFORE="laid afresh" THICK=in/$N/thick.f4 nice -n 19 env $LIKE $SHARE python3 -u $K/tools/onface.py in/$N/s out/$N $1 in/$N/centre-line-z-y-x.txt > g-$N.log 2>&1; echo go-ended >> g-$N.log; grep -q "ALL DONE" g-$N.log && rm -rf "$H/out/$N/work") &
  until grep -q "stretches, to do\|go-ended" g-$N.log 2>/dev/null; do sleep 2; done
done; wait; echo "line-ended"
