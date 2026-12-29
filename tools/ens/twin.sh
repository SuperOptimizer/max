#!/bin/bash
# twin.sh NAME=NET.nwc: the readers and the net on hand-labelled ground the net is TAUGHT on, as ceilflat.py reads it on 0306B: does the net trail them there too? Sheets with the readers' maps in ceil/t-SHEET.npz. Reading only
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 SCANS=/root/scans VOLGET=/root/scans; NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1; n=${1%%=*} f=${1#*=}; mkdir -p twin/$n; : > twin/fetch
J="p9b-s009:0009b:PHerc0009B:60 p9b-s010:0009b:PHerc0009B:60 p1447-s002:1447-nader:PHerc1447:40 p1447-s003:1447-nader:PHerc1447:40 p139-s012:0139-v4:PHerc0139:60 p139-s006:0139-v4:PHerc0139:60 p814-s031:0814-v2:PHerc0814:40"
scan() { case $1 in PHerc0009B) echo 20261223152530;; PHerc1447) echo 20261223155235;; PHerc0139) echo 20261223220525;; PHerc0814) echo 20261223201937;; esac; }
if [ ! -s twin/ready ]; then
for j in $J; do IFS=: read s w p N <<< $j; [ -s twin/$s.blocks ] || SCAN=$(scan $p) nice python3 twinwin.py long2/all.tsv $w ceil/t-$s.npz $N twin/$s.places twin/$s.blocks & done; wait
for w in $(echo $J | tr ' ' '\n' | cut -d: -f2,3 | sort -u); do p=${w#*:}; w=${w%:*}; b=$(for j in $J; do IFS=: read s x q N <<< $j; [ $x = $w ] && echo twin/$s.blocks; done); cat $b | sort -u -n -k1,1 -k2,2 -k3,3 > twin/$p.blocks
  S=$(ls -d /root/scans/$(scan $p)*.zarr); echo "$S" > twin/$p.scan; python3 need.py twin/$p.blocks $S.done twin/$p.chunks; [ -s twin/$p.chunks ] && printf '%s\t%s\n' $p/volumes/$(basename $S) $PWD/twin/$p.chunks >> twin/fetch; done
[ -s twin/fetch ] && nice python3 /root/maxn/tools/ph2/fetch.py twin/fetch 24 2>&1 | tail -5; echo ok > twin/ready; fi
for p in PHerc0009B PHerc1447 PHerc0139 PHerc0814; do S=$(cat twin/$p.scan); u=$(cat twin/*.places | grep -m1 $S | cut -d' ' -f7); [ -e twin/$n/$p.ok ] || { flock card.lock env -u NWC_ACT NWC_VRAM=14000M timeout 1500 /root/maxy/out/infer $f $S/0 twin/$n/$(basename $S) --um $u --list twin/$p.blocks --p 256 --net24 $NET --out 2.4 --holes 1 --workers 6 > twin/$n-$p.log 2>&1 < /dev/null && touch twin/$n/$p.ok; tail -n 1 twin/$n-$p.log | cut -c1-150; }; done
for j in $J; do IFS=: read s w p N <<< $j; nice python3 -u ceilflat.py twin/$s.places /root/lab/set twin/$n "ceil/t-$s.npz%$w" > twin/$n-$s.txt 2>&1; done; echo TWINDONE; date -u +%T
