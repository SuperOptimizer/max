#!/bin/bash
# twin.sh NAME=CKPT[=NET] ..: hand-labelled sheets the long run is taught on (tools/ens/twinlook.sh's seven; of my lists most of them are not), the net against the 2D readers there, as distances d' (dgap.py) -> $OUT/NAME-h-SHEET.npz, twin.txt; twin.sh get [JOBS]: the scans' chunks
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; M=/root/maxb; NET0=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1
if [ "$1" = get ]; then [ -f twin/ready ] && exit 0; : > twin/fetch
  for p in PHerc0009B PHerc0139 PHerc0814 PHerc1447; do S=$(cat twin/$p.scan); d=$S.done; [ -f $d ] || { d=twin/none.done; echo "-1 -1 -1" > $d; }; python3 need.py twin/$p.blocks $d twin/$p.chunks; [ -s twin/$p.chunks ] && printf '%s\t%s\n' $p/volumes/$(basename $S) $PWD/twin/$p.chunks >> twin/fetch; done
  for i in 1 2 3; do (cd /root && GAP=150000 python3 $M/tools/ph2/fetch.py /root/arm/twin/fetch ${2:-24}) > twin/fetch.log 2>&1 && { touch twin/ready; tail -n 1 twin/fetch.log; exit 0; }; sleep 5; done; tail -n 2 twin/fetch.log; exit 1; fi
bash $0 get 40 || { echo "TWINFAILED chunks"; exit 1; }
for a in "$@"; do IFS== read n f NET <<< "$a"; [ -f $f ] || { echo "TWINFAILED no $f"; exit 1; }; mkdir -p twin/$n
  for p in PHerc0009B PHerc1447 PHerc0139 PHerc0814; do S=$(cat twin/$p.scan); o=twin/$n/$(basename $S); u=$(cat twin/*.places | grep -m1 $S | cut -d' ' -f7)
    NWC_STORE_BF16=40 NWC_VRAM=${RVRAM:-15000M} timeout 1500 $M/out/infer $f $S/0 $o --um $u --list twin/$p.blocks --p 256 --net24 ${NET:-$NET0} --out 2.4 --holes 1 --workers 8 > $o.log 2>&1 < /dev/null || { echo "TWINFAILED $n $(tail -n 1 $o.log | cut -c1-300)"; exit 1; }; done
  for s in p9b-s009:0009b p9b-s010:0009b p1447-s002:1447-nader p1447-s003:1447-nader p139-s012:0139-v4 p139-s006:0139-v4 p814-s031:0814-v2; do w=${s#*:} s=${s%:*}; HIST=twin/$n/h-$s.npz python3 ceilflat.py twin/$s.places /root/lab/set twin/$n "ceil/t-$s.npz%$w" > twin/$n/$s.txt 2>&1 & [ $(jobs -r | wc -l) -ge 4 ] && wait -n; done; wait
  for f in twin/$n/h-*.npz; do cp $f $OUT/$n-$(basename $f); done; rm -rf twin/$n/*.zarr; D="$D $n"; done
python3 dgap.py twin br04 $D > $OUT/twin.txt 2>&1; grep TAUGHT $OUT/twin.txt
