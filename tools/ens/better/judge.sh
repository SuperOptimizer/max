#!/bin/bash
# judge.sh NAME=CKPT ..: the two judges that no arm was taught near, for nets kept whole: hand labels of PHerc0306B and 0343 (hand.sh) and 1447's nine test places (nine.lst, nine.npz) -> $OUT/NAME.bin, NAME-nine.npz; judge.sh get: the scans' chunks
. /root/env.sh; export PYTHONDONTWRITEBYTECODE=1; M=/root/maxb; cd /root/arm
if [ "$1" = get ]; then bash /root/arm/hand/hand.sh get ${2:-16} || exit 1; [ -f nine.ok ] && exit 0; (cd /root && python3 $M/tools/ph2/fetch.py /root/arm/nine.tsv ${2:-16} | tail -n 1) && touch nine.ok; exit; fi
bash /root/arm/hand/judge.sh get 40 || { echo "JUDGEFAILED: chunks"; exit 1; }; S1=/root/scans/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr/0
for a in "$@"; do n=${a%%=*} c=${a#*=}; [ -f $c ] || { echo "JUDGEFAILED no $c"; exit 1; }; done
bash /root/arm/hand/hand.sh "$@" || exit 1
for a in "$@"; do n=${a%%=*} c=${a#*=}; D=/root/run/nine-$n; mkdir -p $D
  NWC_STORE_BF16=40 NWC_VRAM=15000M $M/out/infer $c $S1 $D/map --um 8.64 --list nine.lst --p 256 --net24 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 --out 2.4 --holes 1 --workers 8 > $D.log 2>&1 < /dev/null || { echo "JUDGEFAILED $n $(tail -n 1 $D.log | cut -c1-300)"; exit 1; }
  python3 ptspic.py $OUT/$n-nine.npz nine.npz now=$D/map > /dev/null || { echo "JUDGEFAILED $n picture"; exit 1; }; rm -rf /root/run/nine-$n; echo "$n read: $(tail -n 1 $D.log | cut -c1-90)"; done
