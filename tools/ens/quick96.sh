#!/bin/bash
# quick96.sh NAME ITEMS [WAITLOG WORD]: the 9.6 um net "now" 6,000 crops further on the ensemble's windows (256^3 cells, centred on them within 40 voxels), then one window centred on each place of 0306B and 0343, as "now" was read. In /root/ph2/run
cd /root/ph2/run; . /root/env.sh; export NWC_ACT=bf16 NWC_STORE_BF16=0.1 NWC_VRAM=28000M; M=/root/max; n=$1; mkdir -p q96/$n
[ -z "$3" ] || until grep -qE "$4" "$3" 2>/dev/null; do sleep 1; done; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 1; done
echo "$(date -u +%H:%M) QUICK $n"; [ -s keep/$n.nwc ] || { $M/out/train $2 q96/$n --p 256 --steps 6000 --flat 3000 --lr 3e-4 --warmup 300 --save 3000 --target mean --ema .999 --workers 14 --cache 12 --degrade /root/degrade9.bin --from keep/now.nwc --seed 43 --clip 10 --clipk 4 > q96/$n.log 2>&1 && cp q96/$n/last.nwc keep/$n.nwc || { echo "QUICKFAILED $(tail -2 q96/$n.log | cut -c1-300)"; exit 1; }; }
echo "$(date -u +%H:%M) $(grep ^step q96/$n.log | tail -1 | cut -c1-120)"; export NWC_VRAM=12000M
[ -s av/$n.bin ] || while IFS='	' read -r ct um s; do mkdir -p av/$n/$s; $M/out/infer keep/$n.nwc $ct av/none --um $um --p 256 --raw av/$n/$s --at why/at-val/$s.at --holes 1 --workers 10 2>&1 < /dev/null | grep "^infer" | tail -1 | cut -c1-120; done < why/at-val/scans.tsv
[ -s av/$n.bin ] || python3 whyr.py rec val.lst av/$n av/$n.bin | tail -1; python3 $M/tools/ph1/unseen.py --of 0306B,0343 av/now.bin av/$n.bin | tail -8; echo "$(date -u +%H:%M) QUICK $n DONE"
