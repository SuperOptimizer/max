#!/bin/sh
# evalp4h.sh CKPT NAME (on the ink machine, from max/): the net on the p4h boxes, from the scan's own 9.6 um level and from the harness's 9.362 um boxes
# (mega's input), then the scores -> /root/eval/NAME.txt
set -e
. /root/env.sh; O=/root/eval/$2; [ -f "$1" ]; [ ! -e "$O" ] || { echo "$O exists: a chunk there would be kept" >&2; exit 1; }; mkdir -p "$O"
while IFS='	' read -r b z y x _; do
  z=${z%.*} y=${y%.*} x=${x%.*}
  out/infer "$1" /root/p4/ct/2 "$O/own" --um 9.6 --box $((z-8)),$((y-8)),$((x-8)),340,340,340 2>> "$O.log"
  out/infer "$1" /root/p4h/$b/p4h-$b/vol9.zarr "$O/$b" --um 9.362 2>> "$O.log"
done < data/p4h-boxes.tsv
python3 tools/p4h.py score /root/p4h data/p4h-boxes.tsv "$2=$O/own" "$2-vol9=$O/b{b}" | tee "$O.txt"
