#!/bin/bash
# add7.sh NAME SCAN.zarr/LEVEL SCANURL/LEVEL UM DENSEURL [SHARE 1] [FIRST 1]: (on the machine of run7.sh, while it trains) a scroll more: its cubes are dealt into the eighths that have not begun, as soon as its label volume is there (dense7.py). SCAN: the array's name without its folder. DENSEURL: the folder with OK.json, or a folder here. FIRST: the eighth it may join at
cd /root/arm/p7; n=$1 s=$2 u=$3 um=$4 d=$5 h=${6:-1} j=${7:-1}; g=${s:0:14}
case $n in PHerc0306B|PHerc0343|PHerc0343P|PHerc1218|PHerc1451|PHerc1299|PHerc0332) echo "ADD7FAILED $n teaches nothing"; exit 1;; esac
grep -q "^$g	" /root/arm/reserved.tsv || { echo "ADD7FAILED $g is not in reserved.tsv"; exit 1; }
[ "$(awk -F'\t' -v g=$g '$1==g{print $4}' /root/arm/reserved.tsv)" = end ] && ! grep -q "^$g	" /root/arm/judge-thirds.tsv bars.tsv && { echo "ADD7FAILED no judge slab named under the bar of $n"; exit 1; }
grep -q "^$n " spec.tsv && { echo "ADD7FAILED $n is in the list"; exit 1; }
echo "/root/scans/$s $u" >> remote.txt; printf '%s\t%s\n' $n $d >> dense.tsv; { echo "$n /root/scans/$s $um - - $((100+j)) $h"; cat spec.tsv; } > spec.a && mv spec.a spec.tsv; echo "ADD7 $n joins at the next eighth after its volume is here"
