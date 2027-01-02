#!/bin/sh
# forbid.sh: tools/forbid.h by out/forbid: bars, boxes, whole scrolls, scans nobody has looked at; a table that is missing, cut or foreign opens nothing; and every bar of data/reserved.tsv,
# every box of data/judgeboxes.tsv and data/judge2.tsv is really closed by the table
cd "$(dirname "$0")/.."; sh build.sh forbid || exit 1; B=$(ls out/forbid.exe out/forbid 2>/dev/null | head -1); T=out/forbid-t$$; mkdir -p $T; export HELDOUT_PRIVATE=$T/none; bad=0
q() { w=$1; shift; r=$($B "$@" 2>&1); c=$?; case $w in free) [ $c = 0 ];; shut) [ $c = 1 ];; dead) [ $c = 2 ];; *) [ $c = 1 ] && case $r in *"$w"*) ;; *) false;; esac;; esac || { echo "NOT $w: $* ($r)"; bad=1; }; }   # shut, free, dead (the program refuses to work), or shut with that word as the reason
c() { n=${8:-100}; q "$1" $2 $3 $4 $5 $6 $7 $(($5+n)) $(($6+n)) $(($7+n)); }   # a cube of n
c free ink PHerc0358 20250821151737 9728 0 0; c reserved ink PHerc0358 20250821151737 9730 0 0; c free ink PHerc0358 20250821151737-9.362um.zarr 9000 0 0 300; q shut ink PHerc0358 20250821151737 9000 0 0 9300 9 9 600
c shut wind PHerc0139 20250728140407 4400 2100 2700; c free ink PHerc0139 20250728140407 4400 2100 2700; c shut wind PHerc0139 20250728140407 4352 2048 2268; c free wind PHerc0139 20250728140407 4352 2048 2267   # 3 mm are 320.4 voxels
for u in wind v3 paint look run; do for i in 20250820143440 20250526151718 20990101000000; do c shut $u PHerc0500P2 $i 0 0 0; done; done
c "nobody has looked" wind PHerc0139 20990101000000 0 0 0; c "nobody has looked" wind PHerc0139 20250820143440 0 0 0
for s in 0125 0175B 0257 0268 0483A 0490A 0490B 0813 1203 0846A; do i=$(awk -F'\t' -v s=PHerc$s '$1=="-"&&$2==s{print $3;exit}' data/forbidden.tsv); for u in wind v3 look; do c "a scroll of" $u PHerc$s $i 100 100 100; done; [ $s = 0846A ] || c free fibre PHerc$s $i 100 100 100; done
for s in 0332 1218 1451 0306B 0343 0500P2; do i=$(awk -F'\t' -v s=PHerc$s '$1=="-"&&$2==s{print $3;exit}' data/forbidden.tsv); c shut fibre PHerc$s $i 100 100 100; [ $s = 0500P2 ] || c shut ink PHerc$s $i 100 100 100; done
for u in wind v3; do c free $u PHerc0826 20250821151701 8000 4600 4700; c shut $u PHerc0826 20250821151701 2700 4700 4800; c reserved $u PHerc0826 20250821151701 11281 4600 4700; done
c free fibre PHerc0813 20250821151723 8000 4600 4700; c shut wind PHerc0813 20250821151723 8000 4600 4700; c reserved fibre PHerc0813 20250821151723 30000 4600 4700; c judge fibre PHerc0813 20250821151723 3100 4700 4200
c shut judge2 PHerc0139 20261223220525 3000 3000 3000; c "nobody has looked" ink PHercParis3 20990101000000 0 0 0; c "held-out stretch" ink PHercParis3 20260427095331 45100 21300 2400
q dead drink PHerc0139 20250728140407 0 0 0 1 1 1; q dead ink PHerc0139 20250728140407 0 0 0 1 1 x; q shut wind PHerc0139 20250728140407 5 0 0 5 9 9
# tables that are not good
F=data/forbidden.tsv; X="wind PHerc0139 20250728140407 9000 9000 9000 9001 9001 9001"; q free $X; FORBIDDEN=$T/none q dead $X
sed '$d' $F > $T/f; FORBIDDEN=$T/f q dead $X; sed 20d $F > $T/f; FORBIDDEN=$T/f q dead $X; sed '9a wind	PHercX	2099' $F > $T/f; FORBIDDEN=$T/f q dead $X; sed 's/wind/wnid/g' $F > $T/f; FORBIDDEN=$T/f q dead $X; : > $T/f; FORBIDDEN=$T/f q dead $X
{ cat $F; grep -m1 PHerc0139 $F; } > $T/f; FORBIDDEN=$T/f q dead $X; sed '$d' data/heldout-ink.tsv > $T/f; HELDOUT_INK=$T/f q dead ink PHerc0139 20250728140407 0 0 0 1 1 1
# the sources against the table: the slice at every bar of the prize; the middle of every judge's box
grep -v '^#' data/reserved.tsv | awk -F'\t' 'NR==1{for(i=1;i<=NF;i++)c[$i]=i;next} $c["first_barred_z"]!="none"{z=$c["first_barred_z"]*2^$c["level"]; print $c["scroll"],$c["scan"],z,4000,4000,z+1,4001,4001}' > $T/bars; n=$(wc -l < $T/bars)
[ $n -ge 13 ] && [ "$(grep -c '	P, N ' data/reserved.tsv)" = 13 ] || { echo "the prize's bars are not all there"; bad=1; }
for u in ink wind v3 paint look fibre; do $B $u $T/bars | tail -1 | grep -qx "$n boxes, $n barred" || { echo "NOT shut: a bar of the prize, for $u"; bad=1; }; done
{ grep -v '^#' data/judgeboxes.tsv | awk -F'\t' 'NR>1{print $1,$2,$4,$5,$6,$7,$8,$9}'; grep -v '^#' data/judge2.tsv | awk -F'\t' 'NR>1{q=2^$3;split($2,a,"-");print $1,a[1],$5*q,$6*q,$7*q,($5+256)*q,($6+256)*q,($7+256)*q}'; } > $T/boxes; n=$(wc -l < $T/boxes)
for u in wind v3; do $B $u $T/boxes | tail -1 | grep -qx "$n boxes, $n barred" || { echo "NOT shut: a judge's box, for $u"; bad=1; }; done
rm -rf "$T"; [ $bad = 0 ] && echo ok; exit $bad
