#!/bin/bash
# stack.sh NAME VOLUME [MINCM2 1]: a loose piece that is a stack of layers (no centre line, no turns), the whole way on one rented card, from the scan to sheets: Winding Surface Model v3 on two grids half a tile apart, both solved together, the sheets followed by the layer numbers' own slopes (slope.py), judged by a third grid read in three rows of tiles that no solve sees. UM in the environment: the voxel read, for areas (8.139); LEVEL: the level of the scan that is read as ct/0 (0; 2 for a scan of 2.4 um); MASKLEVEL: the level the mask is made from (LEVEL + 4; a finer one is halved until it is that).
# From the machine: MAX (this repo; out/stk built), BIN (wsm, uwk), WT (v3's weights), KEEP (goes home as it is filled). Goes on where it stopped: the kept tiles of each grid go home as soon as they are whole. docs/unroll.md
set -eo pipefail; n=$1; v=$2; MIN=${3:-1}; W=/root/w-$n; F=$MAX/tools/frag; mkdir -p "$W" "$KEEP/$n"; cd "$W"; t() { echo "$(date -u +%H:%M:%S) $*"; }; C=$(nproc); export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export NWC_TUNE=0 NWC_SEARCH=0 NWC_PREC_SET=$MAX/data/wsm-dec8.set
export LEVEL=${LEVEL:-0}; ML=${MASKLEVEL:-$((LEVEL + 4))}; python3 $F/get.py ct $n $v $ML; python3 $F/get.py ct $n $v $LEVEL; [ $LEVEL = 0 ] || ln -sfn $LEVEL ct/0; [ -e papyrus.mask ] || HALVE=$((LEVEL + 4 - ML)) python3 $F/mask.py $BIN/uwk ct/$ML papyrus.mask mask.png; cp papyrus.mask mask.png $KEEP/$n/
read -r Z Y X <<< "$(python3 -c 'import json; print(*json.load(open("ct/0/zarr.json"))["shape"])')"; E=$(((Z + 7) / 8 * 8))
( mkdir -p ctdir; for ((z = 0; z < Z; z += 256)); do b=$((z + 256)); [ $b -gt $E ] && b=$E; f=ctdir/$(printf 'z%05d-%05d' $z $b).uwn; [ -e $f.zst ] || { UW_THREADS=$((C * 5 / 8)) nice -n 10 $BIN/uwk norms ct/0 ctdir/part.uwn.zst $z $b > /dev/null && mv ctdir/part.uwn.zst $f.zst; }; done; t "directions of the scan: $(du -sh ctdir | cut -f1)" ) & NP=$!
rows() { python3 -c "n, l = $Z, $1; print(len([0, *range(l or 154, n - 192, 154), n - 192]))"; }
tiles() { $BIN/wsm tiles $WT ct/0 $Z $Y $X t$1 --overlap 38 --zt $2,$3 --where papyrus.mask --shift $1,$1,$1 > log-$1-$2.txt 2>&1 || { tail -n 3 log-$1-$2.txt; exit 1; }; grep '^wsm tiles:' log-$1-$2.txt | tail -n 1 | cut -c1-120; }
read1() {   # grid $1: the rows of tiles that have no mark yet
  local s=$1 a b R K=; R=$(rows $s)
  for ((a = 0; a < R; a += 3)); do b=$((a + 3)); [ $b -gt $R ] && b=$R; [ -e k$s.$a ] && continue; tiles $s $a $b; [ -z "$K" ] || wait $K; ( $BIN/uwk keep t$s k$s $a $b --drop 1 | tail -n 1 | cut -c1-120 && touch k$s.$a ) & K=$!; done; [ -z "$K" ] || wait $K
}
for s in 0 78; do
  if [ -e $KEEP/$n/wsm$s.tar ]; then [ -d k$s ] || tar xf $KEEP/$n/wsm$s.tar; $BIN/uwk sound k$s | tail -n 4; [ ${PIPESTATUS[0]} = 0 ] || exit 1; t "grid $s lay there"; continue; fi
  # another machine's grid with some rows taken out (k$s and its marks) and those rows as it read them (old$s): read here and held against them. More than two tiles that say something else, beyond the broken ones: that machine is not believed, all is read here
  if [ -e $KEEP/$n/part$s.tar ] && [ ! -d k$s ]; then tar xf $KEEP/$n/part$s.tar; fi
  read1 $s
  if [ -d old$s ] && [ ! -e old$s/seen ]; then $BIN/uwk sound k$s old$s | tail -n 12 | tee sound$s.txt; cp sound$s.txt $KEEP/$n/; read -r far mean <<< "$(sed -n 's/.*in one, \([0-9]*\) differ.*tiles: \([0-9.]*\).*/\1 \2/p' sound$s.txt)"
    touch old$s/seen; if [ "${far:-9}" -gt 2 ]; then t "grid $s: $far tiles of the other machine say something else: all of it is read here"; rm -r k$s; for ((a = 0; a < $(rows $s); a += 3)); do rm -f k$s.$a; done; read1 $s; fi; fi
  $BIN/uwk sound k$s | tail -n 4; [ ${PIPESTATUS[0]} = 0 ] || exit 1
  tar cf k$s.tar k$s && mv k$s.tar $KEEP/$n/wsm$s.tar; t "grid $s: $(du -sh k$s | cut -f1)"
done
R=$(rows 38); for q in 1 2 3; do a=$((R * q / 4)); [ -e j.$a ] || { tiles 38 $a $((a + 1)); touch j.$a; }; done; wait $NP; [ "$(ls ctdir/*.uwn.zst | wc -l)" = $(((Z + 255) / 256)) ] || { t "directions missing"; exit 1; }
S=$MAX/out/stk; t solve; $S solve f.fld ctdir 0 $E k0 k78 > solve.log 2>&1 || { tail -n 3 solve.log; exit 1; }; tail -n 1 solve.log; $S cross f.fld f.crs k0 k78 | tail -n 1; $S ct f.crs ct/0 | tail -n 1; t slopes; python3 $F/slope.py f.fld g.fld; for g in f g; do $S sheets f.crs $g.fld $g.sht --min .1 > sheets-$g.log 2>&1 || { tail -n 3 sheets-$g.log; exit 1; }; t "$g: $(tail -n 1 sheets-$g.log)"; done
for g in f g; do echo "$g: $(python3 $F/judge.py $g.sht t38)"; done | tee judge.txt
rm -rf seg; python3 $F/export.py g.sht f.crs seg $n $n/volumes/$v.zarr --min $MIN --procs $((C / 2)) | tee export.txt; python3 $F/seen.py $BIN/uwk ct/0 g.sht seen | tee seen.txt; t home
tar -C seg -cf seg.tar . && zstd -q -T0 -10 seg.tar -o seg.tar.zst -f; zstd -q -T0 -10 g.sht -o g.sht.zst -f; for f in seg.tar.zst g.sht.zst seen*.jpg judge.txt export.txt seen.txt solve.log sheets-f.log sheets-g.log; do cp $f $KEEP/$n/$f.p; mv $KEEP/$n/$f.p $KEEP/$n/$f; done; cp seg/sheets.tsv seg/overview*.png $KEEP/$n/; t "STACK $n DONE"
