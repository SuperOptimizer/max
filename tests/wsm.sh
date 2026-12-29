#!/bin/sh
# tests/wsm.sh [PYTHON]: the winding sync and the tile fuse against known answers. Built first: sh build.sh wsm uw. The net itself: `wsm ref` (docs/unroll.md)
set -e
cd "$(dirname "$0")/.."; P=${1:-python}; T=out/wsmtest; mkdir -p $T
"$P" tests/wsmsyn.py make $T/a
out/uw sync $T/a $T/a.f32 > $T/sync.log 2>&1; "$P" tests/wsmsyn.py sync $T/a $T/a.f32
out/uw sync $T/a $T/am.f32 --med > $T/med.log 2>&1; "$P" tests/wsmsyn.py sync $T/a $T/am.f32
for h in vote circ med mean; do out/wsm fuse $h $T/f$h $T/a $T/a/k1 $T/a/k2 $T/a/k3 > $T/fuse.log 2>&1; "$P" tests/wsmsyn.py fuse $T/a $T/f$h; done
# uw field: the same scroll, and with a whole turn planted inside two tiles (.5 %: the planted steps' own cells, about .2 %, are wrong whatever a solver does)
printf '0 400 400\n400 400 400\n' > $T/umb.txt; "$P" tests/wsmsyn.py make $T/p locked
for q in .002 .005; do
  [ $q = .005 ] && "$P" tests/wsmsyn.py plant $T/p
  out/uw sync $T/p $T/p.f32 --whole --circ > $T/p.log 2>&1; out/uw field $T/p $T/p.f32.tsv $T/p.npy --umb $T/umb.txt --sense 1 --grid $T/p.grid > $T/fld.log 2>&1; "$P" tests/wsmsyn.py grid $T/fld.log $T/p.grid $q
  # uw sheets on that field: the clean spiral exactly, the planted one no worse than the field it starts from
  out/uw field $T/p $T/p.f32.tsv - --umb $T/umb.txt --sense 1 --lock 0 --snap 1 --fine $T/p.fine > /dev/null 2>&1; "$P" tools/wsmfull.py boxpolar $T/p.fine 173 404 404 $T/umb.txt 1 $T/pf.npy > /dev/null
  out/uw sheets $T/pf.npy 616 952 $T/ps.npy --sense 1 --near 0 --wrad .3 > $T/sh.log 2>&1; "$P" tests/wsmsyn.py polar $T/p $T/ps.npy $q
done
# uw vote: the two sides of the cut behind the centre line (it leans, so that its cells begin above and below it)
mkdir -p $T/v; printf '0 400 400\n400 401.7 398.6\n' > $T/v/umb.txt; out/uw vote $T/v/v 346 808 808 $T/p,192,1,0,0,0 --umb $T/v/umb.txt --sense 1 --sect 32,8 --keep 1 > $T/vote.log 2>&1; "$P" tests/wsmsyn.py seam $T/p $T/v/v $T/v/umb.txt
# uw keep: tiles to volcomp zarr and back; uw norms: the sheet directions of flat sheets
out/uw keep $T/a $T/k.zarr 0 2 --q 64 --bq 4 > $T/keep.log; out/uw unkeep $T/k.zarr $T/kb 0 2 >> $T/keep.log; "$P" tests/wsmsyn.py keep $T/a $T/kb 64 2
"$P" tests/wsmsyn.py tall $T/a $T/t; out/uw keep $T/t $T/t.zarr 0 5 --q 64 >> $T/keep.log; out/uw unkeep $T/t.zarr $T/tb 0 5 >> $T/keep.log; "$P" tests/wsmsyn.py tallcheck $T/t $T/tb
"$P" tests/wsmsyn.py planes $T/pl; out/uw norms $T/pl/0 $T/pl/n.uwn 96 168 > $T/norm.log; out/uw normpolar $T/pl/umb.txt $T/pl/n.f32 96 160 $T/pl/n.uwn --rmax 90 >> $T/norm.log; "$P" tests/wsmsyn.py normals $T/pl $T/pl/n.f32
# a full disk must stop a writer, not leave a file with holes (Linux: /dev/full takes nothing)
if [ -c /dev/full ] && [ "$(uname -s)" = Linux ]; then
  for c in "sheets $T/pf.npy 616 952 /dev/full --sense 1 --near 0 --wrad .3" "field $T/p $T/p.f32.tsv /dev/full --umb $T/umb.txt --sense 1 --iters 1"; do
    if out/uw $c > $T/full.log 2>&1; then echo "FAIL: uw ${c%% *} calls a full disk a success"; exit 1; fi; grep -q "cannot write" $T/full.log || { echo "FAIL: uw ${c%% *} on a full disk:"; tail -2 $T/full.log; exit 1; }
  done; echo "full disk: field and sheets stop"
fi
echo "tests/wsm.sh: ok"
