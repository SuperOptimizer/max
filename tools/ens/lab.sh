#!/bin/bash
# lab.sh SET.SCAN ... : (on the machine) one set's sheets on one scan's own voxels -> $O (/root/lab/set)/ens-SET.SCAN.zarr, sheets in $W, between in $R: soft3d.py (the mean on the written face, --fall 15), airink.py, softmap.py (three nets .26 .71; V3 and V4 alone .281 .684)
cd /root/lp; export BOX_HOLES=1 NT_VC_DEBLOCK=0 PYTHONPATH=/root/lp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JOBS=${JOBS:-6}; S=/root/scans W=${W:-/root/sh/ens3b} O=${O:-/root/lab/set} R=${R:-/root/sh/raw} P=${P:-/root/plain}; export TMPDIR=/dev/shm; renice -n 15 $$ > /dev/null; mkdir -p $R $O
for x in "$@"; do i=${x##*.} n=ens-$x; [ -s $O/$n.txt ] && continue; mkdir $R/$n.lock 2> /dev/null || continue; z=$(ls -d $S/$i-*.zarr | head -1); u=$(basename $z | sed 's/^[0-9]*-\([0-9.]*\)um.*/\1/'); l=0; case $u in 2.*) l=2; u=$(python3 -c "print(4*$u)");; esac
  lv=".26 .71"; case $x in E0*) lv=".281 .684";; esac
  rm -rf $R/$n.zarr $R/$n-c8.zarr $R/$n-a.zarr $R/$n-a-c8.zarr $O/$n.zarr
  export PLAIN=$P/$i   # (the scan's chunks unpacked once, 2 MB each, for as long as a set works on it; finished sheets of a set that broke off stay)
  { python3 -W ignore tools/soft3d.py $W/$x/sheets $z/$l $u $W/$x/maps $R/$n.zarr --nets m --order $W/$x/order.tsv --jobs $JOBS > $R/$n.log 2>&1 && tail -1 $R/$n.log && python3 tools/airink.py $R/$n.zarr $z/$l $R/$n-a.zarr && python3 tools/softmap.py $R/$n-a.zarr $O/$n.zarr $lv; } > $O/$n.t 2>&1 && mv $O/$n.t $O/$n.txt && rm -rf $R/$n.parts && echo "$(date -u +%H:%M) $x $(tail -1 $O/$n.txt)" || echo "LABFAILED $x $(tail -2 $O/$n.t) $(tail -2 $R/$n.log)"
  rm -rf $R/$n.lock; ls -d $R/ens-*.$i.lock > /dev/null 2>&1 || rm -rf $P/$i
done; echo LABDONE
