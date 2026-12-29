#!/bin/bash
# fillall.sh SETSROOT LABROOT OUTROOT JOBS SET.SCAN ... : beside.py over many volumes (not the four whose meshes leave the papyrus: linked as they are)
cd /root/lp; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; W=$1 L=$2 O=$3 J=$4; shift 4; mkdir -p $O
for x in "$@"; do n=ens-$x; [ -s $O/$n.txt ] && continue
  case $x in E0*) ln -sfn $L/$n.zarr $O/$n.zarr; echo "as it is" > $O/$n.txt; continue;; esac
  i=${x##*.}; u=$(basename $(ls -d /root/scans/$i-*.zarr | head -1) | sed 's/^[0-9]*-\([0-9.]*\)um.*/\1/'); case $u in 2.*) u=$(python3 -c "print(4*$u)");; esac
  [ -d $O/$n.zarr ] && rm -r $O/$n.zarr; python3 -W ignore tools/ens/beside.py $W/$x $L/$n.zarr $u $O/$n.zarr --jobs $J > $O/$n.t 2>&1 && mv $O/$n.t $O/$n.txt && echo "$(date -u +%H:%M:%S) $x $(tail -1 $O/$n.txt)" || echo "FILLFAILED $x $(tail -2 $O/$n.t)"
done; echo FILLDONE
