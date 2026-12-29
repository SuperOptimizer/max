#!/bin/bash
# again.sh SCROLL OLDUNWRAP NEWUNWRAP UM LIMIT PLACES: a strip before and after a new surface, on a rented machine, in a folder with again.py move.py strip.py patch.py writing.py rows.py old.names new.names old-plan.json old-strip.json and tree/inkgen/atlas/strips/ (search1.py win.py rows.py colsD.py): table.txt, show-K.jpg, checks.txt. "Before" is the old strip as it was read; "after" are the new answers brought onto the old strip's pixels, so that both stand on the same ground and no program can favour one. A step that is done is not done again
set -eo pipefail; cd "$(dirname "$0")"; R=$PWD; T=$R/tree/inkgen/atlas; export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; P="nice -n 19 ${PYTHON:-python3} -u"; V=https://dl.ash2txt.org/community-uploads/forrest/volcomp/$1; I=$V/representations/predictions/ink/reader-v3-v4-studio
for k in "old $2" "new $3"; do set -- "$1" "$2" "$3" "$4" "$5" "$6"; d=${k% *}; u=${k#* }
 [ -e $d/u.xyz.npy ] || $P again.py get $V/segments/$u $d; [ -e $d/p.npy ] || $P again.py answers $d $I-$u/maps $d.names $4
 mkdir -p maps-$d; xargs -a $d.names -P 8 -I{} sh -c "[ -e maps-$d/{} ] || { curl -sf --retry 5 -o maps-$d/{}.t $I-$u/maps/{} && mv maps-$d/{}.t maps-$d/{}; }"; done
[ -e new/m.npz ] || $P again.py match old new; $P again.py table old new | tee table.txt
[ -e show.ok ] || { $P again.py show old new $6 show $I-$2/maps old.names $I-$3/maps new.names | tee show.txt; touch show.ok; }
[ -e old/m.npz ] || $P again.py match new old; [ -e old/nodemap.npz ] || $P again.py need new old $5
mkdir -p back; cp old-plan.json back/plan.json; $P - <<Q
import json; J=json.load(open("old-strip.json")); J.update(prefix="old/s",blank=None); json.dump(J,open("back/strip.json","w"))
Q
[ -e old/s.xyz.f4 ] || $P - <<Q
import numpy as np
g=np.load("old/u.g.npy"); h,w=g.shape; g.tofile("old/s.g.u8"); open("old/s.txt","w").write(f"{h} {w}"); X=np.load("old/u.xyz.npy",mmap_mode="r"); f=open("old/s.xyz.f4","wb"); [np.asarray(X[r:r+256],"f4").tofile(f) for r in range(0,h,256)]
Q
[ -e moved.ok ] || { $P move.py maps-new old/nodemap.npz back moved moved-tmp --off 99 --jobs 10 | tail -n 1; touch moved.ok; }
for d in before after; do mkdir -p $T/new/$d/d $T/strips/$d; cp back/strip.json $T/new/$d/d/; done; $P again.py pair maps-old moved $T/strips/before/maps $T/strips/after/maps | tee checks.txt
for d in before after; do (cd $T; echo "== $d"; HOME=$PWD/../.. $P strips/search1.py $d 8); (cd $T/strips/$d; ls maps > $d.names; echo "{\"h\": $(cut -d' ' -f1 $R/old/s.txt), \"w\": $(cut -d' ' -f2 $R/old/s.txt), \"um\": $4}" > $d.json; $P $R/writing.py $d file://$PWD/maps chains-$d); done | tee -a checks.txt
echo COMPARED
