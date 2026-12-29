#!/bin/sh
# againpack.sh ID NEWID: the files again.sh needs, for strips ID (read before) and NEWID, to lay2's cl/again-ID
set -e; cd $HOME/inkgen/atlas; T=~/max-wt/atlas/tools/atlas; W=strips/tenth/pack-$1; rm -rf "strips/tenth/pack-${1:?}"; mkdir -p $W/tree/inkgen/atlas/strips
cp $T/way/again.py $T/way/again.sh $T/way/writing.py $T/move.py $T/strip.py $T/patch.py $W/; cp $T/way/search1.py $T/way/win.py $T/way/colsD.py $T/rows.py $W/tree/inkgen/atlas/strips/
cp strips/$1/maps.txt $W/old.names; cp strips/$2/maps.txt $W/new.names; cp strips/${2}/places.tsv $W/ 2>/dev/null || true; cp new/$1/d/plan.json $W/old-plan.json; cp new/$1/d/strip.json $W/old-strip.json
grep -l "$(whoami)" -r $W && echo "holds a home path (strip.json's prefix is replaced on the machine)"; sed -i 's#C:/Users/[a-z]*/#/x/#g' $W/old-strip.json; ! grep -rl "Users/" $W || exit 1
(cd $W && tar cf - .) | venv/Scripts/python.exe strips/lay1.py "mkdir -p cl/again-$1; cd cl/again-$1; tar xf -; ls | tr '\n' ' '" max-spot-lay2 2>&1 | tail -n 1
