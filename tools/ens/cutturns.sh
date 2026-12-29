#!/bin/bash
# cutturns.sh: the two old held-out turns of PHerc0211 (map columns 3,644-4,103 and 4,585-5,094, all rows) out of the whole strip's stretched volumes too, so that columns and turns both judge the long run. In a second folder of hard links (cols/t; a changed chunk is written anew, cols/s stays as the stroke arms read it). Then the check on the judge's own points, the crops counted anew, and all.tsv's rows of this scroll replaced (volumes that all.tsv had dropped stay dropped)
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; N=/root/maxn/tools; say() { echo "$(date -u +%H:%M:%S) $*"; }
[ -e cols/t ] || { cp -al cols/s cols/t; nice -n 5 python3 holdfine.py /root/r0211/unroll.map cols/t 5 3644-4103 4585-5094 > cutturns.txt 2>&1 || { say "CUTFAILED $(tail -n 1 cutturns.txt)"; exit 1; }; say "$(grep -c 'taken out' cutturns.txt) volumes: $(awk -F'[()]' '/taken out/{s+=$(NF-1)}END{print s}' cutturns.txt) face voxels taken out"; }
python3 cutrest.py cols/t held.npz cols/held.npz || { say "CUTFAILED labels left"; exit 1; }
sed 's#/root/arm/cols/s/#/root/arm/cols/t/#' cols/win.lst > cols/win-t.lst; mkdir cols/counts-t; COUNTS=/root/arm/cols/counts-t BOXES=/root/ph2/run/mix.boxes JOBS=12 nice -n 5 python3 $N/ens/cover.py cols/pieces-t.tsv cols/win-t.lst | tail -1
python3 - <<'P'
import os
old=list(open("long2/all.tsv")); f=lambda l: l.split("\t")[1].startswith("PHerc0211"); vols={l.split("\t")[1] for l in old}; new=[l for l in open("cols/pieces-t.tsv") if l.split("\t")[1] in vols]; s=lambda L: sum(float(l.split("\t")[2]) for l in L if f(l)); k=[l for l in old if not f(l)]+new; print("0211 in all.tsv: %d crops -> %d, labelled cells %.4f of before"%(sum(map(f,old)),len(new),s(new)/s(old))); open("long2/all.t","w").writelines(k); os.replace("long2/all.t","long2/all.tsv"); open("long2/all.lst","w").writelines(l.split("\t")[4] for l in k)
P
cut -f5 cols/pieces-t.tsv > cols/pieces-t.lst; cd long2; sed 's#../cols/pieces.lst#../cols/pieces-t.lst#' rows.py > rows-t.py; python3 rows-t.py; python3 $N/labelnets.py all.lst 2>&1 | tail -2 | cut -c1-300; say CUTTURNSDONE
