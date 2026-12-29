# r2test.sh NAME SKIP,SKIP : round two's tests on the pieces not seen before (NAMEn) once NAME is read
cd /root/sh; . /root/env.sh; export PYTHONPATH=/root/lp OMP_NUM_THREADS=1 JOBS=40; G=$1; mkdir -p out sheets/${G}n maps3/${G}n
head -1 sheets/$G/sheets.tsv > sheets/${G}n/sheets.tsv
for k in $(tail -n +2 sheets/$G/sheets.tsv | cut -f1); do case ",$2," in *,$k,*) continue;; esac; ln -sfn /root/sh/sheets/$G/$k sheets/${G}n/$k; ln -sfn /root/sh/maps3/$G/$k.npz maps3/${G}n/$k.npz; grep "^$k" sheets/$G/sheets.tsv >> sheets/${G}n/sheets.tsv; done
bash tests.sh ${G}n sheets/${G}n; python3 -W ignore tools/teach/sidetest.py sheets/${G}n maps3/${G}n out/${G}n-side.tsv .58; cut -f1-9 out/${G}n-lines.tsv; cut -f1-14 out/${G}n-side.tsv; echo TESTSDONE
