#!/bin/bash
# labrule.sh KK: which labels does the long run take after two branches from save KK, br-KK (the usual list) and be-KK (hand labels .35, readers' marks only where they agree)? Written on 28 December 2026, 05:49 UTC, before any figure of either branch was known; it takes the place of the tie rule of 04:40 (a tie went to be-KK if Paris 4 was down):
#  be-KK only if it is better than br-KK on Paris 4's held-out boxes by two paired errors and not under it by two on the held-out columns, read where all three readers agree (that word 06:07 UTC, still before any figure; the whole ground is told beside it, for where they differ the second list would be punished for not copying one of them); else the usual list, a tie too. For Paris 4's own training boxes had learnt (loss 1.30 to 1.17) while its held-out ones lost .037: places learnt by heart, which more visits would not mend
# Sets EXTRA, KINDS and SHARE, whatever stood there. DRY=1: only says it
k=$1; cd /root/arm/long2; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; A=br-$k B=be-$k
[ -s br/p4-$B-$A.txt ] || (cd /root/ph1; python3 /root/maxg/tools/ph2/p4pair.py $A $B) > br/p4-$B-$A.txt 2>&1
[ -s p0211look-vol.npz ] || nice python3 ../rejudge.py p0211look.npz ../mean0211.npz $(ls look/pts0211-*.npz)   # (the readers' own word at every point, for a figure on agreed ground)
read q qe <<< "$(sed -n 's/^score .* \([+-][0-9.]*\) +- \([0-9.]*\)$/\1 \2/p' br/p4-$B-$A.txt)"
for x in 0211 1447; do nice python3 ../agreeauc.py look/pts$x-$A.npz n=look/pts$x-$B.npz; done > br/auc-$B-$A.txt 2>&1; two() { sed -n "s/^$1 .*(\([+-][0-9.]*\)+-\([0-9.]*\))\$/\1 \2/p" br/auc-$B-$A.txt | awk '{m+=$1;v+=$2*$2;n++}END{if(n==2)printf "%+.4f %.4f\n",m/2,sqrt(v)/2}'; }
read c ce <<< "$(two "where they agree")"; read o oe <<< "$(two all)"
W=$(awk -v q=${q:-x} -v qe=${qe:-x} -v c=${c:-x} -v ce=${ce:-x} 'BEGIN{print (q!="x"&&c!="x"&&q>=2*qe&&q>0&&c>=-2*ce)?"be":"br"}')
echo "$(date -u +%H:%M:%S) LABELS $W-$k (be less br: Paris 4 ${q:-?} +- ${qe:-?}, columns where the three readers agree ${c:-?} +- ${ce:-?}, on all their ground ${o:-?} +- ${oe:-?})"; [ -n "$DRY" ] && exit 0
for x in KINDS SHARE; do if [ $W = be ]; then cmp -s $x $x-end || { cp $x $x-usual && cp $x-end $x; }; elif cmp -s $x $x-end; then for o in $x-usual $x-3; do [ -s $o ] && { cp $o $x; break; }; done; fi; done
if [ $W = be ]; then echo "--sharp .05,.59" > EXTRA; else rm -f EXTRA; fi; echo $W > br/labels-$k
