# fit.sh NAME FOLD(p|q) FROM TAG: 1,000 steps on one part of a scroll, scored on the other at 0, 500, 1,000. Goes on where it stopped (holds of the card under 10 min)
HM=${MAX_HOME:-$(cygpath -m ~ 2>/dev/null || echo ~)}   # the folder that holds the working folders
. $HOME/ink/env.sh; cd $HOME/ink/max; C=$HM/ink/ceil; n=$1 x=$2 o=$C/$4-$1-$2; v=q; [ $x = q ] && v=p; mkdir -p $o
for k in 1 2 3 4 5 6; do [ "$(tail -n 1 $o/train.tsv 2>/dev/null | cut -f1)" = 1000 ] && grep -q "^1000	" $o/val.tsv && break
  gpu timeout 590 out/train.exe $C/$n-train-$x.tsv $o --p 192 --steps 1000 --minutes 6.5 --lr 3e-4 --warmup 20 --ema .98 --save 100000 --clip 10 --clipk 4 --seed 3 --cache 8 --workers 6 --from $3 --val $C/$n-val-$v.tsv --valevery 500 --valn 120 >> $o/log 2>&1; done
cat $o/val.tsv
