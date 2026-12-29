#!/bin/bash
# add6.sh FROM W ..: new label volumes into the bridge while it runs (run6.sh): the crops of each folder W (w0139c, w0826c ..: join.sh prep and cut, their volumes in W/s) that p6/all6.tsv does not hold yet go in, their papyrus named with a c; then parts FROM to 15 are drawn anew (draw6.sh, shares p6/SHARE) and laid where contrun.sh takes them. A part that is prepared already (part-KK.lst) stays as it is
cd /root/arm; F=$1; shift; Q=p6; L=long2
for w in "$@"; do [ -s $w/pieces.tsv ] || { echo "ADD6FAILED $w has no pieces"; exit 1; }; sed 's/\tPHerc\([0-9]*\)-z/\tPHerc\1c-z/' $w/pieces.tsv > $Q/new.t; python3 zbar.py judge-thirds.tsv $Q/new.t || exit 1
  awk -F'\t' 'NR==FNR{h[$5]=1;next}!($5 in h)' $Q/all6.tsv $Q/new.t > $Q/new.tsv; cat $Q/all6.tsv $Q/new.tsv > $Q/all.t && mv $Q/all.t $Q/all6.tsv; [ -s $w/rows.lst ] && cat $w/rows.lst >> $Q/rows.lst; echo "$w: $(wc -l < $Q/new.tsv) new pieces of $(wc -l < $Q/new.t); $(wc -l < $Q/all6.tsv) in all"; done; rm -f $Q/new.t $Q/new.tsv
for k in $(seq $F 15); do K=$(printf %02d $k); [ -e $L/part-$K.lst ] && { echo "part $K stays"; continue; }; for f in $L/pre/part-$K.lst $L/pre/n-$K.lst; do [ -e $f ] && mv $f $f.was; done; done
bash draw6.sh $F 15 || exit 1
for k in $(seq $F 15); do K=$(printf %02d $k); [ -e $L/part-$K.lst ] || { cp $L/pre/part-$K.lst $L/n.t && mv $L/n.t $L/n-$K.lst; }; done; bash plan6.sh; echo "$(date -u +%T) ADD6DONE"
