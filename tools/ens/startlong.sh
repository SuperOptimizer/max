#!/bin/bash
# startlong.sh DIR [--dry]: once S-rate and S-eight are scored, the long run in DIR (longprep.sh) starts by itself with the settings fixed beforehand (docs/ink-train.md, "The long run"):
# an arm passes (over step 9,000 by .02 and two paired errors, blank not higher by over two): its settings, the higher one's if both do; else S-rate's if it is not under step 9,000 by over .01, S-eight's only if ahead of it by .01; both under by over .01: no start
D=$1; cd /root/ph2/small; say() { echo "$(date -u +%H:%M:%S) $*"; }
one() { awk -v n=$1 '$0==n" less s-9000"{g=1;next} / less pr-E$/{g=0} g&&/MEAN/{for(i=1;i<NF;i++){if($i=="MEAN")m=$(i+1); if($i=="first"){split($(i+1),q,"[+]-");d=q[1]+0;e=q[2]+0} if($i=="blank"){x=$(i+3);gsub(/[()]/,"",x);split(x,r,"[+]-");b=r[1]+0;c=r[2]+0}} p=(d>=.02&&d>=2*e&&b<=2*c)?1:0; print m,d,e,b,c,p; exit}' $2; }
until grep -q "SMALLDONE S-rate" rate.log && grep -q "SMALLDONE S-eight" eight.log; do grep -q SMALLFAILED rate.log eight.log && { say "STARTFAILED an arm failed"; exit 1; }; [ "$2" = --dry ] && break; sleep 5; done
R=${RL:-rate.log} G=${GL:-eight.log}; read rm rd re rb rc rp <<< "$(one ${RN:-S-rate} $R)"; read gm gd ge gb gc gp <<< "$(one ${GN:-S-eight} $G)"; [ -n "$rp" ] && [ -n "$gp" ] || { say "STARTFAILED no scores: '$rm $rd' '$gm $gd'"; exit 1; }
w=$(awk "BEGIN{if($rp&&$gp) print ($gm>$rm)?\"eight\":\"rate\"; else if($gp) print \"eight\"; else if($rp) print \"rate\"; else if($rd<-.01&&$gd<-.01) print \"none\"; else if($gm>=$rm+.01) print \"eight\"; else if($rd>=-.01) print \"rate\"; else print \"none\"}")
say "S-rate $rm ($rd +- $re, blank $rb +- $rc, passes $rp), S-eight $gm ($gd +- $ge, blank $gb +- $gc, passes $gp): $w"; [ $w = none ] && { say "STARTFAILED both under step 9,000 by over .01: not started, decide by hand"; exit 2; }
[ $w = eight ] && X="--lr 1e-3 --every 8" || X="--lr 3e-4"; M=/root/maxg; [ "$2" = --dry ] && { say "dry: $X"; exit 0; }
[ -e $D/started ] && { say "STARTFAILED it has begun already"; exit 1; }; [ $w = eight ] && for f in $D/big-[0-9][0-9].lst; do python3 $M/tools/ens/order8.py $f $f.t && mv $f.t $f; done
echo "M=$M MORE='--p 512 $X --flat 9000 --ema .9995 --ramp 9 --save 4000' TV=14000M TUNE=" > $D/set.sh; touch $D/started; export WORK=16; say "LONGSTARTED $w: $(cat $D/set.sh)"
cp $M/tools/ens/bigrun.sh /root/ph2/longrun.sh; exec bash /root/ph2/longrun.sh $D /root/ph2/run/keep/s-9000.nwc 9000 >> $D/bigrun.log 2>&1
