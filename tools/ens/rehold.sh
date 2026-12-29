#!/bin/bash
# rehold.sh K [NET.nwc W]: while run7.sh waits at p7/HOLD before eighth K: the volumes that have come since are taken, the native cubes are tried once, the lists' recipe is written anew from spec.tsv, and, if a net is named, the run's weights are set W of the way from NET to where the run stands (0: NET itself; blend.py). Then the hold is lifted
cd /root; export LAST=1798554001 CORES=$(nproc); sed '/^part pk pk/,$d' /root/run7.sh > /root/arm/pub/f7r.sh; . /root/arm/pub/f7r.sh; . /root/env.sh; k=$1 S0=$K/best/$START.nwc
[ -e $P/HOLD ] || { say "rehold: nothing waits"; exit 1; }; pgrep -f "passes.py plan $P/now.tsv" > /dev/null || { say "rehold: the plan is not there yet"; exit 1; }
[ -f $D/labs ] || { say "rehold: no hand labels"; exit 1; }; while read -r v n; do h=$(find $v -type f | wc -l); [ $h -ge $n ] || { say "rehold: $v holds $h files of $n"; exit 1; }; done < arm/pub/mean-sets.tsv
fine "$(lists $k)"; take $k
awk -v f=$(grep -qs "^FINE7 OK" $K/logs/c3/fine7.txt && echo 1) '/^@/{if(f||$1!~/fine/)print;next}$6<100{if(!f)NF=NF<7?NF:7;print}' $P/spec.tsv > $P/now.t; mv $P/now.t $P/now.tsv; cat $P/now.tsv | cut -c1-60
if [ -n "$2" ]; then (exec 9> $P/state.lock; flock 9; cp $R/d/run/last.nwc /root/arm/pub/before-$k.nwc; python3 /root/maxx/tools/ens/blend.py $R/d/run/last.b $2 $R/d/run/last.nwc $3 && mv $R/d/run/last.b $R/d/run/last.nwc) || { say "rehold: no blend"; exit 1; }; rm -rf $R/d/avg/[0-9]*.nwc; say "REHOLD: before eighth $k the net was set to $3 of the way from $(basename $2) to where it stood"; fi
[ "$3" = 0 ] && echo $k > $P/again   # (back at the start weights: what was taught before does not count, passes.py seen)
rm $P/HOLD; say "REHOLD: eighth $k goes on: $(grep '^@' $P/now.tsv | sed 's#.*/##' | tr '\n' ' ')"
# the next halt: after eighth K's look rule8.py decides (look7.sh: GO takes END7 away), and the plan after it waits again
t=$(date +%s); until grep -q "PLANDONE" $P/plan-$k.txt 2> /dev/null && [ $(stat -c %Y $P/plan-$k.txt) -ge $t ] && ! pgrep -f "passes.py plan $P/now.tsv" > /dev/null; do sleep 2; [ $(($(date +%s)-t)) -gt 900 ] && { say "rehold: no plan within 15 minutes"; exit 1; }; done; touch $P/HOLD /root/arm/END7; echo "# held after eighth $k" >> $P/spec.tsv; say "REHOLD: $(grep "^part 0$k" $P/plan-$k.txt | cut -c1-220); after its look rule8.py decides, END7 stands until it says GO"
