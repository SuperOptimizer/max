#!/bin/bash
# stands where contrun.sh looks for the trainer (first24.bin beside it is the program): options for the long run alone that came after its start, read at every part's beginning (long2/EXTRA), and a save every 2,000 crops (keepsaves.sh). At the beginning of the part after a branch the labels are settled first (labrule.sh, whose rule is newer than fall.sh's of 28 December)
B=$(dirname $(readlink -f $0))/first24.bin; L=/root/arm/long2; [ "$3" = run ] || exec $B "$@"
for f in $L/br/be-[0-9][0-9].nwc; do k=${f##*/be-}; k=${k%.nwc}; [ -s $f ] && [ ! -s $L/br/labels-$k ] && bash /root/arm/labrule.sh $k >> $L/contrun.log 2>&1 < /dev/null; done
A=("$@"); for ((i=0;i<${#A[@]};i++)); do [ "${A[i]}" = --save ] && A[i+1]=2000; done
exec $B "${A[@]}" $(cat $L/EXTRA 2> /dev/null)
