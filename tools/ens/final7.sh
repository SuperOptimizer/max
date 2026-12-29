#!/bin/bash
# final7.sh: after the long run's last part and its looks: the last mean (av8-07) on the judges that are not in contrun's and avlook's looks, the hand-over state, then the net pulled back (pullback.sh)
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2; L=/root/arm/long2 W=/root/arm/top; say() { echo "$(date -u +%H:%M:%S) $*"; }
until grep -q "PAIR av8-07 less the start" $L/look/av8-07.txt 2> /dev/null; do sleep 2; done; while pgrep -x infer > /dev/null; do sleep 2; done; say "FINAL7 begins"
A=/root/arm/long2/br/av8-07.nwc; S=/root/arm/stroke/keep/S60.nwc
bash topread.sh c306 S60=x av806=x av807=$A > top/c306-07.txt 2>&1; bash topread.sh c343 S60=$S av807=$A > top/c343-07.txt 2>&1; bash topread.sh t1 S60=x av805=x av806=x av807=$A > top/t1-07.txt 2>&1; for t in c306 c343 t1; do say "TOP $t"; grep -A5 "^TOP all" top/$t-07.txt; grep LOO top/$t-07.txt; done
bash twinlook.sh av807=$A 2>&1 | tail -3; for r in S60 av805 av806; do [ -d twin/$r ] && nice python3 dgap.py twin $r av807 2>/dev/null | grep "less $r" | grep -E "TAUGHT|chen" | sed "s/^/D /"; done | sort -u; say "FINAL7 twins"
UM=8.64 nice python3 strokejudge.py pts "0306B never taught" $W/c306.npz $W/c306 S60=$W/c306-S60.npy av806=$W/c306-av806.npy av807=$W/c306-av807.npy; UM=8.64 nice python3 strokejudge.py pts "0343 never taught" $W/c343.npz $W/c343 S60=$W/c343-S60.npy av807=$W/c343-av807.npy; nice python3 strokejudge.py pts "0139 upper third" $W/t1.npz $W/t1 S60=$W/t1-S60.npy av805=$W/t1-av805.npy av806=$W/t1-av806.npy av807=$W/t1-av807.npy
nice python3 strokejudge.py pic "1447 letters" ann/pic-av807.npz tea_0 34.56 S60=ann/pic-start.npz@nowF_0 av805=ann/pic-av805.npz@nowF_0 av806=ann/pic-av806.npz@nowF_0 av807=nowF_0; for f in "PAIR=1 FIRST=av806 UM=8.64 pts 0306B $W/c306.npz $W/c306 av806=$W/c306-av806.npy av807=$W/c306-av807.npy" "PAIR=1 FIRST=av806 UM=8.64 pic letters ann/pic-av807.npz tea_0 34.56 av806=ann/pic-av806.npz@nowF_0 av807=nowF_0" "PAIR=1 FIRST=av806 UM=9.362 pts 0139-upper $W/t1.npz $W/t1 av806=$W/t1-av806.npy av807=$W/t1-av807.npy"; do set -- $f; env $1 $2 $3 nice python3 strokejudge.py ${@:4}; done
(cd /root/ph1; nice python3 /root/arm/p4edge.py S60 av8-05 av8-06 av8-07); say "FINAL7 strokes"
bash state6.sh; say "FINAL7 state"
bash pullback.sh $A av8-07 .8 .6; say FINAL7DONE
