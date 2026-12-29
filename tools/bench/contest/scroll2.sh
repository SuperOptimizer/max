# scroll2.sh SCROLL K0 LO HI: a contest scroll below the bar from nothing to its strip, on one card; the same command goes on where it was stopped. K0 the slab begun with, LO .. HI all of them. The winding's sense from K0's first grid (two votes, sense.py), halve.py for the chunks lay.sh reads, ready.py and lay.sh beside the tiles. Settings of PHerc0358. ONE=1: only slab K0 and its judge of trust, nothing laid. docs/wsm.md, "PHerc1447"
# KEEP: a folder whose files are sent off the machine as they appear and are back on the next one: votes (home/) and solves (Jw/) are linked into KEEP/SCROLL, and from there into place first. LATE: the file that says all of KEEP is back
S=$1; K0=$2; LO=$3; HI=$4; D=/root/$S; t() { echo "$(date -u +%H:%M:%S) $*"; }; cd /root; . /root/env.sh
[ -e $D/slabs.txt ] || { ROOT=/root/newroot$S python3 pkg/adapt.py $S && mv newroot$S/$S $D && sed "s#/root/bin/uw#/root/bin-$S/uw#" env.sh > $D/env9.sh || { t "ADAPT FAILED"; exit 1; }; }
cd $D; . ./env9.sh; export PYTHONWARNINGS=ignore; rm -f -- w/STOP w/STOPG w/STOPL; mkdir -p lay boxes/t boxes/a Jw home
into() { for f in "$1"/*; do case $f in *.part) ;; *) [ -f "$f" ] && [ ! -e "$2/${f##*/}" ] && ln "$f" "$2/";; esac; done; }   # what is not there yet, as hard links
if [ -n "$KEEP" ]; then mkdir -p $KEEP/$S/home $KEEP/$S/Jw; into $KEEP/$S/home home; into $KEEP/$S/Jw Jw; [ -s $KEEP/$S/home/sense ] && cp $KEEP/$S/home/sense w/sense
 (while [ ! -e w/STOPK ]; do [ -s w/sense ] && [ ! -e $KEEP/$S/home/sense ] && cp w/sense $KEEP/$S/home/sense
  for h in home/*.here; do k=${h#home/}; k=${k%.here}; [ -e "$h" ] && [ -e home/$k.grit.npy ] && [ ! -e $KEEP/$S/home/$k.here ] && for f in home/$k.*; do case $f in *.here) ;; *) ln -f $f $KEEP/$S/home/;; esac; done && ln -f $h $KEEP/$S/home/; done   # K.here last
  for m in Jw/*.mid.npz; do k=${m#Jw/}; k=${k%.mid.npz}; [ -e "$m" ] && [ ! -e $KEEP/$S/Jw/$k.mid.npz ] && for f in Jw/$k.*; do case $f in *.part|*.mid.npz) ;; *) ln -f $f $KEEP/$S/Jw/;; esac; done && ln -f $m $KEEP/$S/Jw/; done
  [ -n "$LATE" ] && [ -e "$LATE" ] && [ ! -e w/late.in ] && { into $KEEP/$S/home home; into $KEEP/$S/Jw Jw; touch w/late.in; }; sleep 10; done) &
fi
nohup nice python3 pkg/halve.py $D $D/lay/raw3 > logs/halve.log 2>&1 < /dev/null &
pgrep -f "gritwatch.py $S\$" > /dev/null || nohup nice python3 max/tools/bench/p3/gritwatch.py $S > logs/grit.log 2>&1 < /dev/null &
[ -n "$ONE" ] || (cd /root; python3 pkg/ready.py $D Jw $LO $HI 8 > $D/logs/ready.log 2>&1; [ -z "$LATE" ] || until [ -e $D/w/late.in ]; do sleep 5; done; tail -n 1 $D/logs/ready.log | grep -q "READY DONE" && PAR=8 bash pkg/lay.sh $S lay Jw $(seq $LO $HI) > $D/logs/layall.log 2>&1; t "$S lower strip: $(tail -n 1 $D/logs/layall.log)") &
bash pkg/findsense.sh $S $K0 &
K0=$K0 python3 -u max/tools/bench/p3/whole9.py plan > logs/go.log 2>&1; t "$S below the bar: rc $? $(tail -n 1 logs/whole9.log)"; [ -n "$KEEP" ] && [ -z "$ONE" ] && (until [ "$(ls $KEEP/$S/Jw/*.mid.npz 2> /dev/null | wc -l)" -ge $((HI - LO + 1)) ]; do sleep 10; done; sleep 20; touch w/STOPK) & 
wait; t "SCROLL DONE $S"
