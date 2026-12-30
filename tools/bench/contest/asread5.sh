# asread5.sh S LO SENSE UM HI LOWERVOTES THIRDVOTES: a contest scroll whose lower solves as read are not kept: made anew from the public votes (NOSIGNS: the turned blocks are looked for over the whole height), then third.sh: the whole height, the reserved third with it (RESERVED: unwrapping only)
S=$1; LO=$2; SE=$3; UM=$4; HI=$5; W=PHerc$S/representations/predictions/windings; cd /root; . env.sh; t() { echo "$(date -u +%T) $S $*"; }; N=$((1 - LO))
[ -e votes/$S/.whole ] || { python3 -I pkg/getvotes.py $S $W/$6 16 | tail -n 1 | grep "VOTES THERE" || { t "LOWER VOTES NOT GOT: FAILED"; exit 1; }; touch votes/$S/.whole; }
echo $SE > votes/$S/home/sense; bash mkh.sh $S; [ "$(ls votes/$S/home/ | grep -c "\.here$")" = $N ] || { t "NOT $N SLABS: FAILED"; exit 1; }
[ -e $S/slabs.txt ] || { R=newroot$S; mkdir -p $R; for a in pkg max bin w.pt.zst wsm-dec8.set cut1e-9.npz tozarr.py; do ln -sfn /root/$a $R/$a; done; ROOT=/root/$R python3 pkg/adapt.py $S && mv $R/$S $S || { t "ADAPT FAILED"; exit 1; }; }
mkdir -p $S/lay/raw3; touch $S/lay/raw3/up.done; A=$S/asread
[ -e $A/done ] || { KEEP=/root/votes NOLAY=1 NOSIGNS=1 NJ=6 bash pkg/fromvotes.sh $S $LO 0 > logs/from$S.log 2>&1; grep -q "ready for whole3" logs/from$S.log || { t "SOLVES FAILED: $(tail -n 1 logs/from$S.log)"; exit 1; }
 for k in $(seq $LO 0); do for e in geo.npz g s npz n mid.npz num.npz; do [ -e $S/Jw/$k.$e ] || { t "slab $k: no $e: FAILED"; exit 1; }; done; done; mkdir -p $A; mv $S/Jw $A/Jw; touch $A/done logs/fed-$S-asread; t "$N slabs of the lower part as read"; }
bash pkg/third.sh $S $LO $HI $UM $6 $7
