# reslow.sh SCROLL LO HI VOTENAME WAITLOG WAITWORD: a contest scroll whole with its reserved third (RESERVED), when its lower part was laid on another machine: the kept solves (/root/inSCROLL, from the store), the public votes, NOLAY; then, when WAITWORD stands in logs/WAITLOG and the upper votes are in votes/SCROLL-RESERVED, whole3.sh
cd /root; S=$1; LO=$2; HI=$3; python3 pkg/getlow.py $S $4 > logs/getlow-$S.log 2>&1; grep -q "\[\] GETLOW ENDS" logs/getlow-$S.log || { echo "$S RESERVED FAILED: votes"; exit 1; }
H=votes/$S/home; mkdir -p votes/$S/Jw x$S; for f in in$S/*.tar.zst; do zstd -dc $f | tar -x -C x$S --no-same-owner; done; mv -n x$S/Jw/* votes/$S/Jw/; cp in$S/sense $H/sense
for k in $(seq $LO 0); do for e in grit.npy sums.txt; do [ -e $H/$k.$e ] || cp x$S/home/$k.$e $H/; done; [ -e $H/$k.here ] || touch $H/$k.here; done
cat $H/*.sums.txt | while read h f n _; do [ -z "$n" ] || [ "$(stat -c %s $H/$f)" = "$n" ] || echo "$f"; done > logs/sizes-$S.txt; [ -s logs/sizes-$S.txt ] && { echo "$S RESERVED FAILED: votes under wrong names, $(head -3 logs/sizes-$S.txt | tr "\n" " ")"; exit 1; }   # each file as long as its slab's sums.txt says
echo "$(ls $H/*.here | wc -l) slabs, $(ls votes/$S/Jw/*.mid.npz | wc -l) solved, sense $(cat $H/sense)"
KEEP=/root/votes NOLAY=1 NJ=4 nice bash pkg/fromvotes.sh $S $LO 0; echo "$(date -u +%T) $S lower part ready"; rm -r x$S
until grep -q "$6" logs/$5; do sleep 20; done; KEEP=/root/votes bash pkg/whole3.sh $S $LO $HI; echo "$(date -u +%T) CHAIN${S}R DONE"
