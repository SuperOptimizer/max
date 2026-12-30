# seam4.sh S LO HI: the seam's end: slab 0's digest as read (J0) into J, what it shares with slab 1 counted anew with the signs both parts found (seamshare.py), then ready.py for the two blocks that are missing, then layseam.sh. "SEAM DONE"
S=$1; LO=$2; HI=$3; W=$S-whole-RESERVED; D=/root/$W; cd $D; . /root/env.sh; t() { echo "$(date -u +%T) $S $*"; }; P="nice python3 -W ignore"
cp J0/0.npz J/0.npz; $P /root/pkg/seamshare.py home J 0 J || { t "SEAM SHARE FAILED"; exit 1; }; touch J/signs.done
python3 /root/pkg/ready.py $D J $LO $HI 6 > logs/ready.log 2>&1; tail -n 1 logs/ready.log | grep -q "READY DONE" || { t "READY FAILED"; exit 1; }; grep -E "done|FAILED" logs/ready.log
for e in dphi lab.u8 pap g; do rm -f -- $D/home/0.$e.zst $D/home/1.$e.zst; done; t "SEAM DONE"
