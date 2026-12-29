# pairs.sh: the first stage's pairs also on the held-back boxes and the judge at 2.4 um; the centre arm begins as soon as the last pair is trained, not after Z2 has been read once more
cd /root/spot/job; (until grep -q ": code" v/st/VZ040000.log && grep -q ": code" v/st/VW040000.log; do sleep 5; done; : > v/arms.done) &
bash v/q/read.sh VZ010000-010000 VW010000-010000 VZ020000-010000 VW020000-010000 > v/st/j24-pairs1.log 2>&1
until [ -s tb/VW040000-010000-unseen/t0000045.bin ] && [ -s tb/VZ040000-010000-unseen/t0000045.bin ]; do sleep 10; done; sleep 5
bash v/q/read.sh VZ040000-010000 VW040000-010000 > v/st/j24-pairs2.log 2>&1
{ for k in 005000 010000 020000 040000; do python3 -W ignore v/bins/arms.py Z$k=VZ$k-010000 W$k=VW$k-010000; python3 -W ignore v/bins/m3.py J24 Z$k=VZ$k-010000 W$k=VW$k-010000; done
  python3 -W ignore v/bins/arms.py Z40+10=VZ040000-010000 F95k=F-047500 R320k=R160 Z80k=Z0-040000; python3 -W ignore v/bins/tight.py J24 Z40+10=VZ040000-010000 F95k=F-047500 R320k=R160 Z80k=Z0-040000; } > v/st/pairs.txt 2>&1; echo "$(date -u +%T) read" >> v/st/pairs.txt
