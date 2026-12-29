# mkday.sh TAG BOX.u8 SCROLL ..: the day's programs beside what runs: nwc main (public) and /root/max-TAG.tgz (git archive of max main) built into /root/bin-TAG, 54 tiles of BOX read by the build in use (OLD, default bin-211) and by the new one in turns and compared, then /root/newrootSCROLL for scroll2.sh
cd /root; . /root/env.sh; T=$1; B=$2; shift 2; OLD=${OLD:-bin-211}; M=mcc
[ -d nwc-$T ] || git clone -q https://github.com/SuperOptimizer/nwc nwc-$T; git -C nwc-$T log -1 --format="nwc %h"
(cd nwc-$T && nice /root/mcc/mcc make -j24 MCC=/root/mcc/mcc all) > nwc-$T.log 2>&1 || { tail -3 nwc-$T.log; echo "BUILD FAILED"; exit 1; }
[ -d max-$T ] || { mkdir max-$T; tar xzf max-$T.tgz -C max-$T; }; MCCDIR=/root/mcc NWC=/root/nwc-$T nice sh max-$T/build.sh wsm uw > max-$T.log 2>&1 || { tail -3 max-$T.log; echo "BUILD FAILED"; exit 1; }
mkdir -p bin-$T; cp max-$T/out/wsm max-$T/out/uw bin-$T/; cp max-$T/out/uw bin-$T/uwk
$M/mcc -std=c23 -O2 -march=native -D_GNU_SOURCE -Inwc-$T/include -I$M/cuda/include -isystem $M/linux-x64/ext/include -o bin-$T/vcbox max-$T/tools/bench/p3/vcbox.c nwc-$T/build/libnwc.a -L$M/cuda/lib64 -L$M/linux-x64/ext/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread || { echo "BUILD FAILED"; exit 1; }
O=ab-$T; mkdir -p $O; for r in 0 1 2; do for b in $OLD bin-$T; do rm -rf -- "$O/$b"; $b/wsm tiles w.pt.zst $B 384 768 768 $O/$b --overlap 38 --batch 8 > $O/$b.$r.log 2>&1 || { echo "$b rc not 0: $(tail -1 $O/$b.$r.log | cut -c1-200)"; exit 1; }; echo "$b round $r: $(grep "^wsm tiles:" $O/$b.$r.log | tail -1)"; done; done
python3 max-$T/tools/wsmtilecmp.py $O/$OLD $O/bin-$T | tail -1
for S in "$@"; do mkdir -p newroot$S; ln -sfn /root/pkg newroot$S/pkg; ln -sfn /root/max-$T newroot$S/max; ln -sfn /root/bin-$T newroot$S/bin; ln -sfn /root/bin-$T bin-$S; for a in w.pt.zst wsm-dec8.set cut1e-9.npz tozarr.py; do ln -sfn /root/$a newroot$S/$a; done; done; echo "DAY $T READY"
