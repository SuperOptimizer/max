# mknew.sh: today's max main built against today's nwc main, beside what runs: /root/max-new, /root/bin-new; and 0358's working copy of it, adapted, in /root/newroot/0358/max
cd /root; . /root/env.sh; rm -rf -- /root/max-new; cp -r max max-new; tar xzf maxnew.tgz -C max-new; rm -f -- max-new/out/wsm max-new/out/uw
MCCDIR=/root/mcc NWC=/root/nwc-main sh max-new/build.sh wsm uw > max-new.log 2>&1 || { tail -3 max-new.log; echo "BUILD FAILED"; exit 1; }
mkdir -p bin-new; cp max-new/out/wsm max-new/out/uw bin-new/; cp max-new/out/uw bin-new/uwk
M=mcc; L="-Inwc-main/include -I$M/cuda/include -isystem $M/linux-x64/ext/include"; E="nwc-main/build/libnwc.a -L$M/cuda/lib64 -L$M/linux-x64/ext/lib -lcudart -lblosc -lzstd -llz4 -lz -lm -lpthread"
$M/mcc -std=c23 -O2 -march=native -D_GNU_SOURCE $L -o bin-new/vcbox max-new/tools/bench/p3/vcbox.c $E || { echo "BUILD FAILED"; exit 1; }
rm -rf -- /root/newroot; mkdir -p newroot; ln -s /root/pkg newroot/pkg; ln -s /root/max-new newroot/max; ROOT=/root/newroot python3 pkg/adapt.py 0358 && ls -la bin-new && echo "NEW READY"
