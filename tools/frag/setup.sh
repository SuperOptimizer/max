set -e
cd /root; apt-get update -qq; apt-get install -y -qq --no-install-recommends libblosc-dev libzstd-dev liblz4-dev zlib1g-dev zstd make >/dev/null
mkdir -p mcc data ext/lib ext/include && zstd -dqc mcc-install.tzst | tar -C mcc -xf -; tar xzf nwc.tgz; tar xzf max.tgz
A=/usr/lib/x86_64-linux-gnu; for l in blosc zstd lz4 z snappy; do [ -e $A/lib$l.a ] && ln -sf $A/lib$l.a ext/lib/ || true; done
for h in blosc.h blosc-export.h zstd.h zstd_errors.h zdict.h lz4.h lz4hc.h lz4frame.h zlib.h; do [ -e /usr/include/$h ] && ln -sf /usr/include/$h ext/include/; done; cp /usr/include/x86_64-linux-gnu/zconf.h ext/include/ 2>/dev/null || cp /usr/include/zconf.h ext/include/
(pip install -q numpy scipy pillow huggingface_hub; pip install -q torch --index-url https://download.pytorch.org/whl/cpu) > pip.log 2>&1 &
(cd nwc; make MB= MCC=/root/mcc/mcc EXT=/root/ext -j16 > /root/make.log 2>&1 || true); ls nwc/build/libnwc.a
W="mcc/mcc -static -std=c23 -O2 -march=native -ffast-math -fno-finite-math-only -D_GNU_SOURCE -Inwc/include -Inwc/src -isystem ext/include"; E="nwc/build/libnwc.a -Lmcc/cuda/lib64 -lcudart -lm -lpthread"
mcc/mcc -O2 -c -o zst.o zst.c
for p in wsm uw; do [ $p = uw ] && S=$(ls max/tools/uw/*.c) || S=max/src/wsm.c
  $W -o $p $S $E 2>&1 | grep -o 'symbol: [A-Za-z0-9_]*' | cut -d' ' -f2 | sort -u > und-$p || true
  { echo '#include <stdlib.h>'; grep -v "ZSTD_\(compress\|compress2\|compressBound\|decompress\|getFrameContentSize\|createCCtx\|freeCCtx\|CCtx_setParameter\|isError\|getErrorName\)$" und-$p | while read s; do echo "void $s(void) { abort(); }"; done; } > stub-$p.c
  mcc/mcc -O1 -c -o stub-$p.o stub-$p.c; $W -o $p $S stub-$p.o zst.o $E 2>&1 | tail -5; done
wait; tail -2 pip.log; ls -la wsm uw; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h /root | tail -1; echo SETUP
