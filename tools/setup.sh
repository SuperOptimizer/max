#!/bin/sh
# setup.sh (on the ink machine, Ubuntu 24.04, in /root: mcc-linux.tzst, nwc.bundle and max/ there): packages, our toolchain, nwc, max
set -e
cd /root; mkdir -p cache runs
apt-get install -y -qq zstd python3-numpy python3-pil procps git > apt.log 2>&1
[ -d mcc ] || tar --zstd -xf mcc-linux.tzst
[ -d nwc ] || { git init -q nwc; git -C nwc fetch -q ../nwc.bundle HEAD; git -C nwc checkout -q FETCH_HEAD; }
(cd nwc && MCC=/root/mcc/mcc && /root/mcc/microbuild -s 2>/dev/null || /root/mcc/mcc make -j32 MCC=/root/mcc/mcc) > nwc.log 2>&1
sh max/build.sh
# bf16 (fp8 until 2026-12-24): docs/ink-train.md, "Number formats". NWC_STORE_BF16 stays unset in training: it failed WSM's loss-curve test
echo 'export NWC_MCC=/root/mcc/mcc NWC_CACHE=/root/cache NWC_TUNE=0 NWC_SEARCH=0 NWC_ACT=bf16' > env.sh
