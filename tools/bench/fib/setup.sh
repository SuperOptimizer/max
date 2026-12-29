#!/bin/bash
# setup.sh: a bare Ubuntu 24.04 machine made ready: our net (built here), the public tracer in an environment of its own, the public weights
set -e; exec > >(tee -a /root/setup.log) 2>&1; export DEBIAN_FRONTEND=noninteractive; cd /root; J=$(nproc)
apt-get update -qq; apt-get install -y -qq --no-install-recommends python3-venv git make zstd curl ca-certificates > /dev/null
mkdir -p n/nwc tree && tar -C n --zstd -xf mcc-linux.tzst; M=$(dirname "$(find /root/n -maxdepth 4 -name mcc -type f | head -1)"); echo "compiler in $M"; tar -C n/nwc -xf nwc.tar; tar -C tree -xf tree.tar
(cd n/nwc && make -j"$J" MCC="$M/mcc" build/libnwc.a > /root/nwc.log 2>&1); (cd tree && MCCDIR=$M NWC=/root/n/nwc sh build.sh fibre box && cp tools/bench/p3/vcbox.c src/ && MCCDIR=$M NWC=/root/n/nwc sh build.sh vcbox); echo "NWC_MCC=$M/mcc" > env.sh
python3 -m venv v && v/bin/pip -q install --no-cache-dir numpy==2.2.6 scipy==1.15.3 numcodecs==0.15.1 pyarrow==18.1.0 zstandard==0.23.0
git clone -q https://github.com/Qualzz/AVF_SPLINE_GENERATOR avf && git -C avf checkout -q bee798f72751169065fe020d4ad02c52519c2d2b
python3 -m venv t && t/bin/pip -q install --no-cache-dir numpy==2.2.6 scipy==1.15.3 numba==0.61.2 llvmlite==0.44.0 filelock==3.18.0 && t/bin/pip -q install --no-cache-dir --no-deps ./avf
{ python3 --version; git -C avf rev-parse HEAD; t/bin/pip freeze; echo --; v/bin/pip freeze; } > versions.txt; cat versions.txt
[ -f loosen.py ] && { v/bin/python loosen.py avf/src loose10 10; v/bin/python loosen.py avf/src loose40 40; }
mkdir -p afv2; for f in plans.json checkpoint_final.pth; do curl -sSL --fail --retry 5 -o afv2/$f https://huggingface.co/Qualzz20/afv_fiber_9um_v2/resolve/main/$f; done
echo "b8519a4ce4044c93ed98af0c278628fdcdfdd8808275b3c8becd7211f38b7967  afv2/checkpoint_final.pth" | sha256sum -c; echo SETUP DONE
