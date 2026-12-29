#!/bin/bash
# setup24.sh: paths as on the machine before this one
set -e; J=/root/spot/job; cd $J; export DEBIAN_FRONTEND=noninteractive
python3 -c "import numpy, scipy" 2> /dev/null || { apt-get update -qq > apt.log 2>&1; apt-get install -y -qq --no-install-recommends python3-numpy python3-scipy >> apt.log 2>&1; }
for d in v3 v3dl build; do [ -e /root/$d ] || ln -s $J/r/$d /root/$d; done; mkdir -p early run lost1 fine v/q v/fresh dn/st J
chmod +x mcc/mcc r/v3/root/bin-27/* r/build/s2/out/* r/build/fine/out/* v/max/out/vcbox; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -h . | tail -1
