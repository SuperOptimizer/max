#!/bin/bash
# go.sh (on the rented machine, in /root): toolchain, nwc, weights, then layers, the 2D nets, stos, the canonical net. Each step skips what is done.
set -e; cd /root; mkdir -p cache out w/stos
apt-get install -y -qq zstd python3-numpy python3-scipy python3-pip git curl > apt.log 2>&1
python3 -c 'import torch' 2>/dev/null || pip install -q --break-system-packages torch --index-url https://download.pytorch.org/whl/cu128 > pip.log 2>&1 &
[ -d mcc ] || tar --zstd -xf mcc-linux.tzst
[ -d nwc ] || { git init -q nwc; git -C nwc fetch -q ../nwc.bundle HEAD; git -C nwc checkout -q FETCH_HEAD; }
(cd nwc && /root/mcc/mcc make -j16 MCC=/root/mcc/mcc && /root/mcc/mcc make -j16 MCC=/root/mcc/mcc examples) > nwc.log 2>&1 || true
H=https://huggingface.co; g() { [ -s "$2" ] || { curl -sfL --retry 5 -o "$2.p" "$1" && mv "$2.p" "$2"; }; }
g $H/domenicor046/reader-v3/resolve/main/reader-v3.pth w/v3.pth; g $H/domenicor046/reader-v4/resolve/main/reader-v4.pth w/v4.pth
g $H/evilaliv3/rectina/resolve/main/m6/ckpt_020000.pth w/m6.pth; g $H/evilaliv3/rectina/resolve/main/m5/ckpt_040000.pth w/m5.pth
g https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt/releases/download/studio-softloss-20261023/studio-softloss-20261023-ema.safetensors w/studio.safetensors
g $H/scrollprize/ink_canonical_2um/resolve/main/r152_3ddec_v2_l5_epoch13.ckpt w/canonical.ckpt; g $H/scrollprize/stos/resolve/main/stos-25.57m-linear-fs4.pt w/stos/stos-25.57m-linear-fs4.pt
sha256sum w/*.* w/stos/*.pt | tee w/sums; cp model.py w/stos/; wait
export NWC_MCC=/root/mcc/mcc NWC_CACHE=/root/cache NWC_TUNE=0 NWC_SEARCH=0 NWC_BACKEND=gpu
python3 render.py places out; echo LAYERS
python3 nets.py places out v3=ink_9um@reader-v3:w/v3.pth v4=ink_9um@reader-v4:w/v4.pth m6=ink_9um@rectina-m4:w/m6.pth studio=studio@softloss-20261023:w/studio.safetensors; echo NETS
python3 stosrun.py places out w/stos --near 100; echo STOS
python3 render.py places out --fine; python3 nets.py places out canonical=canonical_2um@r152-3ddec-v2-l5-epoch13:w/canonical.ckpt; echo CANONICAL
