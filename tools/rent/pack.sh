#!/bin/sh
# pack.sh NAME: on any Linux machine, the ready-made package a rented card starts from, /root/pack/NAME.tar.zst, to be unpacked at "/" ("unpack": "/" in a job's files). Built once for every
# processor since 2013 (x86-64-v3), so that no rented machine builds anything. Before it: our compiler in /root/mcc.tgz, max's tree in $TREE (/root/atlas).
# NREV, PATCH: nwc's commit and a patch on it; EX: nwc's examples wanted; PROGS: max's programs; PIP: Python's libraries; MORE: other files or folders under / to go along (kernel cache, weights)
set -e; N=$1; T=${TREE:-/root/atlas}; J=$(nproc); export ARCH=x86-64-v3 DEBIAN_FRONTEND=noninteractive; mkdir -p /root/n /root/pack "$T/n"; t0=$(date +%s)
command -v git > /dev/null && command -v make > /dev/null && [ -d /usr/lib/python3/dist-packages/pip ] || { apt-get update -qq; apt-get install -y -qq --no-install-recommends python3-venv python3-pip git make zstd ca-certificates > /dev/null 2>&1; }
[ -x /root/n/mcc/mcc ] || tar -C /root/n -xzf /root/mcc.tgz; M=/root/n/mcc
([ "$(cat /root/v/.pip 2> /dev/null)" = "$PIP" ] && exit; rm -rf /root/v; python3 -m venv /root/v; /root/v/bin/pip -q install --no-cache-dir $PIP; find /root/v -name __pycache__ -prune -exec rm -rf {} +; find /root/v -name tests -prune -exec rm -rf {} +; rm -rf /root/v/lib/python3*/site-packages/pip; echo "$PIP" > /root/v/.pip) &
W=$T/n/nwi; [ -d "$W" ] || { git clone -q https://github.com/SuperOptimizer/nwc "$W"; cd "$W"; git checkout -q "$NREV"; [ -z "$PATCH" ] || git apply "$PATCH"; sed -i "s/-march=native/-march=$ARCH/" Makefile BUILD; }
cd "$W"; make -j"$J" MCC=$M/mcc build/libnwc.a > /root/pack/nwc.log 2>&1; for e in $EX; do make -j"$J" MCC=$M/mcc "build/examples/$e" >> /root/pack/nwc.log 2>&1; done
cd "$T"; MCCDIR=$M NWC=$W sh build.sh $PROGS; wait
grep -rq "march=native" "$W/Makefile" && { echo "still built for this machine only"; exit 1; }
F="root/v root/n/mcc ${T#/}/tools ${T#/}/out $(for e in $EX; do echo "${W#/}/build/examples/$e"; done) $MORE"
tar -C / --exclude=__pycache__ --exclude=CLAUDE.md --exclude=.git --owner=0 --group=0 --numeric-owner -cf - $F | zstd -q -T0 -15 -f -o "/root/pack/$N.tar.zst"
python3 "$(dirname "$0")/names.py" /dev/null "/root/pack/$N.tar.zst" || { rm "/root/pack/$N.tar.zst"; exit 1; }   # (homes, mails, keys; our own words are looked for at home, spot.py look: they are not brought to a stranger's machine)
sha256sum "/root/pack/$N.tar.zst"; stat -c %s "/root/pack/$N.tar.zst"; echo "$(($(date +%s) - t0)) s"
