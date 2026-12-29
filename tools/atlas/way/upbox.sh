#!/bin/sh
# upbox.sh ALIAS HOST PORT: gets a verified rented machine ready for remote.py: a folder of our own (/root/a80a) with three programs and a Python environment. No login, no key and no name of ours goes there
set -e; A=${1:?}; H=${2:?}; P=${3:?}; T=~/max-wt/atlas/tools/atlas; O="-i $HOME/.ssh/id_ed25519 -o BatchMode=yes -o StrictHostKeyChecking=yes -o HostKeyAlias=$A -o UserKnownHostsFile=$HOME/win/spot/known-$A -o ConnectTimeout=20"
ssh -p $P $O root@$H 'mkdir -p /root/a80a; [ -x /root/a80a/v/bin/python ] || { python3 -m venv /root/a80a/v 2>/dev/null || { apt-get -qq update && apt-get -qq install -y python3-venv; python3 -m venv /root/a80a/v; } >/root/a80a/apt.log 2>&1; }; /root/a80a/v/bin/pip -q install numpy pyarrow zstandard numcodecs paramiko 2>&1 | tail -1; mkdir -p /root/a80a/t /root/a80a/t2' 2>/dev/null
cp $T/pub.py $T/storepub.py $T/way/cuttop.py ~/inkgen/atlas/strips/tmp-up/ 2>/dev/null || { mkdir -p ~/inkgen/atlas/strips/tmp-up; cp $T/pub.py $T/storepub.py $T/way/cuttop.py ~/inkgen/atlas/strips/tmp-up/; }
! grep -il "$(basename ~)" ~/inkgen/atlas/strips/tmp-up/*.py || { echo "a name of ours in it"; exit 1; }
scp -q -P $P $O ~/inkgen/atlas/strips/tmp-up/*.py root@$H:/root/a80a/ 2>/dev/null; ssh -p $P $O root@$H '/root/a80a/v/bin/python -c "import numpy,pyarrow,zstandard,numcodecs,paramiko; print(\"READY\")"' 2>/dev/null
