#!/bin/bash
# thin.sh BANK: writes a bank anew without the pieces that are never taught (BANK.no) and the outermost layers; X the program, PY a python with numpy
b=$1; X=${X:-out/flat2d}; n=$(od -An -tx1 -v $b.no 2>/dev/null | tr -s ' ' '\n' | grep -c 01); t=$(od -An -tx1 -v $b.no | tr -s ' ' '\n' | grep -c "0[01]")
[ -e $b.thin ] && exit; case $b in */bank/*) ;; *) [ "$n" -gt 0 ] || exit;; esac
if [ "$n" = "$t" ]; then rm $b.vc $b.mz $b.idx $b.tsv $b.no; rm -f $b.sq; echo "$b all $n pieces gone"; exit; fi
set -o pipefail; $X raw $b | $X pack $b.new 640 640 > /dev/null || { echo "$b FAILED"; rm -f $b.new.vc $b.new.mz $b.new.idx; exit 1; }
${PY:-python3} - $b <<P || { echo "$b FAILED"; exit 1; }
import sys,numpy as np
b=sys.argv[1]; k=open(b+".no","rb").read(); L=open(b+".tsv").read().splitlines(); assert len(L)-1==len(k); O=[L[0]]+[l for l,i in zip(L[1:],k) if not i]; assert np.fromfile(b+".new.idx","<i8")[3]==len(O)-1; open(b+".new.tsv","w").write("\n".join(O)+"\n")
P
a=$(stat -c %s $b.vc); for e in idx tsv vc mz; do mv $b.new.$e $b.$e; done; rm -f $b.no $b.sq; touch $b.thin; echo "$b $n of $t pieces gone, $((a >> 20)) -> $(($(stat -c %s $b.vc) >> 20)) MB"
