#!/bin/bash
# arm7.sh NAME LABELS LOSS [REFS ..]: one more short arm on the first part's windows, order and turns, from the same start, while run7.sh waits at its HOLD: LABELS dense|old, LOSS solid|old. Read like the others (look7.sh, all places); then why the dense arm fell can be told
cd /root; export LAST=1798554001 CORES=$(nproc); sed -e '/^part pk pk/,$d' -e 's#/root/maxx/out/first24#/root/maxq/out/first24#' /root/run7.sh > /root/arm/pub/f7.sh; . /root/arm/pub/f7.sh; . /root/env.sh; n=$1 lab=$2 loss=$3; shift 3; S0=$K/best/$START.nwc; c=$(wc -l < $P/fed-0.n 2> /dev/null || echo 3433)
[ -e $P/HOLD ] || { say "ARM7 $n: run7.sh is not waiting"; exit 1; }; [ -s $K/saves/$n.nwc ] || { L=$P/pass/part-00.lst; [ $lab = old ] && L=$P/control.lst; O="--place 1"; [ $lab = dense ] && O="--level .276,.760 --place 1"; [ $loss = solid ] && O="--solid $(cat $P/solid) --level .276,.760 --place .5"
  [ -s $P/fed-$n ] || cp $P/fed-0 $P/fed-$n; mkdir -p $R/$n/run; keep $R/$n & q=$!; train $R/$n/run $L $P/fed-$n 0 $c $S0 "$(lists 2)" $O || { kill $q; say "ARM7 $n: not trained"; exit 1; }
  sleep 8; kill $q; mean $R/$n $c $K/saves/$n.t && mv $K/saves/$n.t $K/saves/$n.nwc || exit 1; say "ARM7 $n ($lab labels, $loss loss) trained, $c windows: loss by eighths $(losses $R/$n/run 0 $c)"; rm -rf $R/$n; }
look $n $K/saves/$n.nwc 1 "$@"; say "ARM7 $n done"
