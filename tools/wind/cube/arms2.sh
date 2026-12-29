# arms2.sh (arms.sh with the program, the rate and the optimiser from outside: CUBE, LR, OPT): what lets a net from random weights count? All on v/fine-old.lst (v3's labels alone), 9.6 um alone, windows of 192^3, batch 2, seed 1: the same windows in the same order. R's schedule (a cosine from 2e-4 over 160,000 steps), stopped at 40,000 (80,000 windows)
#   Z0 the small net as it is; Z1 with --phase 1; Z2 four times as large (--w 64); W: the small net, --sheets alone (same sheet or not, by v3's labels)
# A net's figure: the mean of its saves at 30,000, 35,000 and 40,000
cd /root/spot/job; J=$PWD; . dn/env.sh; export NWC_TUNE=0 NWC_SEARCH=0 NWC_MCC=$J/mcc/mcc NWC_CACHE=$J/cache OPENBLAS_NUM_THREADS=1; unset NWC_PREC_SET; K=/root/spot/keep; C=${CUBE:-/root/build/c24/out/cube-muon}; mkdir -p early $K/nets
arm() { local n=$1 end=$2 k last= P r; shift 2; mkdir -p run/$n; for try in 1 2 3 4; do
  $C train ${LIST:-v/fine-old.lst} run/$n --w ${WI:-32} --bridge 1 --lr ${LR:-2e-4} ${OPT:-} --batch 2 --steps ${ST:-160000} --side 192 --warmup 500 --workers ${WK:-4} --ahead 8 --seed 1 --save ${SAVE:-2500} --keep 1 --eps 1e-15 --scale .85,1.2 --perm 2 --real 1 --forbidden $J/v/max/data/forbidden.tsv --val-n 0 "$@" >> run/$n/log 2>&1 & P=$!; r=
  while kill -0 $P 2> /dev/null; do sleep 5; k=$(ls run/$n | grep "^net-[0-9]*\.nwc$" | tail -1 | tr -dc 0-9); [ -n "$k" ] && [ "$k" != "$last" ] || continue
    sleep 4; mkdir -p early/$n-$k; cp run/$n/net.txt early/$n-$k/; ln -f run/$n/net-$k.nwc early/$n-$k/net.nwc; ln -f run/$n/net-$k.nwc $K/nets/$n-$k.nwc; last=$k; [ $((10#$k)) -lt $end ] || { sleep 5; kill $P; r=0; break; }; done
  wait $P; c=$?; [ -n "$r" ] || r=$c; [ $r != 0 ] || break; echo "$n fell, code $r: $(tail -n 1 run/$n/log | cut -c1-200)"; sleep 20; done; echo "$(date -u +%T) $n: code $r at $last"; }
"$@"
