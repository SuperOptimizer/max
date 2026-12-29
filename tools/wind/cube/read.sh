# read.sh NAME ..: saves of early/ read with the scans' own 2.4 um views: the 34 held-back boxes (dn/heldd.py; WITH=others to stand beside) and the 2.4 um judge (J24). A net that is told the middle gets the lines
cd /root/spot/job; J=$PWD; . dn/env.sh; export NWC_TUNE=0 NWC_SEARCH=0 NWC_MCC=$J/mcc/mcc NWC_CACHE=$J/cache OPENBLAS_NUM_THREADS=1; unset NWC_PREC_SET; C=/root/build/c25/out/cube; R="--real 1 --forbidden $J/v/max/data/forbidden.tsv --threads ${TH:-6}"
[ -s held.lst ] || cp dn/held.lst held.lst; [ -e v/held-views.done ] || { python3 v/fine96.py dn/held.lst fine 6 20 | tail -1; : > v/held-views.done; }; cat v/centre.txt $([ ! -s J24/centre.txt ] || echo J24/centre.txt) > v/centre-all.txt
W=""; for n in "$@"; do
  O=""; ! grep -q "^centre 1" early/$n/net.txt || O="--centre $J/v/centre-all.txt"
  V="--fine $J/fine"; export FINE=1; grep -q "^fine 1" early/$n/net.txt || { V=""; FINE=0; }   # (a net of the 9.6 um picture alone has no use for the view)
  [ -s lost1/real-$n/t0000039.bin ] || { mkdir -p lost1/real-$n; $C middle early/$n/net.nwc dn/held.lst lost1/real-$n $V $O $R 2>&1 | tail -1 | cut -c1-200; }
  [ ! -s J24/v3.npy ] || [ -s J24/$n.npy ] || python3 fib24/read24.py read J24 $C early/$n/net.nwc $n $O $R 2>&1 | tail -1 | cut -c1-200; W="$W $n"; done
python3 -W ignore dn/heldd.py lost1 ${WITH:-} $W | sed -n "/== dense: /,/== dense, /p" | cut -c1-260; L=""; for n in ${WITH:-} $W; do [ ! -s J24/$n.npy ] || L="$L $n"; done; [ -z "$L" ] || python3 fib24/read24.py say J24 $L
