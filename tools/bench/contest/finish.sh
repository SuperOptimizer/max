# finish.sh S UM MOVED [V]: the last steps of a strip after the mover (tools/onface.py's folder MOVED: s.xyz.f4, .g .ct .rim .air .imp .moved .state): the fibres' word on the moved surface, the flat sheet made true (trueflat.py), every layer put on it, geocheck and its marks on the end result. In /root/S and /root/in/S (mvkit.sh's kit) lies what the laying left; the result is /root/SV (V: v2), like a laid strip. "FINISH DONE"
S=$1; UM=$2; MV=$3; V=${4:-v2}; D=/root/$S$V; cd /root; . /root/env.sh; export UM NT=${NT:-24}; P="nice python3 -W ignore"; t() { echo "$(date -u +%T) $S$V $*"; }
mkdir -p $D/lay $D/m $D/logs; cd $D; ln -sfn /root/max max; ln -sfn /root/pkg pkg; ln -sfn /root/bin bin; ls /root/pkg/$S.json > /dev/null && cp /root/pkg/$S.json /root/pkg/$S$V.json
for f in umb0.txt slabs.txt; do [ -e $f ] || cp /root/$S/$f $f 2>/dev/null; done; [ -e umb0.txt ] || cp /root/in/$S/s.centre.txt umb0.txt; [ -e slabs.txt ] || cp /root/in/$S/slabs.txt slabs.txt
[ -e m/ready ] || { $P /root/pkg/finish.py gather $S $MV $D && touch m/ready || { t "GATHER FAILED"; exit 1; }; }
SL=/root/$S/lay/sl.npz; [ -e $SL ] || SL=/root/in/$S/sl.npz
fib() { [ -e m/fibstep.txt ] || [ ! -e $SL ] || { $P max/tools/bench/p3/fibreslant.py m/s ${NP:-20} | tail -1; NP=${NP:-20} $P max/tools/bench/p3/fibstep.py m/s $SL > m/fibstep.part 2>&1 && mv m/fibstep.part m/fibstep.txt
 for at in 0,12,24,36 0,6,12,18,24,30,36,42; do grep -q "^trusted:" m/fibstep.txt || { AT=$at NP=${NP:-20} $P max/tools/bench/p3/fibstep.py m/s $SL > m/fibstep.part 2>&1 && mv m/fibstep.part m/fibstep.txt; }; done; }   # a small strip has too few steps on one lattice for a figure on trusted ground
}; fib > m/fib.log 2>&1 & FIB=$!   # beside the flat sheet, which does not ask for it: ten minutes on a strip of 450 million points
[ -e m/s.flat.npz ] || $P /root/pkg/trueflat.py lay m/s m/s > logs/flat.log 2>&1 || { t "FLAT FAILED"; exit 1; }; tail -n 2 logs/flat.log
[ -e lay/s.g0.u8 ] || { $P /root/pkg/trueflat.py put m/s m/s lay/n $(cat m/layers) >> logs/flat.log 2>&1 && $P /root/pkg/finish.py raw $D || { t "PUT FAILED"; exit 1; }; }; tail -n 1 logs/flat.log; t "on the true sheet: $(cat lay/s.txt)"
wait $FIB; cat m/fib.log; t "fibres read"; grep -E "^(trusted|most likely|bridged|trusted, up)" m/fibstep.txt | cut -c1-130
$P /root/pkg/finish.py tables $S $D || { t "TABLES FAILED"; exit 1; }; $P max/tools/bench/p3/levelsteps.py lay/s umb0.txt lay/levelsteps.tsv > lay/levelsteps.txt 2>&1
DOUBT=1 bash /root/pkg/geomark.sh $S$V $UM || exit 1; $P /root/pkg/finish.py say $D | tee lay/finish.txt; t "FINISH DONE"
