# flatlaid.sh S UM: the strip as laid (cut, marked, not moved onto the written face) with its flat sheet made true: /root/Sv1, spot/tars/f/Sv1.map, only to fall back on when the mover cannot be through in time. After the mover's kit
S=$1; UM=$2; cd /root; . /root/env.sh; t() { echo "$(date -u +%T) ${S}v1 $*"; }; until grep -q "MVKIT DONE" logs/mvkit-$S.log 2> /dev/null; do sleep 4; done; M=/root/moved/${S}v1; mkdir -p $M; [ -e $M/PASSED ] || python3 - $S $M <<'P' || exit 1
import sys, os, json, numpy as np; S, M = sys.argv[1:]; L = f"/root/{S}/lay/"; h, w = map(int, open(L + "s.txt").read().split()[:2])
for e in ("xyz.f4", "g.u8", "ct.u8", "rim.u8", "air.u8", "txt", "air.json"): q = f"{M}/s.{e}"; os.path.lexists(q) and os.remove(q); os.symlink(L + "s." + e, q)
np.zeros((h, w), "u1").tofile(M + "/s.moved.u8"); np.zeros((h, w), "u1").tofile(M + "/s.state.u8"); open(M + "/PASSED", "w").close(); print(h, w)
P
D=/root/${S}v1; mkdir -p $D/lay $D/m $D/logs spot/tars/f; export UM NT=$(( $(nproc) * 3 / 4 )); P="nice python3 -W ignore"; cd $D; ln -sfn /root/$S/max max; ln -sfn /root/$S/pkg pkg; ln -sfn /root/$S/bin bin; cp /root/$S/umb0.txt umb0.txt; cp /root/$S/slabs.txt slabs.txt
$P /root/pkg/finish.py gather $S $M $D || { t "GATHER FAILED"; exit 1; }; $P /root/pkg/trueflat.py lay m/s m/s > logs/flat.log 2>&1 || { t "FLAT FAILED"; exit 1; }; $P /root/pkg/trueflat.py put m/s m/s lay/n $(cat m/layers) >> logs/flat.log 2>&1 && $P /root/pkg/finish.py raw $D || { t "PUT FAILED"; exit 1; }; t "on the true sheet: $(cat lay/s.txt)"
$P max/tools/bench/p3/mappack.py pack lay/s /root/spot/tars/f/.${S}v1.map 24 && mv /root/spot/tars/f/.${S}v1.map /root/spot/tars/f/${S}v1.map && cp umb0.txt /root/spot/tars/f/${S}v1-umb.txt && t "FLAT MAP AS LAID MADE" || t "PACK FAILED"
