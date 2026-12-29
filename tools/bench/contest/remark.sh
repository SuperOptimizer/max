# remark.sh S UM [OLD MOVED]: a finished strip /root/S marked anew by lowgrade.py's DOUBT rule from the grades as they were before the marks; OLD: the laying's name, MOVED ground that the mover had taken down for its shape alone gets its place back (its grades from before: /root/geo/OLD or the kit /root/in/OLD)
S=$1; export UM=$2; OLD=$3; D=/root/$S; G=/root/geo/$S; cd $D; . /root/env.sh; P="nice python3 -W ignore"; [ -e lay/geo.done ] && [ -e $G/g0.u8 ] && [ -e $G/g.u8 ] || { echo "$S: no geocheck: REMARK FAILED"; exit 1; }
if [ -n "$OLD" ] && [ ! -e lay/s.pre.u8 ]; then python3 - $OLD $D <<'Y' || exit 1
import sys, os, subprocess, numpy as np
S, D = sys.argv[1:]; h, w = (int(v) for v in open(D + "/m/s.txt").read().split()[:2]); p = next(q for q in (f"/root/geo/{S}/g.u8", f"/root/in/{S}/geo-g.u8.zst") if os.path.exists(q)); a = np.fromfile(p, "u1") if p[-1] == "8" else np.frombuffer(subprocess.run(["zstd", "-dcq", p], stdout=subprocess.PIPE, check=True).stdout, "u1"); g = np.fromfile(D + "/m/s.g.u8", "u1"); assert a.size == g.size == h * w; np.where((g == 1) & (a >= 2), 2, 0).astype("u1").tofile(D + "/m/s.pre.u8")
Y
mkdir -p t; $P /root/pkg/trueflat.py put m/s m/s t/n pre > logs/put-pre.log 2>&1 || { tail -2 logs/put-pre.log; echo "REMARK FAILED"; exit 1; }; python3 - $D <<'Y' || exit 1
import sys, os, numpy as np
D = sys.argv[1]; a = np.load(D + "/t/n.pre.npy"); h, w = (int(v) for v in open(D + "/lay/s.txt").read().split()[:2]); assert a.shape == (h, w), (a.shape, h, w); a.tofile(D + "/lay/s.pre.u8")
Y
rm -r t; fi
cp $G/g.u8 lay/s.g.new && mv lay/s.g.new lay/s.g.u8; cp $G/g0.u8 lay/s.g0.new && mv lay/s.g0.new lay/s.g0.u8; DOUBT=1 $P /root/pkg/lowgrade.py lay/s $UM $G/impossible.u32 $G/marks/marks.json > lay/lowgrade.txt; cat lay/lowgrade.txt; $P /root/pkg/finish.py say $D | tee lay/finish.txt; echo "$S REMARK DONE"
