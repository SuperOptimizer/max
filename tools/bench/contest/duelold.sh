# duelold.sh S UM: the strip laid anew (/root/S/lay/s) against the published one (/root/S/old/m, oldmap.sh) by the fibres, place by place (duelboth.sh): how much ground the new one makes better and worse, at most. Before geocheck's marks both ways
S=$1; UM=$2; cd /root/$S || exit 1; . /root/env.sh; mkdir -p duel; P="nice python3 -W ignore"
[ -e duel/old.txt ] || $P - $S <<'Y'
import sys, numpy as np
D = "/root/" + sys.argv[1]; h, w = map(int, open(D + "/old/m.txt").read().split()[:2]); L = lambda e: np.load(f"{D}/old/m.{e}.npy", mmap_mode="r"); x = np.memmap(D + "/duel/old.xyz.f4", "<f4", "w+", shape=(h, w, 3))
for r in range(0, h, 64): x[r:r + 64] = L("xyz")[r:r + 64]
x.flush(); [np.asarray(L(e)).astype("u1").tofile(f"{D}/duel/old.{e}.u8") for e in ("g", "ct")]; open(D + "/duel/old.txt", "w").write(open(D + "/old/m.txt").read())
Y
for e in txt xyz.f4 ct.u8 -steps0.npz -slant.npz; do case $e in -*) ln -sfn $PWD/lay/s$e duel/new$e;; *) ln -sfn $PWD/lay/s.$e duel/new.$e;; esac; done; G=/root/geo/$S/g0.u8; [ -e $G ] || G=$PWD/lay/s.g0.u8; ln -sfn $G duel/new.g.u8; ln -sfn $PWD/lay/fibstep.txt duel/fibstep.txt
[ -e duel/old-slant.npz ] || $P max/tools/bench/p3/fibreslant.py duel/old ${NP:-20} | tail -1; bash /root/pkg/duelboth.sh $PWD/duel/new $PWD/duel/old $UM
