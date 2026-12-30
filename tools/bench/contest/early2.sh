# early2.sh S CUT UM: as early.sh, but as soon as the levels are through (before the second look at the scan and the marks): the geometry alone, cut at CUT, tar in /root/spot/tars; may lie some voxels off the final surface, for fetching the scan only
S=$1; W=$2; UM=$3; cd /root/$S; . /root/env.sh; [ -n "$NOW" ] || until grep "^== " logs/layall.log | sed '1,/ units,/d' | grep -A1 " levels," | grep -q " fetch,"; do sleep 3; done; E=/root/spot/new/early/$S; rm -rf "/root/spot/new/early/${S:?}"; mkdir -p $E /root/spot/tars; date -u +%T
python3 - $S $W $UM $E <<'P'
import numpy as np, json, sys; S, W, um, E = sys.argv[1:]; W = int(W); t = open(f"/root/{S}/lay/s.txt").read().split(); h, w = int(t[0]), int(t[1]); a = np.memmap(f"/root/{S}/lay/s.xyz.f4", "f4", "r", shape=(h, w, 3)); 
if W == 0:   # auto: from where the bridged ground is more than the followed one for good, and 4,000 columns more
    g = np.memmap(f"/root/{S}/lay/s.g.u8", "u1", "r", shape=(h, w)); n = [(x, int((g[::4, x:x + 4000:4] >= 2).sum()), int((g[::4, x:x + 4000:4] == 1).sum())) for x in range(0, w, 4000)]; k = [x for x, f, b in n if f >= b and f > 0]; W = k[-1] + 8000; print("cut at", W, n[-12:])
W = min(W, w); o = np.memmap(E + "/s.xyz.f4", "f4", "w+", shape=(h, W, 3))
for i in range(0, h, 64): o[i:i + 64] = a[i:i + 64, :W]
o.flush(); open(E + "/s.txt", "w").write(f"{h} {W} {' '.join(t[2:])}\n")
u = json.load(open(f"/root/pkg/{S}.json"))["url"].rstrip("/"); a, b = u.split("/volumes/"); s = a.split("/")[-1]; v = b.split("-fast-q1")[0].split(".zarr")[0]; json.dump(dict(scan=f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{s}/volumes/{v}.zarr/{b.split('/')[-1]}", um=float(um)), open(E + "/strip.json", "w")); print(h, W, open(E + "/strip.json").read())
P
nice python3 max/tools/bench/p3/mappack.py pack $E/s $E/unroll.map 16 && rm $E/s.xyz.f4 && cp umb0.txt $E/s.centre.txt && (cd $E; sha256sum $(ls | grep -v sums.txt) > sums.txt; ls -la | cut -c24-); tar --owner=0 --group=0 --numeric-owner -C /root/spot/new/early -cf /root/spot/tars/$S-early.tar $S && echo "$(date -u +%T) EARLY PACKED"
