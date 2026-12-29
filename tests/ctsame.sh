#!/bin/bash
# ctsame.sh OLD.tsv NEW.tsv OUT: (on the ink machine) two lists that differ in the scan copies alone: for every item whose CT path changed, 200 dry crops of each, same seed: the same places, the same labels but where one copy is 0 (the trainer takes no label there), the scan there to the same share, and the
# first 16 crops' scans alike (a shifted grid or a missing chunk would show). Ends with FAILED or SAME
. /root/env.sh; cd /root/max; export MCUDA_BACKEND=cpu; O=$1 N=$2 D=$3; mkdir -p $D; bad=0
[ "$(cut -f1,3- $O | md5sum)" = "$(cut -f1,3- $N | md5sum)" ] || { echo "the lists differ in more than the scans"; echo FAILED; exit 1; }
for i in $(diff <(cut -f1,2 $O) <(cut -f1,2 $N) | sed -n 's/^> \([^\t]*\)\t.*/\1/p'); do for k in o n; do L=$O; [ $k = n ] && L=$N; mkdir -p $D/$i-$k; grep "^$i	" $L > $D/$i-$k.tsv; nice -n 15 timeout 900 out/train $D/$i-$k.tsv $D/$i-$k --p 192 --steps 100000 --cache 4 --workers 2 --seed 2 --skip 300000 --dry 200 > $D/$i-$k.log 2>&1 & done; wait
nice -n 15 python3 - $i $D <<'P' || bad=1
import sys, numpy as np
i, d = sys.argv[1:]; T = [[l.rstrip().split("\t") for l in open(f"{d}/{i}-{k}/dry.tsv")] for k in "on"]; assert len(T[0]) == len(T[1]) == 200; same = all(a[:5] == b[:5] and abs(float(a[6]) - float(b[6])) < .001 for a, b in zip(*T)); g = max(abs(float(a[5]) - float(b[5])) for a, b in zip(*T)); r = []; tg = True
for n in range(16):
    a, b = (np.fromfile(f"{d}/{i}-{k}/crop-{n}.u8", np.uint8).reshape(2, -1) for k in "on"); w = a[1] != b[1]; tg &= not (w & (a[0] > 0) & (b[0] > 0)).any(); r.append(np.corrcoef(a[0], b[0])[0, 1])
ok = same and tg and g < .02 and min(r) > .9; print(f"{i}: 200 crops, places and labels {'the same' if same and tg else 'DIFFER'}, share with scan differs by {g:.4f} at most, r of 16 crops {min(r):.3f} to {max(r):.3f}", "" if ok else "BAD", flush=True); sys.exit(not ok)
P
done; [ $bad = 0 ] && echo SAME || echo FAILED
