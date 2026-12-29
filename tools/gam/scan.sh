#!/bin/bash
# scan.sh NAME DATE: one scan's finished pieces (/root/in/NN-NAME-*.tar.zst) become /root/pub/NAME/VOLUME.zarr (join.py), on the machine that also scores and publishes. /root/pieces.txt: the job's whole list, so that a missing piece is seen (PART=--part: what is there so far, as VOLUME-part$ZS.zarr (ZS=-z00000-10239: the slices that hold it), with /root/pub/NAME/part.json for the README)
set -e; N=$1; G=$(cd "$(dirname "$0")" && pwd); V=${V:-/root/v/bin/python}; export PYTHONDONTWRITEBYTECODE=1; W=/root/w/$N; rm -rf "$W"; mkdir -p "$W/p" /root/pub/$N
read -r F SCAN UM RES <<< "$(awk -F'\t' -v n=$N '$1==n {split($3, a, "-"); print $2, a[1], $4, $5}' $G/scans.tsv)"; VOL=$SCAN-gambiarra-4.8um-$2; [ $RES = none ] || VOL=$VOL-RESERVED; [ -z "$PART" ] || VOL=$VOL-part$ZS; VOL=$VOL.zarr; rm -rf "/root/pub/$N/$VOL"
CT=$($V - "$N" "$W" <<'P'
import json, sys
R, C = [], set()
for l in open("/root/pieces.txt"):
    n, a = l.split("\t")[:2]
    if n.split("-")[1] == sys.argv[1]: a = json.loads(a); R += a["r"]; C.add(a["ct"])
assert len(C) == 1; json.dump(sorted(R), open(sys.argv[2] + "/p/regions.json", "w")); print(C.pop())
P
); for f in /root/in/[0-9][0-9]-$N-*.tar.zst; do n=$(basename $f .tar.zst); mkdir "$W/p/$n"; tar --zstd -xf $f -C "$W/p/$n"; done
$V $G/join.py "$W/p" "/root/pub/$N/$VOL" $CT $PART; [ -z "$PART" ] || $V -c 'import glob, json, sys; w = sys.argv[1]; json.dump(dict(all=json.load(open(w + "/p/regions.json")), read=sorted(r for f in glob.glob(w + "/p/*/piece.json") for r in json.load(open(f))["regions"])), open(sys.argv[2], "w"))' "$W" /root/pub/$N/part.json; rm -rf "$W"; echo "$F/representations/predictions/ink-3d/$VOL" > /root/pub/$N/where; echo $CT > /root/pub/$N/ct; cat /root/pub/$N/where; du -sh /root/pub/$N
