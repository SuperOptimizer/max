# geomark.sh S UM: the laid strip /root/S/lay/s looked through for what no papyrus can do (tools/uw/geocheck, against the scan too; GT threads, 7/8 of the machine's), and that ground, with the steps of the turn's number (turnsteps.py), called bridged (lowgrade.py). lay/geo-table.json, lay/marks.json, lay/lowgrade.txt. NAME.map.json beside a map names the scan for geocheck
S=$1; UM=$2; D=/root/$S; cd $D || exit 1; . /root/env.sh; P="nice python3 -W ignore"; t() { echo "$(date -u +%T) $S $*"; }; [ -e lay/geo.done ] && { cat lay/lowgrade.txt; exit 0; }
G=/root/geo/$S; T=/root/geotool; mkdir -p $G logs; exec 7> /root/geotool.lock; flock 7; diff -rq /root/max/tools/uw/geocheck $T 2>/dev/null | grep -qE "^Files|^Only in /root/max|No such" || [ ! -e $T/scan.so ] && { mkdir -p $T; cp -r /root/max/tools/uw/geocheck/. $T/; cc -std=gnu2x -O3 -march=native -o $T/geocheck.new $T/geocheck.c -lm -lpthread && cc -std=gnu2x -O3 -march=native -ffast-math -shared -fPIC -I/root/max/tools/uw -o $T/scan.new $T/scan.c -lm -lpthread && mv $T/geocheck.new $T/geocheck && mv $T/scan.new $T/scan.so || { t "NO GEOCHECK"; exit 1; }; }; flock -u 7; exec 7>&-   # built again whenever its source is another one
$P max/tools/bench/p3/mappack.py pack lay/s lay/geo.map 12 && python3 - $S > lay/geo.map.json <<'Y'
import json, sys
u = json.load(open(f"/root/pkg/{sys.argv[1]}.json"))["url"].rstrip("/"); a, b = u.split("/volumes/"); s = a.split("/")[-1]; v = b.split("-fast-q1")[0].split(".zarr")[0]; print(json.dumps(dict(scan=f"https://dl.ash2txt.org/community-uploads/forrest/volcomp/{s}/volumes/{v}.zarr/{b.split('/')[-1]}")))
Y
export NT=${GT:-$(( $(env -u OMP_NUM_THREADS nproc) * 7 / 8 ))} NET=${NET:-8} GEOTIDY=1; export GEORAW=$(python3 - $S <<'Y'
import json, os, sys; S = sys.argv[1]; d = json.load(open(f"/root/pkg/{S}.json")); u = json.load(open("lay/geo.map.json"))["scan"]; b, l = u.rsplit("/", 1); R = f"/root/{S}/lay/raw3"; l1 = (d.get("l1") or d["url"].replace(".zarr/0/", ".zarr/1/")).rstrip("/"); b = f"{b}/{int(l) + 1}"
print(f"{b}|{R}" if b == l1 and os.path.isdir(R) else "")   # the scan's pieces under the strip lie here from the laying: 30,000 of them read in the time that 2,000 take over the line
Y
); $P $T/geocheck.py prep $G $D/lay/geo.map $D/umb0.txt > logs/geo.log 2>&1 || { t "GEOCHECK FAILED at prep"; exit 1; }
for c in scan thick match points geo left table totals; do $P $T/geocheck.py $c $G >> logs/geo.log 2>&1 || { t "GEOCHECK FAILED at $c"; exit 1; }; done; cp $G/table.json lay/geo-table.json; cp $G/marks/marks.json lay/; rm lay/geo.map
[ -e lay/s.g0.u8 ] && cp lay/s.g0.u8 $G/g0.u8   # the net's own grades before the marks: what the public strips show as trusted (s.g also holds "sure" ground as trusted)
$P pkg/lowgrade.py lay/s $UM $G/impossible.u32 $G/marks/marks.json > lay/lowgrade.txt && touch lay/geo.done; cat lay/lowgrade.txt; t "GEOMARK DONE"
