# regeo.sh SV UM: geomark.sh from its step geo on (the scan was read already), then finish.sh's last lines
S=$1; UM=$2; D=/root/$S; cd $D || exit 1; . /root/env.sh; P="python3 -W ignore"; t() { echo "$(date -u +%T) $S $*"; }; G=/root/geo/$S; T=/root/geotool; export UM NT=24 GEOTIDY=1 DOUBT=1
for c in geo left table totals; do $P $T/geocheck.py $c $G >> logs/geo.log 2>&1 || { t "GEOCHECK FAILED at $c"; exit 1; }; done; cp $G/table.json lay/geo-table.json; cp $G/marks/marks.json lay/; rm lay/geo.map
[ -e lay/s.g0.u8 ] && cp lay/s.g0.u8 $G/g0.u8
$P pkg/lowgrade.py lay/s $UM $G/impossible.u32 $G/marks/marks.json > lay/lowgrade.txt && touch lay/geo.done; cat lay/lowgrade.txt; t "GEOMARK DONE"; $P /root/pkg/finish.py say $D | tee lay/finish.txt; t "FINISH DONE"
