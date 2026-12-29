# tools/dense.sh NAME: the ink of one unrolled strip wound back into its scroll (docs/labels.md), from what is published to the packed and checked volume in $WORK/out/NAME. NAME is a line of data/dense.tsv.
# Run it in max's folder on a machine with many cores, 250 GB of disk and memory (a hired one: no step of this runs on the laptop); Linux, sh build.sh dense box first; PY: a python with numpy 2, scipy, numcodecs, pyarrow. Several may be started at once: they fetch side by side and take the cores in turn.
# WORK (/root/dn), TH processes (one a real core), NP for preparing and packing (few: when memory runs short the pool beside it falls to a third of its pace), LINE connections, SRC=DIR for a strip that is not published. Broken off: the same line again goes on where it stood.
set -u; N=$1; H=$(cd "$(dirname "$0")/.." && pwd); W=${WORK:-/root/dn}; P=${PY:-$W/venv/bin/python}; D=$W/$N; O=$W/out/$N; mkdir -p "$D" "$W/out"; export NP=${NP:-40} MAX_BOX=${MAX_BOX:-$H/out/box}; t0=$(date +%s); say() { echo "== $N $(($(date +%s) - t0)) s: $*"; }
cd "$H" || exit 1; [ -x out/dense ] && [ -x out/box ] || { say "build first: sh build.sh dense box"; exit 1; }
[ -s "$D/tiles.txt" ] || $P tools/dense.py prep "$N" "$D" || { say PREPFAILED; exit 1; }; say prep
if [ ! "$D/ct.ok" -nt "$D/tiles.txt" ]; then
exec 8> "$W/line"; flock 8   # (one scroll's chunks at a time: two side by side starved a third's maps)
THREADS=${LINE:-32} $P tools/dense.py ct "$N" "$D" || { say CTFAILED; exit 1; }; touch "$D/ct.ok"; flock -u 8; fi; say ct
exec 9> "$W/lock"; flock 9; say "has the cores"
for k in 1 2 3; do
    $P tools/dense.py left "$D" > "$D/left.txt"; [ -s "$D/left.txt" ] || break
    say "$(wc -l < "$D/left.txt") tiles"; out/dense run "$D" "$D/ct" "$D/o" "${TH:-128}" < "$D/left.txt" >> "$D/log.txt" 2>> "$D/err.txt"
done
[ -s "$D/left.txt" ] && $P tools/dense.py left "$D" > "$D/left.txt"; [ -s "$D/left.txt" ] && { say "TILESFAILED: $(wc -l < "$D/left.txt") are missing"; exit 1; }; say tiles
[ -e "$O" ] && mv "$O" "$O.$(date +%s)"; mkdir "$O"; $P tools/dense.py pack "$N" "$D" "$O" || { say PACKFAILED; exit 1; }; say pack
$P tools/dense.py check "$N" "$D" "$O" "${BOXES:-200}" 2; say DENSEDONE
