# (from the directory that holds max and slabs.txt)
# fourth.sh X J TIES UW PYTHON "FOLDS HELD" "FOLDS FREE" W K ..: published sheets as links from the first step on (docs/wsm.md, "Held by published sheets", fourth way): each slab's own solve and each block of three with ties of weight W, then units as ever, read on the free folds against the same slabs' joined solve by links alone (X/base.n). PAR=1: the slabs side by side
X=$1; J=$2; T=$3; UW=$4; PY=$5; export HOLD="$6" FREE="$7"; W=$8; shift 8; K="$*"; LO=$1; for HI in "$@"; do :; done; M=max/tools/bench/p3; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore; t() { echo "== $(date -u +%T) $1"; }; mkdir -p $X; A=$(cd $J && pwd)
[ -e $X/graphs ] || { t graphs; $PY $M/holdsheets.py graph $J $T $X $W $K | tail -4 && touch $X/graphs || exit 1; for k in $K; do for e in s npz geo.npz rel.npy spc.npy; do [ -e $X/$k.$e ] || ln $A/$k.$e $X/$k.$e; done; done; }
base() { [ -e $X/base.n ] || { nice -n 19 $PY $M/units.py $J $X/base0 $K | tail -1; mv $X/base0.n $X/base.n; t base; }; }
alone() { [ -e $X/$1.n ] || { nice -n 19 $UW solve $X/$1.g $X/$1.part --slot $X/$1.s --sect 128,32,8 --all 0 | tail -1; mv $X/$1.part $X/$1.n && t "$1 alone"; }; }
block() { [ -e $X/$1.mid.npz ] || { nice -n 19 $PY $M/rollpieces.py block $UW $X home $1 $LO $HI | tail -1; t "$1 block"; }; }
if [ "$PAR" = 1 ]; then base & for k in $K; do alone $k & done; else base; for k in $K; do alone $k; done; fi
[ "$PAR" = 1 ] && until [ $(for k in $K; do ls $X/$k.n 2>/dev/null; done | wc -l) = $# ]; do sleep 3; done
for k in $K; do [ -e $X/$k.n ] || { echo "$k missing"; exit 1; }; if [ "$PAR" = 1 ]; then block $k & else block $k; fi; done; wait; for k in $K; do [ -e $X/$k.mid.npz ] || { echo "block $k missing"; exit 1; }; done
nice -n 19 $PY $M/units.py $X $X/u $K | tail -1; BASE=$X/base.n $PY $M/holdsheets.py read $J $T $X/u $W $K | tail -3; t end; echo FOURTH DONE
