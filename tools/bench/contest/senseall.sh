# senseall.sh SCROLL LO HI [PAR 3]: every slab solved with the other sense of winding too (flip.py, Jm), as soon as its own solve is there; sense4.py's lines, then all slabs together. Before a scroll of doubtful sense is laid whole (fromvotes.sh with NOLAY=1 beside it)
S=$1; LO=$2; HI=$3; cd /root/$S; . /root/env.sh; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore; mkdir -p Jm logs
one() { k=$1; until [ -e Jw/$k.spc.npy ] && [ -e Jw/$k.rel.npy ] && [ -e Jw/$k.npz ] && [ -e Jw/$k.geo.npz ] && [ -e Jw/$k.n ]; do sleep 5; done
 [ -s logs/sense-$k.txt ] && return; nice python3 /root/pkg/flip.py Jw $k Jm > logs/flipw$k.txt && nice bin/uwk solve Jm/$k.g Jm/$k.n --slot Jm/$k.s --sect 128,32,8 --all 0 > logs/flip$k.log 2>&1 && nice python3 /root/pkg/sense4.py $k Jw Jm > logs/sense-$k.part && mv logs/sense-$k.part logs/sense-$k.txt; rm -f -- Jm/$k.*; }
n=0; for k in $(seq $HI -1 $LO); do one $k & n=$((n + 1)); [ $((n % ${4:-3})) = 0 ] && wait; done; wait
python3 - $LO $HI $(cat w/sense) <<'P' | tee logs/senseall.txt
import os, re, sys
lo, hi, s = map(int, sys.argv[1:]); T = V = 0
for k in range(lo, hi + 1):
    try: l = next(l for l in open(f"logs/sense-{k}.txt") if l.startswith("height"))
    except (OSError, StopIteration): print(k, "not solved"); continue
    m, e, h = map(float, re.search(r"mean (-?\d+) \+- (\d+), higher in ([\d.]+)", l).groups()); T += m; V += e * e; d = open(f"logs/sense-{k}.txt").read(); d = abs(int(re.search(r"height Jm less Jw: (-?\d+)", d)[1])); q = f"logs/flipw{k}.txt"; q = os.path.exists(q) and 2 * int(re.search(r"weight (\d+) of", open(q).read())[1])
    print(f"slab {k}: the other sense misses {m:+.0f} +- {e:.0f} more a block, higher in {h:.2f}{f'  STUCK SOLVE: {d} apart, two least costs lie at most {q} apart; the figure is void, senseexact.sh' if q and d > q else ''}")
print(f"all: the sense as read ({s}) by {T / max(V, 1) ** .5:.1f} errors" if T > 0 else f"all: THE OTHER SENSE ({-s}) by {-T / max(V, 1) ** .5:.1f} errors")
P
