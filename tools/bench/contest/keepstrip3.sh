# keepstrip2.sh SCROLL DIR NAME README: a laid strip for training and reading into /root/spot/keep/NAME (packed, hashes); README is a file, the gate's lines are put to it
. /root/env.sh; cd /root/$1; B=$2; K=/root/spot/keep/$3; T=/root/kp/$3; mkdir -p $T
for e in xyz.f4 ct.u8 g0.u8 grit.u8 two.u8 sure.u8 air.u8; do o=${e/g0/g}; nice zstd -q -T8 -6 -f $B/s.$e -o $T/s.$o.zst; done; cp $B/s.txt $B/s.air.json $T/; cp umb0.txt $T/centre-line-z-y-x.txt; cp $B/s.jpg $T/picture.jpg; [ -e /root/pub/$1/s.hold.u8 ] && nice zstd -q -T8 -6 -f /root/pub/$1/s.hold.u8 -o $T/s.hold.u8.zst; cp $B/figs.txt $B/gate.txt $B/thin.npz $B/realgaps-all.json.zst $T/
UPDN=$(python3 -c "import numpy as np; h, w = map(int, open('$B/s.txt').read().split()[:2]); z = np.memmap('$B/s.xyz.f4', 'f4', 'r', shape=(h, w, 3))[::8, ::64, 0]; print('up' if np.nanmedian(z[8:] - z[:-8]) > 0 else 'DOWN')")
{ cat $4; echo; echo "HOW THE COUNT WAS MADE: slabs solved each alone, then together by units.py (weights SHAREW, AGREEW, ALONGW 8, SHEETS 1). The gate at the faces of its cubes (facegate.py):"; cat $B/gate.txt; cat <<X

FILES: s.xyz.f4 (z y x of each point, float32, rows x columns x 3, in cells of 2 voxels: voxel of the level read = cell x 2 - .5; nan: nothing), s.txt (rows, columns, u0, v0, cells a node), s.g.u8 (grade: 3 trusted, 2 most likely, 1 bridged: no papyrus followed, 0 nothing), s.air.u8 (1: the scan shows nothing there, never write ink or "no ink" on it), s.sure.u8 (1: likely ground as clean as trusted ground), s.grit.u8 (over 0: mineral grain), s.two.u8 (over 0: two places of the scroll claim the point: leave out), s.hold.u8 where there is one (over 0: nobody may train there), s.ct.u8 (the scan on the surface; 0: outside its mask). A point every 8 voxels. Rows go $UPDN with z; column 0 is at the core, columns run outwards; d_row x d_col, taken in (x, y, z), points away from the core.
thin.npz, realgaps-all.json.zst: every 13th node with its turn, and the list of gaps, as for the first strip of PHerc0358.
X
} > $T/README.txt
cd $T; sha256sum $(ls | grep -v sums.txt) > sums.txt; mkdir -p $(dirname $K); rm -rf -- $K.old; mv $T $K; ls -la $K | cut -c24-110; echo KEPT $3
