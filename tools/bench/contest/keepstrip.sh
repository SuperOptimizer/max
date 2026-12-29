# keepstrip.sh ROOT DIR NAME README: a laid strip into the store's folder (contest/keep/NAME) by way of /root/spot/keep: the flat files packed, hashes; README is a file
. /root/env.sh; cd $1; B=$2; K=/root/spot/keep/$3; mkdir -p /root/kp/$3; T=/root/kp/$3
for e in xyz.f4 ct.u8 g.u8 grit.u8 two.u8; do nice zstd -q -T8 -6 -f $B/s.$e -o $T/s.$e.zst; done; cp $B/s.txt $T/; cp umb0.txt $T/centre-line-z-y-x.txt; [ -e $B/s.jpg ] && cp $B/s.jpg $T/picture.jpg; [ -e $B/figs.txt ] && cp $B/figs.txt $T/; [ -e $B/thin.npz ] && cp $B/thin.npz $B/realgaps.json $T/
cat $4 - <<X > $T/README.txt

FILES: s.xyz.f4 (z y x of each point, float32, rows x columns x 3, in cells of 2 voxels: voxel = cell x 2 - .5; nan: nothing), s.txt (rows, columns, ..), s.g.u8 (grade: 3 trusted, 2 most likely, 1 bridged: no papyrus followed, 0 nothing), s.grit.u8 (over 0: mineral grain), s.two.u8 (over 0: two places of the scroll claim the point), s.ct.u8 (the scan on the surface; 0: outside its mask). A point every 8 voxels. Rows go up with z; column 0 is at the core, columns run outwards.
X
cd $T; sha256sum $(ls | grep -v sums.txt) > sums.txt; mkdir -p $(dirname $K); mv $T $K; ls -la $K | cut -c24-100
