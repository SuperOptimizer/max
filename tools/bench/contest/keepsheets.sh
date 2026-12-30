# keepsheets.sh S LO: what a scroll laid as sheets leaves behind: its solves a slab (packj.sh) and its laying (map, grades, marks, steps), as one tar /root/spot/tars/keep-S.tar. "KEEP READY"
S=$1; LO=$2; cd /root; . /root/env.sh; export X=-turned; mkdir -p spot/tars spot/hold; A=/root/spot/hold/J-$S-turned
sed "s#A=/root/spot/keep/J-#A=/root/spot/hold/J-#" pkg/packj.sh > up/packj-hold.sh; bash up/packj-hold.sh $S $LO 0 | tail -3
L=/root/spot/hold/$S-laid; mkdir -p $L; cd /root/$S/lay; cp faces.tsv fibstep.txt figs.txt fin.txt gate.txt geo-table.json geo.map.json levels.txt lowgrade.txt marks.json s.txt of-sheets.txt s-steps.npz $L/ 2>/dev/null; cp ../umb0.txt ../slabs.txt $L/; [ -e s.map ] && cp s.map $L/
for f in s.g.u8 s.g0.u8 s.imp.u8 s.ct.u8 s.kind.u8 s.two.u8 s.sup.u8 s.wall.u8; do [ -e $f ] && nice zstd -q -f -T8 -9 $f -o $L/$f.zst; done
cd /root/spot/hold; tar --owner=0 --group=0 --numeric-owner -cf /root/spot/tars/.keep-$S.tar J-$S-turned $S-laid && mv /root/spot/tars/.keep-$S.tar /root/spot/tars/keep-$S.tar; for d in J-$S-turned $S-laid; do ls $d | wc -l; du -sm $d; done; ls -l /root/spot/tars/keep-$S.tar | cut -c20-; echo "$(date -u +%T) KEEP READY $S"
