#!/bin/bash
# remake7.sh: the control arm's labels (28 December's strip labels of PHerc1447 and PHerc1667) made again on the machine from the public label volumes, instead of 25 GB of tars from home: fetched (sums compared), stretched, cut, and every chunk's crc32 held against the lists of the packs that the long run read (crc.tsv.gz)
# Here: pub7.tar unpacked (pts1447.npz, pts1667.npz, hold*.json, l27.tsv, crc.tsv.gz, crccmp.py). Then w1447/s and w1667n/s stand where run7.sh looks for them; it prints REMAKEDONE
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; H=/root/arm/pub N=/root/maxn/tools; say() { echo "$(date -u +%H:%M:%S) $*"; }
U=https://dl.ash2txt.org/community-uploads/forrest/volcomp/PHerc1447/representations/predictions/ink/reader-v3-v4-studio-max-unroll-20261227-vctomo/volumes; S=/root/scans/20261223155235-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr T=/root/scans/20251217075048-2.399um-0.2m-78keV-masked.zarr
for s in $S $T; do [ -s $s/0/.zarray ] || [ -s $s/0/zarr.json ] || { say "REMAKEFAILED no grid of $s"; exit 1; }; done
mkdir -p w1447/lab w1447/w w1447/s w1667n/lab w1667n/w w1667n/s w1667n/tar
JOBS=${GET:-6} nice python3 $N/ens/boxjoin.py PHerc1447 $U $S 8.64 16072 /root/arm/w1447/lab /root/arm/w1447/w > w1447/join.log 2>&1; grep -E "REFUSED|BOXDONE|Error" w1447/join.log | cut -c1-250; [ $(ls -d w1447/lab/*-x*[0-9].zarr | wc -l) = 134 ] || { say "REMAKEFAILED 1447: not all boxes: $(tail -n 1 w1447/join.log | cut -c1-200)"; exit 1; }
say "1447 fetched"
while IFS=$'\t' read -r u h b; do f=w1667n/tar/$b.tar; for t in 1 2 3 4 5; do [ -s $f ] && [ "$(sha256sum < $f | cut -c1-64)" = $h ] && break; curl -sf -A curl/8 -o $f "$u" || rm -f $f; done; [ "$(sha256sum < $f | cut -c1-64)" = $h ] || { say "REMAKEFAILED 1667 $b: another sum"; exit 1; }; tar -xf $f -C w1667n/lab --no-same-owner || exit 1; rm $f; done < $H/l27.tsv
say "1667 fetched, $(ls w1667n/lab | wc -l) boxes, $(ls w1667n/lab | head -n 1)"
str() { ls -d $1/lab/*-x*[0-9].zarr | xargs -P 8 -I{} sh -c 'b=$(basename {}); [ -s '$1'/s/$b.txt ] || { rm -rf '$1'/s/$b; JOBS=4 nice python3 '$N'/softmap.py {} '$1'/s/$b '"$2"' > '$1'/s/$b.txt.t && mv '$1'/s/$b.txt.t '$1'/s/$b.txt; } || echo "FAILED stretch $b"'; }
str w1447 ".276 .760"; str w1667n "0.60 1.00"; say "stretched: $(ls w1447/s/*.txt | wc -l), $(ls w1667n/s/*.txt | wc -l)"
export JOBS=24; nice python3 cutpts.py $H/pts1447.npz w1447/s; nice python3 cutpts.py $H/pts1667.npz w1667n/s; [ -s $H/hold.json ] && nice python3 cutbox.py $H/hold.json w1667n/s; say cut
nice python3 $H/crccmp.py $H/crc.tsv.gz /root/arm $H/other.tsv; say "REMAKEDONE $(du -sm w1447/s w1667n/s | awk '{printf "%s MB ",$1}'), $(df -BG --output=avail /root | tail -1) free"
