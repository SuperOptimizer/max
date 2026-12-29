#!/bin/bash
# join.sh STEP NUM SCANFOLDER UM BAR BOXES: a new strip into the long run, as PHerc0211 and 1447 went in. NUM: the scroll's number; BOXES: how many label volumes there must be
#  prep: /root/lab/nNUM/*.tar* (the readers' volumes by box) -> joined with the scan's place (boxjoin.py refuses what lies over the bar), stretched by the levels of the first strips
#  cut:  needs wNUM/pts.npz (cutpts.py make, at home: dark patches and the held-out columns) and wNUM/colpts.npy (the ground of the columns of writing, the labels' voxels, for the kind "rows"): both cut out, counted again (nothing may be left), then the crops, those in columns of writing, the nets named
#  add:  into all.tsv (kind mean) and rows.lst; the share is SHARE's business. LV="LO HI": other levels; DOWN=4: labels at 9.6 um on a 2.4 um scan (boxjoin.py). Between two parts, or while one runs: a part's list is drawn once
cd /root/arm; . /root/env.sh; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SCANS=/root/scans VOLGET=/root/scans; say() { echo "$(date -u +%H:%M:%S) $*"; }; N=/root/maxn/tools; ST=$1 P=$2 S=/root/scans/$3 UM=$4 BAR=$5 NB=$6; W=${WDIR:-w$P}; LV=${LV:-$(cat /root/lab/u1447/levels)}; mkdir -p $W/lab $W/w $W/s $W/counts
case $ST in
prep) JOBS=6 nice python3 $N/ens/boxjoin.py PHerc$P /root/lab/${NDIR:-n$P} $S $UM $BAR /root/arm/$W/lab /root/arm/$W/w > $W/join.log 2>&1; grep -E "REFUSED|BOXDONE" $W/join.log | cut -c1-250; n=$(ls -d $W/lab/*-x0[0-9]*[0-9].zarr | wc -l); say "$n volumes of $NB"; [ $n = $NB ] || { say "JOINFAILED $P: not all boxes"; exit 1; }
  ls -d $W/lab/*-x*[0-9].zarr | xargs -P 3 -I{} sh -c 'b=$(basename {}); [ -s '$W'/s/$b.txt ] || { JOBS=3 nice python3 /root/maxf/tools/softmap.py {} '$W'/s/$b '"$LV"' > '$W'/s/$b.txt.t && mv '$W'/s/$b.txt.t '$W'/s/$b.txt; } || echo "FAILED stretch $b"'
  for v in $W/s/*-x*[0-9].zarr; do [ -s $v/.zattrs ] || cp $W/lab/$(basename $v)/.zattrs $v/ 2> /dev/null || cp ${ATTR:-/nowhere} $v/.zattrs || { say "JOINFAILED $P: $(basename $v) does not name its nets (ATTR: a .zattrs that does)"; exit 1; }; done; [ $(ls $W/s/*.txt | wc -l) = $NB ] || { say "JOINFAILED $P: a volume was not stretched"; exit 1; }; say "JOINPREP $P done, $(du -sm $W/s | cut -f1) MB";;
cut) export JOBS=8; [ -s $W/pts.npz ] && { nice python3 cutpts.py $W/pts.npz $W/s; DRY=1 nice python3 cutpts.py $W/pts.npz $W/s | tee $W/dry.txt; }   # (without it: the volumes come with their dark patches out)
  [ -s $W/hold.npz ] && { nice python3 cutball.py $W/hold.npz ${RIM:-350} $W/s; DRY=1 nice python3 cutball.py $W/hold.npz ${RIM:-350} $W/s | tee -a $W/dry.txt; }   # (ground held out with a rim in space)
  [ -s $W/hold.json ] && { nice python3 cutbox.py $W/hold.json $W/s; DRY=1 nice python3 cutbox.py $W/hold.json $W/s | tee -a $W/dry.txt; }   # (boxes that hold their margin already)
  cat $W/w/*.lst | sed "s#/root/arm/$W/lab/#/root/arm/$W/s/#" > $W/win.lst; rm -r $W/counts; mkdir $W/counts; COUNTS=/root/arm/$W/counts BOXES=/root/ph2/run/mix.boxes nice python3 $N/ens/cover.py $W/pieces.tsv $W/win.lst | tail -3; cut -f5 $W/pieces.tsv > $W/pieces.lst
  [ -s $W/hold.npz ] && python3 -c "
import sys,numpy as np; from scipy.spatial import cKDTree
W,R=sys.argv[1],float(sys.argv[2]); T=cKDTree(np.load(W+'/hold.npz')['zyx'].astype(float))
def mid(l): t=l.split(); m=np.array(t[8:20],float).reshape(3,4); return m[:,:3]@(np.array(t[:3],float)+float(t[3])/2)+m[:,3]   # (in the labels' voxels)
L=open(W+'/pieces.tsv').read().splitlines(); c=np.array([mid(l.split('\\t')[4]) for l in L]); k=T.query(c,distance_upper_bound=R)[0]>=R; open(W+'/pieces.tsv','w').writelines(l+'\\n' for l,q in zip(L,k) if q); print('windows with their centre in the rim, left out:',int((~k).sum()),'of',len(L))" $W ${RIM:-350} && cut -f5 $W/pieces.tsv > $W/pieces.lst
  python3 $N/labelnets.py $W/pieces.lst | tail -1; python3 $N/ph2/near.py $W/pieces.lst /root/ph2/run/mix.boxes
  : > $W/rows.lst; [ -s $W/colpts.npy ] && python3 -c "
import sys,numpy as np; from scipy.spatial import cKDTree
W=sys.argv[1]; T=cKDTree(np.load(W+'/colpts.npy').astype('f4'))
def mid(l): t=l.split(); m=np.array(t[8:20],float).reshape(3,4); return m[:,:3]@(np.array(t[:3],float)+float(t[3])/2)+m[:,3]   # (in the labels' voxels)
L=[l.rstrip('\n') for l in open(W+'/pieces.lst')]; c=np.array([mid(l) for l in L]); k=T.query(c,distance_upper_bound=40)[0]<40; open(W+'/rows.lst','w').writelines(l+'\n' for l,q in zip(L,k) if q); print(len(L),'crops, in columns %.3f'%k.mean())" $W; say "JOINCUT $P done";;
add) cd long2; grep -q "PHerc$P-z" all.tsv && { say "JOINFAILED $P is in all.tsv already"; exit 1; }; cat all.tsv ../$W/pieces.tsv > all.t && cat rows.lst ../$W/rows.lst > rows.t && mv all.t all.tsv && mv rows.t rows.lst && say "JOINADD $P: $(wc -l < ../$W/pieces.tsv) crops, all $(wc -l < all.tsv)";;
esac
