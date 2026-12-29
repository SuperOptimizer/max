#!/bin/bash
# solve.sh NAME VOLUME NZ [GRIDS]: on a machine set up by setup.sh (stk built from tools/stack), one scan from the kept tiles to exported sheets, /root/seg-NAME. GRIDS: "wsm0" (what was published) or "wsm0 wsm78"
# (both grids solved together; not PHerc1592p, which has one). VOLUME as DATE-8.139um-1.65m-99keV-masked.zarr. The login is read from /root/.hft. Fields and crossings are not kept anywhere: this makes them again.
# Seen with one grid: PHerc1756p 7 min and 1 GB of field, PHerc1592p 23 min and 5 GB, 45 GB of memory; two grids of PHerc1756p 9 min.
# SWAPMAX=100 for PHerc1585p and PHerc1592p; the others were published without.
set -e; cd /root; n=$1; v=$2; nz=$3; g=${4:-wsm0}; W=; for i in $g; do W="$W out/$n/$i"; done
python3 - "$n" $g <<'P'
import os, sys; from huggingface_hub import snapshot_download as s
n,*g=sys.argv[1:]; s(os.environ["VOTES_REPO"],repo_type="dataset",local_dir="/root/out",allow_patterns=[f"{n}/{k}/*" for k in g+["ctdir"]]+[n+"/papyrus.mask"],token=open("/root/.hft").read().strip())
P
python3 max/tools/frag/fetch.py ct $n:0   # the whole scan: only stk ct (the film) and the scores read it
./stk solve $n.fld out/$n/ctdir 0 $(( (nz + 7) / 8 * 8 )) $W; ./stk cross $n.fld $n.crs $W; ./stk ct $n.crs ct/$n/0
./stk sheets $n.crs $n.fld $n.sht ${SWAPMAX:+--swapmax $SWAPMAX}; python3 max/tools/frag/export.py $n.sht $n.crs seg-$n $n $n/volumes/$v --procs 10
