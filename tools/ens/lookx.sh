#!/bin/bash
# lookx.sh NN: the extra lines of a look, beside the training: the pair by infer (plain save), with and without de Meij's 13 places; 0306B against the teachers for the plain save and the average. Windows deleted after
cd /root/ph2/gap; k=$1; T=/root/maxg/tools/ens; s=20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr
bash $T/gapread.sh p$k ../long/keep/big-$k.nwc 8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1
nice -n 15 python3 $T/pairsplit.py $(ls ../long/un/big-0?.bin | sed 's/.*big-\(..\).bin/look-\1=&/') look3-average-infer=a02.bin plain-$k-infer=p$k.bin 9.6-um-net=now.bin
nice -n 15 python3 $T/sheet306.py score p306pts.npz step-9000=s9 look3-average=a02 plain-$k=p$k; rm -r p$k
bash $T/look306.sh a$k ../long/keep/avg-$k.nwc; echo LOOKXDONE
