# swap2.sh: p2.sh as changed at 13:40 UTC (the mean of the weights is what is looked at; a branch with the rate down at 9,000) takes over once the save of step 6,000 is kept
cd /root/ph2/run; [ -s keep/m-3000.nwc ] || { ln keep/s-3000.nwc keep/m-3000.nwc; ln unseen/s-3000.bin unseen/m-3000.bin; }
until [ -s keep/s-6000.md5 ]; do sleep 1; done; sleep 1
mine() { ps -eo pid,args | awk '($2=="bash" && ($3=="/root/max/tools/ph2/p2.sh" || $3=="lk500.sh" || $3 ~ /\/ev.sh$/)) || $2 ~ /out\/(infer|first24)$/ {print $1}'; }
for t in 1 2 3; do for p in $(mine); do kill $p 2>/dev/null; done; sleep 1; done; [ -z "$(mine)" ] || echo "SWAP: still there: $(mine | tr '\n' ' ')"
[ ! -d ev/s-6000 ] || rm -r ev/s-6000; [ ! -d wlr/s-6000 ] || rm -r wlr/s-6000; ls near; echo "$(date -u +%H:%M) p2.sh as of 13:40 takes over"
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 exec bash /root/max/tools/ph2/p2.sh keep/p1-11000f.nwc .4
