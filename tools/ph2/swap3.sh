# swap3.sh: p2.sh as changed after the look at 6,000 (p4h read at 9,000 too, that of 3,000 with it; its stop under .80 only without a gain on the unseen scrolls, under .77 in any case) takes over once the save of step 9,000 is kept
cd /root/ph2/run; until [ -s keep/s-9000.md5 ]; do sleep 1; done; sleep 1
mine() { ps -eo pid,args | awk '($2=="bash" && ($3=="/root/max/tools/ph2/p2.sh" || $3 ~ /\/ev.sh$/)) || $2 ~ /out\/(infer|first24)$/ {print $1}'; }
for t in 1 2 3; do for p in $(mine); do kill $p 2>/dev/null; done; sleep 1; done; [ -z "$(mine)" ] || echo "SWAP: still there: $(mine | tr '\n' ' ')"
ls near; echo "$(date -u +%H:%M) p2.sh as changed after the look at 6,000 takes over"
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 exec bash /root/max/tools/ph2/p2.sh keep/p1-11000f.nwc .4
