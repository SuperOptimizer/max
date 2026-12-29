# go.sh: phase 2's start as soon as the pair's second seed is read (12:30 UTC: lower again by over 2 errors: f32; else bf16 for maps of 40 MB and more)
cd /root/ph2/run; until grep -qE "AFTERDONE" after.log; do sleep 1; done
l=$(sed -n '/TIMDONE/,$p' after.log | grep "^score " | tail -1); [ -n "$l" ] || { echo "GOFAILED no score"; exit 1; }
STORE=$(echo "$l" | awk '{d=$4; e=$6; print (d < -2*e) ? 1000000 : 40}'); echo "$(date -u +%H:%M) second seed: $l -> maps in bf16 from $STORE MB"; export STORE
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 bash /root/max/tools/ph2/p2.sh keep/p1-11000f.nwc .4
