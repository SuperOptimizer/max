# swap.sh: p2.sh as changed at 13:00 UTC (no end before 18,000, then a short fall) takes over from the one that runs, while the save of step 3,000 is being scored: nothing trained is lost
cd /root/ph2/run; until [ -s keep/s-3000.md5 ]; do sleep 1; done; sleep 2
ps -eo pid,args | awk '($2=="bash" && ($3=="go.sh" || $3=="/root/max/tools/ph2/p2.sh")) {print $1}' > swap.pids; for p in $(cat swap.pids); do kill $p; done; sleep 1; ps -eo pid,args | awk '$2=="/root/max/out/first24" && $3=="score" {print $1}' > swap.sc; for p in $(cat swap.sc); do kill $p; done
sleep 3; echo "$(date -u +%H:%M) p2.sh as of 13:00 takes over"
NET=8,48,128,256,320,320/0,1,2,2,4,3/0,0,1,1,1,0/8,384,1 exec bash /root/max/tools/ph2/p2.sh keep/p1-11000f.nwc .4
