# rest.sh muon|adamw: Z2 beside W, then 10,000 steps on turns from W's and the small net's saves at 5, 10, 20, 40 thousand, two at a time; all by one optimiser. The centre comparison (10-centre.sh) comes after it, by the same one (v/st/optimiser)
export WK=7   # (loader threads: v3 no longer reads; which windows come does not depend on it)
cd /root/spot/job; A="bash v/q/arms2.sh arm"; echo "$1" > v/st/optimiser; [ "$1" = muon ] && { export LR=.01 OPT="--opt muon --alr 2e-4"; B=M; } || B=Z0
(WI=64 $A Z2 40000 > v/st/Z2.log 2>&1) & Z=$!; $A W 40000 --sheets 1 --turns 0 > v/st/W.log 2>&1
for k in 005000 010000 020000 040000; do ST=10000 $A VW$k 10000 --from early/W-$k/net.nwc > v/st/VW$k.log 2>&1 & a=$!; ST=10000 $A VZ$k 10000 --from early/$B-$k/net.nwc > v/st/VZ$k.log 2>&1; wait $a; bash v/bins/mid.sh VW$k-010000 VZ$k-010000 > v/st/mid-$k.log 2>&1; done
wait $Z; bash v/bins/mid.sh Z2-030000 Z2-035000 Z2-040000 $(python3 v/bins/pick.py z2saves) > v/st/mid-Z2.log 2>&1; bash v/q/read.sh Z0-040000 Z1-040000 M-040000 Z2-040000 > v/st/j24-Z.log 2>&1; : > v/arms.done; echo "$(date -u +%T) all arms are read"
