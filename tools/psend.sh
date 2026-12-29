# psend.sh FILE [STREAMS] [DIR]: a finished tar in 16 MB pieces over many ssh streams, each piece checked, joined, md5 checked, unpacked in /root/lab/DIR
f=$(realpath "$1"); cd $HOME/ink; n=${2:-10} b=$(basename "$f"); s=$(stat -c %s $f); k=$(( (s + 16777215) / 16777216 )); sh r.sh "mkdir -p /root/lab/$b.d"
export f b; one() { i=$1; for t in 1 2 3 4 5 6 7 8; do m=$(dd if=$f bs=16M skip=$i count=1 2>/dev/null | md5sum | cut -c1-32); r=$(dd if=$f bs=16M skip=$i count=1 2>/dev/null | sh r.sh "cat > /root/lab/$b.d/$(printf %05d $i); md5sum < /root/lab/$b.d/$(printf %05d $i)" | cut -c1-32); [ "$m" = "$r" ] && return; sleep 5; done; echo "piece $i BAD"; }
export -f one; seq 0 $((k - 1)) | xargs -P $n -I{} bash -c 'one {}'
r=$(sh r.sh "cd /root/lab; cat $b.d/* > $b && rm -r $b.d; md5sum < $b" | cut -c1-32); m=$(md5sum < $f | cut -c1-32); [ "$r" = "$m" ] && sh r.sh "cd /root/lab && mkdir -p ${3:-.} && tar xf $b -C ${3:-.} && rm $b" && echo "$b sent $m $(date +%T)" || echo "$b BAD"
