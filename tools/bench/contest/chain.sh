# after the first slab: the rest of the scroll at once; the judge says beside it whether to go on
cd /root/0826; until grep -q "^go rc" logs/go.log 2>/dev/null; do sleep 3; done; grep -q "^go rc 0" logs/go.log || exit 1; mv logs/go.log logs/go1.log; cd /root; exec bash pkg/go.sh 0826 -4
