# keeplink.sh SCROLL HI-LO+1: votes and solves of a running scroll linked into /root/spot/keep/SCROLL (home, Jw) as each is whole; K.here and K.mid.npz last
S=$1; N=$2; K=/root/spot/keep/$S; mkdir -p $K/home $K/Jw; cd /root/$S
while [ "$(ls $K/Jw/*.mid.npz 2> /dev/null | wc -l)" -lt $N ]; do [ -s w/sense ] && [ ! -e $K/home/sense ] && cp w/sense $K/home/sense.part && mv $K/home/sense.part $K/home/sense
 for h in home/*.here; do k=${h#home/}; k=${k%.here}; [ -e "$h" ] && [ -e home/$k.grit.npy ] && [ ! -e $K/home/$k.here ] && for f in home/$k.*; do case $f in *.here) ;; *) ln -f $f $K/home/;; esac; done && ln -f $h $K/home/; done
 for m in Jw/*.mid.npz; do k=${m#Jw/}; k=${k%.mid.npz}; [ -e "$m" ] && [ ! -e $K/Jw/$k.mid.npz ] && for f in Jw/$k.*; do case $f in *.part|*.mid.npz) ;; *) ln -f $f $K/Jw/;; esac; done && ln -f $m $K/Jw/; done; sleep 10; done; echo "KEEPLINK DONE"
