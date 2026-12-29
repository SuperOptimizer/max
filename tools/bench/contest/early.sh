# early.sh SCROLL DIR: the strip drawn from its first laying (before the fibres' directions and the bridges), as soon as its scan is there; lay.sh takes those files away right after
cd /root/$1; until [ -s $2/a.grit.u8 ] || [ -e $2/dirs.done ]; do sleep 1; done; mkdir -p $2/early; for e in ct.u8 g.u8 two.u8 xyz.f4 txt; do ln $2/a.$e $2/early/e.$e; done; sleep 5; . /root/env.sh; python3 -W ignore max/tools/bench/p3/striprows.py $2/early/e $2/early.png && python3 -c "
from PIL import Image; Image.MAX_IMAGE_PIXELS = None
im = Image.open('$2/early.png').convert('RGB'); im.save('$2/early.jpg', quality=85); print(im.size)"; rm -r -- $2/early; echo EARLY DONE
