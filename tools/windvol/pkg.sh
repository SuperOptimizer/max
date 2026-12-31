#!/bin/sh
# pkg.sh OUT.tar.zst [TURNOFF]: on a Linux machine of our own, the package a rented one starts from (machine.sh is its beginning): uw and windzarr built for any AVX2 processor under a path that names nobody, tools/windvol and what it calls, and, if given, the folder with
# slide.py and turnoff.py. MCC: the folder of our compiler. Half a minute; 6 MB. Nothing goes out before tools/rent/names.py has passed it.
set -e; O=$(realpath -m "$1"); T=${2:+$(realpath "$2")}; cd "$(dirname "$0")/../.."; X=$(pwd); W=${WORK:-/var/tmp/windvol-pkg}; mkdir -p "$W/n"; [ -x "$W/n/mcc/mcc" ] || cp -r "$MCC" "$W/n/mcc"
[ -d "$W/n/nwc" ] || git clone -q --depth 50 https://github.com/SuperOptimizer/nwc "$W/n/nwc"
rm -rf "$W/n/max"; mkdir "$W/n/max"; tar -cf - build.sh src $([ -d nets ] && echo nets) tools/uw | tar -C "$W/n/max" -xf -
cd "$W/n/nwc"; sed -i "s/-march=native/-march=x86-64-v3/" Makefile BUILD; [ -f build/libnwc.a ] || nice -n 19 make -j"${J:-4}" MB= MCC="$W/n/mcc/mcc" build/libnwc.a > "$W/nwc.log" 2>&1 || { tail -20 "$W/nwc.log"; exit 1; }
cd "$W/n/max"; ARCH=x86-64-v3 MAX_HOME=$W/n MCCDIR=$W/n/mcc NWC=$W/n/nwc nice -n 19 sh build.sh uw && ARCH=x86-64-v3 MAX_HOME=$W/n MCCDIR=$W/n/mcc NWC=$W/n/nwc nice -n 19 sh build.sh windzarr
P=$W/windvol; rm -rf "$P"; mkdir -p "$P/out" "$P/tools/windvol"; cp out/uw out/windzarr "$P/out/"; cp "$X"/tools/windvol/*.py "$X"/tools/windvol/*.sh "$X/tools/windvol/windvol.tsv" "$P/tools/windvol/"; cp "$X/tools/vcbox.py" "$X/tools/readwind.py" "$P/tools/"
[ -z "$T" ] || { mkdir "$P/turnoff"; cp "$T/slide.py" "$T/turnoff.py" "$P/turnoff/"; }
printf 'numpy\nscipy\npillow\nzstandard\n' > "$P/requirements.txt"
# the compiler's own libraries carry the path they were built under: a home folder of the same length that is nobody's
python3 -c 'import re, sys
b = open(sys.argv[1], "rb").read(); c = re.sub(rb"/home/([\w.-]{4,})/", lambda m: b"/home/user" + b"/" * (len(m[1]) - 3), b); assert len(b) == len(c); open(sys.argv[1], "wb").write(c)' "$P/out/uw"
chmod 755 "$P/out/uw"; tar -C "$W" --owner=0 --group=0 --numeric-owner --exclude=__pycache__ -cf - windvol | zstd -q -T0 -15 -f -o "$O"; python3 "$X/tools/rent/names.py" "${WORDS:-/dev/null}" "$O" && ls -la "$O"
