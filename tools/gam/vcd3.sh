#!/bin/sh
# vcd3.sh NWC DIR: the decoder of the bucket's lossless copies (vc-delta3d, nwc's third_party) as objects for x86-64-v3, built by gcc; EXTRA="$(ls DIR/*.o)" sh build.sh gam links them in place of those in libnwc.a.
# Not needed any more: since nwc c2370a1 our own compiler's decoder is about twice as fast as these were (1.4 s for 4.5 s on a box of 768 x 896^2 voxels, sixteen threads of a busy machine, the same bytes). It stays for the packages gam-2 and gam-3
set -e; N=$1; V=$N/third_party/vc_delta3d; mkdir -p "$2"; (cd "$2" && ar x "$(gcc -print-libgcc-file-name)" _udivdi3.o cpuinfo.o)
for f in "$N"/lib/vcd3d/*.c; do o=$2/$(basename "$f" .c).o
  gcc -O3 -fno-pic -fno-pie -ftls-model=local-exec -D_FORTIFY_SOURCE=0 -fno-stack-protector -fcf-protection=none -Wa,-mrelax-relocations=no -march=x86-64-v3 -std=gnu2x -w -I"$V/include" -I"$V/src" -c "$f" -o "$o"; done
for o in "$2"/*.o; do objcopy -N _GLOBAL_OFFSET_TABLE_ "$o"; done   # (named by gas, used by nothing; mcc's linker has none)
