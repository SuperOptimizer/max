#!/bin/sh
# win.sh: layers.exe with our own compiler (MCC: mcc.exe of microc; VK: the folder "include" of Vulkan-Headers)
cd "$(dirname "$0")" && "${MCC:?}" -std=gnu23 -Wall -Wextra -O2 -march=${ARCH:-native} -D_GNU_SOURCE -I"${VK:?}" -o ${OUT:-layers.exe} main.c ui.c gpu.c stream.c surf.c jpeg.c png.c win.c third_party/sfc/src/surfcomp.c -Ithird_party/sfc -lm -lpthread
