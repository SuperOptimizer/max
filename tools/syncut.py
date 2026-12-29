"""syncut.py OUT.u8 FILE.syn [Z0 Y0 X0 NZ NY NX]: a raw box of a packed synthetic scroll's CT (wsmtrain pack), for tools/synstat.py; without a place: half way from the axis to the rim, 768 x 768."""
import struct, sys, numpy as np
f = sys.argv[2]; nz, n = struct.unpack("<qq", open(f, "rb").read(64)[8:24]); u = np.memmap(f, np.uint8, "r", offset=64, shape=(nz, n, n))
z, y, x, d, h, w = map(int, sys.argv[3:9]) if len(sys.argv) > 8 else (0, n // 2 - 384, n // 8, min(nz, 256), 768, 768)
u[z:z + d, y:y + h, x:x + w].tofile(sys.argv[1]); print(f"{d},{h},{w}")
