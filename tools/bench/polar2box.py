"""polar2box.py BOX S.npy OUT.npz: a whole field on PHerc0332's polar grid as num + phi on a box's cells of 2 voxels, along a sheet the same number (faults.py --field)"""
import sys, numpy as np
D, f, out = sys.argv[1:4]; src = open("max/tools/bench/vscore.py").read(); sys.argv = ["x", D]; exec(src[:src.index("class F:")]); h = tuple(n // 2); S = np.full(h, np.nan, "f4")
for z in range(0, h[0], 16): G = np.stack(np.meshgrid(np.arange(z, min(z + 16, h[0])), np.arange(h[1]), np.arange(h[2]), indexing="ij")).reshape(3, -1) * 2 + 1.; S[z:z + 16] = polar(f, G).reshape(-1, *h[1:])
wide = np.load(D + "/norm.npy")[:, 0].repeat(4, 0).repeat(2, 1).repeat(2, 2)[:h[0], :h[1], :h[2]] > 0; S[~wide] = np.nan; num = np.rint(S); np.savez(out, num=np.where(np.isfinite(S), num, -32768).astype(np.int16), phi=np.where(np.isfinite(S), np.rint((S - num) * 254), 0).astype(np.int8), coh=np.full(h, 255, np.uint8))
