"""drawbox.py SEED N: test boxes of PHercParis3 for the 3D surfaces, drawn and not picked: 1152 x 1152 x 384 voxels (level 2) with the centre line in the middle of x, so that a cut across x holds the axis; z and the side and distance in y even over the papyrus. Kept if at least 60 % of it is papyrus by the CT's directions and it is clear of the first box (z 8320 - 9472). Prints ZA ZB YA YB XA XB"""
import os, sys, numpy as np, zstandard as Z
from huggingface_hub import hf_hub_download
rng = np.random.default_rng(int(sys.argv[1])); U = np.loadtxt("umb0.txt"); tok = open("/root/.hft").read().strip(); got = 0
while got < int(sys.argv[2]):
    z = int(rng.uniform(1000, 15500)) // 8 * 8; s = rng.choice([-1, 1]); r = int(rng.uniform(100, 3000)); cy, cx = (np.interp(z + 576, U[:, 0], U[:, c]) for c in (1, 2)); ya = int(cy + (r if s > 0 else -r - 1152)) // 8 * 8; xa = int(cx - 192) // 8 * 8
    if abs(z - 8320) < 1152 or ya < 0: continue
    a = (z + 576) // 256 * 256; D = Z.ZstdDecompressor().stream_reader(open(hf_hub_download(os.environ["VOTES_REPO"], f"ctdir/z{a:05d}-{a + 256:05d}.uwn.zst", repo_type="dataset", token=tok, local_dir="tb/dl"), "rb"), read_across_frames=True).read(); n = D.index(b"\n") + 1; h = D[:n].split(); V = np.frombuffer(D, np.uint8, offset=n).reshape(int(h[2]), 4, int(h[4]), int(h[5]))[16, 2, ya // 4:ya // 4 + 288, xa // 4:xa // 4 + 96]; f = (V > 127).mean() if V.shape == (288, 96) else 0
    print("#", z, ya, xa, round(float(f), 2), file=sys.stderr)
    if f >= .6: print(z, z + 1152, ya, ya + 1152, xa, xa + 384, *(round(float(np.interp(q, U[:, 0], U[:, c])), 2) for q in (z, z + 1152) for c in (1, 2)), flush=True); got += 1
