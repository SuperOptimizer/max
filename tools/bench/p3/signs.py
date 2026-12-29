"""signs.py K SYNC.tsv UMB: one row of tiles of slab K: does a tile's own vote (its phase rises outwards) agree with the sign the sync gave it, by the lean of its sheets? Votes: the mean step of the phase outwards over the tile's papyrus, sign and size (turns a voxel; 1: all points say the same)"""
import sys, os, glob, subprocess, numpy as np, zstandard as Z, shutil
from huggingface_hub import snapshot_download, hf_hub_download
k = int(sys.argv[1]); sg = {int(a): int(b) for a, b, c in (l.split() for l in open(sys.argv[2]) if l[0].isdigit())}; U = np.loadtxt(sys.argv[3]); tok = open("/root/.hft").read().strip(); R = os.environ["VOTES_REPO"]; W = f"sg{k}"; a = 3 * k
snapshot_download(R, repo_type="dataset", token=tok, local_dir=W, allow_patterns=[f"wsm3-tiles.zarr/*/c/{k}/*", "wsm3-tiles.zarr/zarr.json", "wsm3-tiles.zarr/*/zarr.json", f"wsm3-tiles.zarr/tiles/z{a:03d}-*.tsv"])
subprocess.run(["./uw" if not os.path.exists("../s3h/uw") else "../s3h/uw", "unkeep", W + "/wsm3-tiles.zarr", W + "/t", str(a + 1), str(a + 2)], check=True, stdout=subprocess.DEVNULL); shutil.rmtree(W + "/wsm3-tiles.zarr")
L = [l.split() for g in glob.glob(W + "/t/*.tsv") for l in open(g) if l[0].isdigit()]; pos = {int(l[0]): tuple(map(int, l[4:7])) for l in L if os.path.exists(f"{W}/t/t{int(l[0]):07d}.bin")}; zc = next(iter(pos.values()))[0] + 96; za = zc // 256 * 256
p = hf_hub_download(R, f"ctdir/z{za:05d}-{za + 256:05d}.uwn.zst", repo_type="dataset", token=tok, local_dir=W); D = Z.ZstdDecompressor().stream_reader(open(p, "rb"), read_across_frames=True).read(); n = D.index(b"\n") + 1; h = D[:n].split(); nz, ny, nx = int(h[2]), int(h[4]), int(h[5]); N = np.frombuffer(D, np.uint8, offset=n).reshape(nz, 4, ny, nx)
i0 = (zc - za) // 8; B = N[max(0, i0 - 4):i0 + 4]; H = 96; O = []; cy, cx = (np.interp(zc, U[:, 0], U[:, c]) for c in (1, 2))
for i, (z, y, x) in pos.items():
    if i not in sg: continue
    b = np.fromfile(f"{W}/t/t{i:07d}.bin", np.uint8); q = b[:2 * H ** 3].view(np.int16).reshape(H, H, H)[::6] / 2048.; m = b[3 * H ** 3:].reshape(H, H, H)[::6] > 0; w = lambda d: d - np.rint(d); g = [w(np.roll(q, -1, c) - q)[:, 4:-4, 4:-4] for c in (1, 2)]; yy, xx = np.meshgrid(y + 2 * np.arange(4, H - 4) - cy, x + 2 * np.arange(4, H - 4) - cx, indexing="ij"); r = np.hypot(yy, xx) + 1e-6; d = ((g[0] * yy + g[1] * xx) / r)[m[:, 4:-4, 4:-4]]
    s = B[:, :, y // 4 + 12:y // 4 + 36, x // 4 + 12:x // 4 + 36]; ok = (s[:, 3] > 0) & (s[:, 2] > 127)
    if len(d) < 2000 or ok.mean() < .2: continue
    u, v = (s[:, 0][ok].astype(float) - 1) / 127 - 1, (s[:, 1][ok].astype(float) - 1) / 127 - 1; nn = np.stack([1 - abs((u + v) / 2) - abs((u - v) / 2), (u + v) / 2, (u - v) / 2]); nn /= np.linalg.norm(nn, axis=0); ev, V = np.linalg.eigh(nn @ nn.T / nn.shape[1]); O.append((np.degrees(np.arcsin(min(1, abs(V[0, 2])))), ev[2], d.mean() / abs(d).mean(), sg[i], np.hypot(y + 96 - cy, x + 96 - cx)))
O = np.array(O); shutil.rmtree(W); f = np.sign(O[:, 2]) * O[:, 3]; f *= np.sign(f.sum()); np.savez(f"signs{k}.npz", O=O)
print(f"slab {k}, z {zc}: {len(O)} tiles, vote and sync agree {(f > 0).mean():.3f}")
for a, b in ((0, 30), (30, 45), (45, 60), (60, 75), (75, 90.1)):
    m = (O[:, 0] >= a) & (O[:, 0] < b); c = m & (O[:, 1] > .75)
    if m.sum() > 9: print(f"  lean {a:2.0f} - {b:2.0f}: {m.sum():4d} tiles, against the sync's sign {(f[m] < 0).mean():.3f}; of one direction {c.sum():4d}: {(f[c] < 0).mean() if c.any() else np.nan:.3f}; how much of a tile says the same, median {np.median(abs(O[m, 2])):.2f}")
