"""bandbox.py OUT ZA ZB YA YB XA XB: what tools/bench/p3's 3D surfaces need of one box of PHercParis3 (level 2 voxels, multiples of 8): the tiles that touch it (staging repo), the CT, the CT's directions, the old crossings inside it, ufsm's planes"""
import sys, os, glob, shutil, subprocess, numpy as np, zstandard as Z
from huggingface_hub import snapshot_download, hf_hub_download
out = sys.argv[1]; za, zb, ya, yb, xa, xb = map(int, sys.argv[2:]); tok = open("/root/.hft").read().strip(); R = os.environ["VOTES_REPO"]; UW = "../s3h/uw"; os.makedirs(out + "/t", exist_ok=True); U = np.loadtxt("umb0.txt")
def box(p, o, n, f): subprocess.run([UW, "box", p, *map(str, o), *map(str, n), f], check=True, stdout=subprocess.DEVNULL)
box("/root/scan.zarr/2", (za, ya, xa), (zb - za, yb - ya, xb - xa), out + "/ct.u8"); print("ct", flush=True)
subprocess.run([sys.executable, "slabfetch.py", "fitall", *map(str, range(za // 1024, zb // 1024 + 1))], check=True, env=dict(os.environ, PLANES="t3 t4"))
for k in ("sp", "t1", "t2", "t3", "t4", "t5", "pc", "ps"): box("fitall/" + k, (za // 2, ya // 2, xa // 2), ((zb - za) // 2, (yb - ya) // 2, (xb - xa) // 2), f"{out}/fit-{k}.u8")
print("fit", flush=True); N = []
for a in range(za // 256 * 256, zb, 256):
    p = hf_hub_download(R, f"ctdir/z{a:05d}-{a + 256:05d}.uwn.zst", repo_type="dataset", token=tok, local_dir=out + "/dl"); D = Z.ZstdDecompressor().stream_reader(open(p, "rb"), read_across_frames=True).read(); n = D.index(b"\n") + 1; h = D[:n].split(); V = np.frombuffer(D, np.uint8, offset=n).reshape(int(h[2]), 4, int(h[4]), int(h[5])); i, j = max(0, (za - a) // 8), min(int(h[2]), (zb - a) // 8); N.append(V[i:j, :, ya // 4:yb // 4, xa // 4:xb // 4].copy())
np.save(out + "/norm.npy", np.concatenate(N)); print("norms", flush=True); rows = [r for r in range(111) if r * 154 < zb and r * 154 + 192 > za]; T = []; have = None
for r in rows:
    k = r // 3
    if have != k:
        shutil.rmtree(out + "/pk", ignore_errors=True); snapshot_download(R, repo_type="dataset", token=tok, local_dir=out + "/pk", allow_patterns=[f"wsm3-tiles.zarr/*/c/{k}/*", "wsm3-tiles.zarr/zarr.json", "wsm3-tiles.zarr/*/zarr.json", f"wsm3-tiles.zarr/tiles/z{3 * k:03d}-*.tsv"]); have = k
    shutil.rmtree(out + "/u", ignore_errors=True); subprocess.run([UW, "unkeep", out + "/pk/wsm3-tiles.zarr", out + "/u", str(r), str(r + 1)], check=True, stdout=subprocess.DEVNULL); n = 0
    for l in open(glob.glob(out + "/u/*.tsv")[0]):
        w = l.split()
        if not w or not w[0].isdigit(): continue
        z, y, x = map(int, w[4:7]); f = f"{out}/u/t{int(w[0]):07d}.bin"
        if z < zb and z + 192 > za and y < yb and y + 192 > ya and x < xb and x + 192 > xa and os.path.exists(f): n += os.path.basename(f) not in os.listdir(out + "/t"); T.append(l); os.replace(f, out + "/t/" + os.path.basename(f))
    print("row", r, n, flush=True)
[shutil.rmtree(out + "/" + d, ignore_errors=True) for d in ("u", "pk", "dl")]; open(out + "/t/tiles.tsv", "w").writelines(["# idx gz gy gx oz oy ox\n"] + sorted(set(T), key=lambda l: int(l.split()[0]))); P = []
for k in range(37):   # the old crossings inside, z y x and number
    f = open(f"joined2/j{k}", "rb"); h = f.readline().split(); z0, nz, nt = map(int, h[1:4])
    if z0 >= zb or z0 + 8 * nz <= za: continue
    Rr = np.fromfile(f, "i8", nz * nt + 1); m = int(Rr[-1]); r = np.fromfile(f, "f4", m); no = np.fromfile(f, "i4", m)
    for q in range(nz):
        z = z0 + 8 * q
        if not (za <= z < zb) or (k and q < 4): continue   # (the seams' first rows come from the block before)
        a, b = Rr[q * nt], Rr[(q + 1) * nt]; t = np.repeat(np.arange(nt), np.diff(Rr[q * nt:(q + 1) * nt + 1])); th = 2 * np.pi * t / nt; y, x = (np.interp(z, U[:, 0], U[:, c]) for c in (1, 2)); y, x = y + r[a:b] * np.sin(th), x + r[a:b] * np.cos(th); g = (y >= ya) & (y < yb) & (x >= xa) & (x < xb); P.append(np.column_stack([np.full(g.sum(), z), y[g], x[g], no[a:b][g], t[g]]))
np.save(out + "/old.npy", np.concatenate(P).astype("f4")); print("BANDBOX", len(T), "tiles", sum(map(len, P)), "old crossings")
