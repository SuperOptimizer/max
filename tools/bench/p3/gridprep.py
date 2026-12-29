"""gridprep.py DIR UMB.txt TOKENFILE | gridprep.py tiles DIR P TILEDIR: how many shifted grids does a vote need (docs/wsm.md, "Where the hours went")? The eight drawn boxes of slab 0 (seed 1225, slabjudge.py) made again at home: CT from the public scan, sheet directions from the private set, as slabjudge.py cut; tiles: links of grid P's tiles that touch a box, their places in its frame (192 added), and of what faults.py looks within (fit-sp, from all grids' tiles, once the last is there)"""
import sys, os, glob, urllib.request, numpy as np
from concurrent.futures import ThreadPoolExecutor
B = (480, 640, 640); Z0, Y0, X0 = 11944, 2688, 704; BX = [(12016, 5232, 5584), (12016, 7952, 4496), (12016, 5488, 8088), (12016, 4912, 4448), (12016, 6048, 4296), (12016, 4984, 6352), (12016, 3608, 7816), (12016, 6816, 5360)]
if sys.argv[1] == "tiles":
    D, p, T = sys.argv[2:5]; c = [0] * 8; L = [l.split() for g in glob.glob(T + "/tiles*.tsv") for l in open(g) if l[0].isdigit()]
    for i, b in enumerate(BX):
        d = f"{D}/k{i}/p{p}"; os.makedirs(d, exist_ok=True); o = [b[0] - Z0, b[1] - Y0, b[2] - X0]; out = []
        for w in L:
            q = [int(v) - a for v, a in zip(w[4:7], o)]; f = f"t{int(w[0]):07d}.bin"
            if all(8 - 192 < a < m - 8 for a, m in zip(q, B)) and os.path.exists(f"{T}/{f}"): out.append("\t".join(w[:4] + [str(a + 192) for a in q] + w[7:])); os.path.exists(f"{d}/{f}") or os.link(f"{T}/{f}", f"{d}/{f}"); c[i] += 1
        open(d + "/tiles.tsv", "w").write("\n".join(out) + "\n")
    print(p, "tiles a box", c)
elif sys.argv[1] == "spacing":
    from scipy.ndimage import uniform_filter
    for i in range(8):
        d = f"{sys.argv[2]}/k{i}"; n = (30 + 26, 40 + 26, 40 + 26); den, wt = np.zeros(n, "f4"), np.zeros(n, "f4")
        for t in glob.glob(d + "/p[0-3]/tiles.tsv"):
            for w in (l.split() for l in open(t)):
                b = np.fromfile(f"{os.path.dirname(t)}/t{int(w[0]):07d}.bin", "u1"); m = 96; ph = b[:2 * m ** 3].view("i2").reshape(m, m, m).astype("f4") / 2048; g = np.sqrt(sum(np.gradient(ph, axis=k) ** 2 for k in range(3))) / 2; pp = b[3 * m ** 3:4 * m ** 3].reshape(m, m, m) > 0 if len(b) >= 4 * m ** 3 else b[2 * m ** 3:3 * m ** 3].reshape(m, m, m) > 40; u = pp * (g < .3); r = lambda v: v.reshape(12, 8, 12, 8, 12, 8).sum((1, 3, 5)); o = [int(v) // 16 for v in w[4:7]]; e = tuple(slice(v, v + 12) for v in o); den[e] += r(u * g); wt[e] += r(u * 1.)
        q = uniform_filter(den, 3) / np.maximum(uniform_filter(wt, 3), 1e-3); sp = np.where(q > 1e-3, np.clip(4 * 3 ** -.5 / np.maximum(q, 1e-3), 0, 255), 0).astype("u1"); g = np.meshgrid(*[(np.arange(m // 2) * 2 + 192) // 16 for m in B], indexing="ij"); sp[tuple(g)].tofile(d + "/fit-sp.u8"); print(i, "sheets apart, voxels, 10 50 90 %", (np.percentile(sp[sp > 0], [10, 50, 90]) / (4 * 3 ** -.5)).round(1), flush=True)
else:
    D, UMB, TOK = sys.argv[1:4]; U = np.loadtxt(UMB); import io, zstandard; from huggingface_hub import hf_hub_download; URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercParis3/volumes/20260427095331-2.400um-0.2m-78keV-masked.zarr/2"; V = {}
    for a in range(BX[0][0] // 256 * 256, BX[0][0] + B[0], 256):
        s = zstandard.ZstdDecompressor().stream_reader(open(hf_hub_download(os.environ["VOTES_REPO"], f"ctdir/z{a:05d}-{a + 256:05d}.uwn.zst", repo_type="dataset", token=open(TOK).read().strip(), local_dir=D + "/dl"), "rb"), read_across_frames=True).read(); n = s.index(b"\n") + 1; h = s[:n].split(); V[a] = np.frombuffer(s, "u1", offset=n).reshape(int(h[2]), 4, int(h[4]), int(h[5])); print("directions", a, V[a].shape, flush=True)
    N = np.concatenate([V[a] for a in sorted(V)]); za = min(V)
    for i, b in enumerate(BX):
        d = f"{D}/k{i}"; os.makedirs(d, exist_ok=True); ct = np.zeros(B, "u1")
        def one(k):
            for _ in range(8):
                try: q = urllib.request.urlopen(f"{URL}/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(); break
                except urllib.error.HTTPError as e:
                    if e.code in (403, 404): return
                except OSError: pass
            else: raise SystemExit("chunk")
            if len(q) != 128 ** 3: return
            o = np.array(k) * 128; lo = np.array(b); hi = lo + B; s, t = np.maximum(o, lo), np.minimum(o + 128, hi); ct[tuple(slice(p - r, q_ - r) for p, q_, r in zip(s, t, lo))] = np.frombuffer(q, "u1").reshape(128, 128, 128)[tuple(slice(p - r, q_ - r) for p, q_, r in zip(s, t, o))]
        with ThreadPoolExecutor(12) as e: list(e.map(one, [(z, y, x) for z in range(b[0] // 128, (b[0] + B[0] - 1) // 128 + 1) for y in range(b[1] // 128, (b[1] + 639) // 128 + 1) for x in range(b[2] // 128, (b[2] + 639) // 128 + 1)]))
        ct.tofile(d + "/ct.u8"); np.save(d + "/norm.npy", N[(b[0] - za) // 8:(b[0] + B[0] - za) // 8, :, b[1] // 4:b[1] // 4 + 160, b[2] // 4:b[2] // 4 + 160]); c = [np.interp(v, U[:, 0], U[:, j]) for v in (b[0], b[0] + B[0]) for j in (1, 2)]; open(d + "/box.txt", "w").write(" ".join(f"{a} {a + m}" for a, m in zip(b, B)) + "\n" + " ".join(f"{v:.2f}" for v in c) + "\n")
        for t, v in (("t1", 85), ("t2", 85), ("t3", 128), ("t4", 128), ("t5", 128)): np.full(tuple(m // 2 for m in B), v, "u1").tofile(f"{d}/fit-{t}.u8")
        print("box", i, "mean", round(float(ct.mean()), 1), "papyrus", round(float((ct > 85).mean()), 3), flush=True)
