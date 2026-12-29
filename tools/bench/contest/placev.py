"""placev.py: where PHerc0358's old scan lies in its vctomo reconstruction: one block of 384 x 768 x 768 by coarse correlation (4 voxels), then 64-voxel pieces at full size; nothing above z 5,120 is fetched"""
import os, sys, time, subprocess, urllib.request, urllib.error, numpy as np
from concurrent.futures import ThreadPoolExecutor
U = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20261223203033-9.362um-1.2m-113keV-vctomo-pag1000-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0/"; Z = "/root/0358v/z2/"; os.makedirs(Z, exist_ok=True)
def rng(a):   # one range of a file, tried again when it stalls
    k, lo, hi, f = a
    for r in range(8):
        try:
            b = urllib.request.urlopen(urllib.request.Request(U + k, headers={"Range": f"bytes={lo}-{hi - 1}"}), timeout=20).read()
            if len(b) == hi - lo: os.pwrite(f, b, lo); return len(b)
        except Exception as e: err = e
        time.sleep(1 + r)
    raise SystemExit(f"{k} {lo}: {err}")
def size(k):
    for r in range(8):
        try: return int(urllib.request.urlopen(urllib.request.Request(U + k, method="HEAD"), timeout=20).headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return 0
        except Exception: pass
        time.sleep(1 + r)
    raise SystemExit(k)
def fetch(K, streams=32):   # whole files, in ranges of 32 MB, each named when it is whole
    K = [k for k in K if not os.path.exists(Z + k)]; s = time.time()
    with ThreadPoolExecutor(streams) as e:
        n = dict(zip(K, e.map(size, K))); F = {}
        for k in K:
            if n[k]: os.makedirs(os.path.dirname(Z + k), exist_ok=True); F[k] = os.open(Z + k + ".part", os.O_RDWR | os.O_CREAT | os.O_TRUNC); os.ftruncate(F[k], n[k])
        g = sum(e.map(rng, [(k, a, min(a + 2 ** 25, n[k]), F[k]) for k in F for a in range(0, n[k], 2 ** 25)]))
    for k, f in F.items(): os.close(f); os.rename(Z + k + ".part", Z + k)
    print(f"{len(F)} of {len(K)} files, {g / 1e9:.2f} GB in {time.time() - s:.0f} s", flush=True)
def box(z, o, n): f = "/dev/shm/pv.u8"; subprocess.check_call(["/root/bin/vcbox", z, *map(str, (*o, *n)), f, "16"]); b = np.fromfile(f, "u1").reshape(n); os.remove(f); return b
def match(A, B, m):   # A a block, B the other volume round the same numbers, m wider on every side
    d = lambda v: v[:v.shape[0] // 4 * 4, :v.shape[1] // 4 * 4, :v.shape[2] // 4 * 4].reshape(v.shape[0] // 4, 4, v.shape[1] // 4, 4, v.shape[2] // 4, 4).mean((1, 3, 5)); best = []
    for flip in (0, 1):
        a, b = d(A[::-1] if flip else A), d(B); a = a - a.mean(); b = b - b.mean(); s = b.shape; F = np.fft.irfftn(np.fft.rfftn(b) * np.conj(np.fft.rfftn(a, s)), s); w = np.fft.irfftn(np.fft.rfftn(b * b) * np.conj(np.fft.rfftn(np.ones(a.shape, "f4"), s)), s); t = tuple(p - q + 1 for p, q in zip(s, a.shape)); r = (F / np.sqrt(np.maximum(w, 1) * (a * a).sum()))[tuple(slice(0, v) for v in t)]; i = np.unravel_index(r.argmax(), r.shape); best.append((float(r.max()), flip, tuple(int(v) for v in np.array(i) * 4 - m))); print("coarse: r, turned over in z, shift z y x", best[-1])
    r, fl, sh = max(best); assert not fl; sh = np.array(sh); R = []
    for z in range(32, A.shape[0] - 96, 96):
        for y in range(48, A.shape[1] - 112, 160):
            for x in range(48, A.shape[1] - 112, 160):
                a = A[z:z + 64, y:y + 64, x:x + 64]; q = np.array([z, y, x]) + m + sh - 8
                if (q < 0).any() or a.std() < 8: continue
                b = B[q[0]:q[0] + 80, q[1]:q[1] + 80, q[2]:q[2] + 80]
                if b.shape != (80, 80, 80): continue
                a = a - a.mean(); b = b - b.mean(); F = np.fft.irfftn(np.fft.rfftn(b) * np.conj(np.fft.rfftn(a, b.shape)), b.shape)[:17, :17, :17]; i = np.array(np.unravel_index(F.argmax(), F.shape)); s = b[i[0]:i[0] + 64, i[1]:i[1] + 64, i[2]:i[2] + 64]; c = np.corrcoef(a.ravel(), s.ravel())[0, 1]
                if (i == 0).any() or (i == 16).any(): continue
                e = [0.5 * (F[tuple(i - u)] - F[tuple(i + u)]) / (F[tuple(i - u)] - 2 * F[tuple(i)] + F[tuple(i + u)]) for u in np.eye(3, dtype=int)]; R.append((z, y, x, *(sh + i - 8 + e), c))
    R = np.array(R); print(len(R), "pieces, r", np.percentile(R[:, 6], [10, 50, 90]).round(3)); G = R[R[:, 6] > .5]; print("shift z y x: median", np.median(G[:, 3:6], 0).round(2), "10 90 %", np.percentile(G[:, 3:6], [10, 90], axis=0).round(2).tolist())
    M = np.c_[G[:, :3] + 32, np.ones(len(G))]; c, *_ = np.linalg.lstsq(M, G[:, 3:6], rcond=None); print("shift by place, voxels a 1000 voxels (rows z y x)", (c[:3] * 1000).round(2).tolist(), "left", np.abs(G[:, 3:6] - M @ c).mean(0).round(2))
if __name__ == "__main__":
    o = np.array([4294, 2754, 3206]); n = np.array([384, 768, 768]); m = np.array([300, 48, 48]); lo, hi = o - m, o + n + m; Q = 1024
    K = ["zarr.json"] + [f"c/{a}/{b}/{c}" for a in range(lo[0] // Q, (hi[0] - 1) // Q + 1) for b in range(lo[1] // Q, (hi[1] - 1) // Q + 1) for c in range(lo[2] // Q, (hi[2] - 1) // Q + 1)]; print(K)
    fetch(K)
    A = box("/root/0358/w/z2/", o, tuple(n)).astype("f4"); B = box(Z, lo, tuple(hi - lo)).astype("f4"); print("means", A.mean(), B.mean(), "zero", (A == 0).mean(), (B == 0).mean())
    match(A, B, m)
