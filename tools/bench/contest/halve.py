"""halve.py SCROLLDIR OUT: beside whole9.py: each slab's box of the scan, as long as it lies in memory (/dev/shm/SCROLL/ct<K>.u8), as the chunks lay.sh reads (OUT/z_y_x: every second voxel by the mean of 8, 128^3, only where the papyrus mask, widened by 32 voxels, has something): for a reconstruction of which the bucket has no plain copy. A chunk over the border of two slabs is filled from both. OUT/<K>.done"""
import sys, os, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
D, O = sys.argv[1:3]; os.chdir(D); SHM = os.environ.get("SHM", "/dev/shm/" + os.path.basename(os.getcwd())); os.makedirs(O, exist_ok=True); T = {int(l.split()[0]): list(map(int, l.split()[1:])) for l in open("slabs.txt")}; HC = 710; C = 256
f = open("mask.bin", "rb"); h = f.readline().split(); f16 = int(h[1]); M = np.frombuffer(f.read(), "u1").reshape([int(v) for v in h[2:5]]); r = C // f16; from scipy.ndimage import maximum_filter; M = maximum_filter(M, 5); P = np.pad(M, [(0, -s % r) for s in M.shape]); want = P.reshape(P.shape[0] // r, r, P.shape[1] // r, r, P.shape[2] // r, r).max((1, 3, 5)) > 0
def slab(k):
    z, y, ny, x, nx = T[k]; c = np.memmap(f"{SHM}/ct{k}.u8", "u1", "r", shape=(HC, ny, nx)); t = time.time(); FD = {}
    P = []; p = 0
    while p < HC: q = min(HC, p + 16, ((z + p) // C + 1) * C - z); P.append((p, q)); p = q
    for cz in range(z // C, (z + HC - 1) // C + 1):
        for a in range(y // C, (y + ny - 1) // C + 1):
            for b in range(x // C, (x + nx - 1) // C + 1):
                if cz < want.shape[0] and a < want.shape[1] and b < want.shape[2] and want[cz, a, b]: FD[cz, a, b] = os.open(f"{O}/{cz}_{a}_{b}", os.O_RDWR | os.O_CREAT, 0o644); os.ftruncate(FD[cz, a, b], 1 << 21)
    def part(v):   # planes v[0] .. v[1] - 1 of the box, all inside one row of chunks
        p = v[0]; q = c[p:v[1]]; n = len(q) // 2; q = ((q.reshape(n, 2, ny // 2, 2, nx // 2, 2).sum((1, 3, 5), dtype="u2") + 4) >> 3).astype("u1"); Z = (z + p) // 2; cz = Z // 128; y0, x0 = y // 2, x // 2; Y0, X0 = y0 // 128, x0 // 128; Y1, X1 = -(-(y0 + ny // 2) // 128), -(-(x0 + nx // 2) // 128); B = np.zeros((n, (Y1 - Y0) * 128, (X1 - X0) * 128), "u1"); B[:, y0 - Y0 * 128:y0 - Y0 * 128 + ny // 2, x0 - X0 * 128:x0 - X0 * 128 + nx // 2] = q
        for a in range(Y0, Y1):
            for b in range(X0, X1):
                if (cz, a, b) in FD: os.pwrite(FD[cz, a, b], B[:, (a - Y0) * 128:(a - Y0 + 1) * 128, (b - X0) * 128:(b - X0 + 1) * 128].tobytes(), (Z - cz * 128) * 16384)
    with ThreadPoolExecutor(10) as ex: list(ex.map(part, P))
    [os.close(v) for v in FD.values()]; open(f"{O}/{k}.done", "w").close(); print(time.strftime("%X", time.gmtime()), "slab", k, len(FD), "chunks", round(time.time() - t), "s", flush=True)
if __name__ == "__main__":
    while True:
        left = [k for k in T if not os.path.exists(f"{O}/{k}.done")]
        if not left: print("HALVE DONE", flush=True); break
        for k in left:
            if os.path.exists(f"{SHM}/ct{k}.u8"): slab(k)
        time.sleep(5)
