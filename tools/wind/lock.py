"""lock.py: a failed idea, kept for its figures (docs/wind.md, "What the small-set test said"). Stands in for bignet in judge.py and v3box.py check (BIGNET="python|tools/wind/lock.py", REAL=out/bignet, SIGUM=75): asks the net, then draws its turns onto its own sheet lines: where the lines (band) lie off whole turns, the difference, pooled over SIGUM um and laid smoothly by least squares, is added"""
import os, subprocess, sys
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import dctn, idctn
def lay(gz, gy, gx, w):   # least squares field from wrapped steps with weights (preconditioned CG, cosine transform)
    n = gz.shape[0] + 1; sh = (n,) * 3; g = (gz, gy, gx); W = w
    def div(q):
        o = np.zeros(sh)
        for a in range(3): p = [(0, 0)] * 3; p[a] = (1, 1); o -= np.diff(np.pad(q[a], p), axis=a)
        return o
    k = 2 - 2 * np.cos(np.pi * np.arange(n) / n); L = k[:, None, None] + k[:, None] + k; L[0, 0, 0] = 1
    def M(r): d = dctn(r, norm="ortho") / L; d[0, 0, 0] = 0; return idctn(d, norm="ortho")
    y = np.zeros(sh); r = div([W[a] * g[a] for a in range(3)]); z = M(r); q = z.copy(); rz = (r * z).sum()
    for _ in range(40):
        if rz < 1e-12: break
        A = div([W[a] * np.diff(q, axis=a) for a in range(3)]); al = rz / (q * A).sum(); y += al * q; r -= al * A; z = M(r); rn = (r * z).sum(); q = z + rn / rz * q; rz = rn
    return y
def correct(T, b, sig, rounds=2):
    h = T.shape[0]; s = max(int(sig // 2), 1) if h % 2 == 0 else 1; s = 2 if s >= 2 else 1; U = T.astype("f8")
    for _ in range(rounds):
        z = gaussian_filter(b * np.cos(2 * np.pi * U), sig) - 1j * gaussian_filter(b * np.sin(2 * np.pi * U), sig); m = gaussian_filter(b, sig); z = z[s // 2::s, s // 2::s, s // 2::s]; m = m[s // 2::s, s // 2::s, s // 2::s]
        G, W = [], []
        for a in range(3): A = np.take(z, range(1, z.shape[a]), a); B = np.take(z, range(z.shape[a] - 1), a); p = A * np.conj(B); G.append(np.angle(p) / (2 * np.pi)); W.append(np.abs(p) / (np.take(m, range(1, z.shape[a]), a) + 1e-3) + 1e-5)
        d = lay(*G, W); c = np.angle((z * np.exp(-2j * np.pi * d)).sum()) / (2 * np.pi); d = d + c
        if s > 1: d = np.repeat(np.repeat(np.repeat(d, s, 0), s, 1), s, 2); d = gaussian_filter(d, s * .7)
        U = U + d
    return U
def one(f, h, sig): v = np.fromfile(f, "u1"); t = v[:2 * h ** 3].view("<i2").reshape(h, h, h) / 2048.; b = v[2 * h ** 3:3 * h ** 3].reshape(h, h, h) / 255.; o = correct(t, b, sig); k = np.clip(np.round(o * 2048), -32767, 32767).astype("<i2"); open(f, "wb").write(k.tobytes() + v[2 * h ** 3:].tobytes())
if __name__ == "__main__":
    a = sys.argv; sig = float(os.environ["SIGUM"]); r = subprocess.run([*os.environ.get("LOCK","").split(), os.environ["REAL"], *a[1:]], capture_output=True, text=True, cwd=os.environ.get("SYNTH"))
    if r.returncode: sys.stderr.write(r.stdout[-500:] + r.stderr[-800:]); sys.exit(r.returncode)
    T, R = a[7], int(a[a.index("--tile") + 1]); ce = int(a[a.index("--cells") + 1]) if "--cells" in a else 2; h = R // ce; sig = sig / (ce * float(a[a.index("--um") + 1]))
    if sig > 0:
        from concurrent.futures import ProcessPoolExecutor
        F = [T + "/" + f for f in sorted(os.listdir(T)) if f.endswith(".bin")]
        with ProcessPoolExecutor(min(6, len(F))) as e: list(e.map(one, F, [h] * len(F), [sig] * len(F)))
