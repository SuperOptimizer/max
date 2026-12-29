"""lab9.py OUT LIST [--procs 40] | OUT --watch BOXES --count N [--procs 6]: the boxes of the 2.4 um winding net for a net that works at 9.6 um: labels in their cells of 9.6 um and the picture averaged to the same cells, one NAME.npz each.
LIST: boxes as `bignet --mix` reads them, a folder or a .syn a line. --watch: a running stream.py's boxes, each marked used once it is taken, till N are there.
In the .npz: ct u8, ph int16 (turn x 512 less the middle one of the box, -32768: not known; the count's sign and beginning are free from box to box), see u8 (0 to 255, how sure; under 32 our net does not learn from it), m u8 (bit 0: papyrus), each [z y x] of cells; txt: the box's own text (docs/formats.md of synth).
Private: the lists and the texts name prize scrolls. Everything was cut below the bars."""
import os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
SY = os.environ.get("SYNTH", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../synth")); TMP = os.environ.get("TMPBOX", "/dev/shm/lab9")
def one(b, out, nm=None):
    nm = nm or os.path.basename(b).removesuffix(".syn"); o = f"{out}/{nm}.npz"
    if os.path.exists(o): return 0
    d = None
    try:
        if b.endswith(".syn"):
            d = tempfile.mkdtemp(dir=TMP); q = subprocess.run([SY + "/out/boxpack", "open", b, d + "/b"], capture_output=True, text=True)
            if q.returncode: return f"{b}: {q.stderr[-200:]}"
            b = d + "/b"
        t = open(b + "/box.txt").read(); h = dict(l.split(" ", 1) for l in t.splitlines() if " " in l); n = [int(x) for x in h["n"].split()]; c = int(h["cell"]); m = [x // c for x in n]
        P = np.memmap(b + "/ct.u8", "u1", "r", shape=tuple(n)); ct = np.stack([np.asarray(P[z:z + c]).reshape(c, m[1], c, m[2], c).mean((0, 2, 4), dtype="f4") for z in range(0, n[0], c)]); T = np.fromfile(b + "/ph.f32", "<f4").reshape(m); k = np.isfinite(T) & (T > -5e5)
        if not k.any(): return f"{b}: no turn known"
        T = np.where(k, T - np.rint(np.median(T[k])), 0); 
        if np.abs(T).max() > 63: return f"{b}: over 63 turns"
        g = lambda f: np.fromfile(f"{b}/{f}.u8", "u1").reshape(m); ph = np.where(k, np.rint(T * 512), -32768).astype("i2"); np.savez_compressed(o + ".part.npz", ct=np.rint(ct).astype("u1"), ph=ph, see=g("see"), m=g("m"), txt=np.array(t)); os.replace(o + ".part.npz", o); return 1
    except Exception as e: return f"{b}: {type(e).__name__} {e}"
    finally:
        if d: shutil.rmtree(d, ignore_errors=True)
def main(a):
    o = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    out = a[0]; os.makedirs(out, exist_ok=True); os.makedirs(TMP, exist_ok=True); t0 = time.time(); bad = []
    with ProcessPoolExecutor(o("--procs", 40)) as e:
        if "--watch" not in a:
            L = sorted({l.split()[0] for l in open(a[1]) if l.strip()}); n = 0
            for i, r in enumerate(e.map(one, L, [out] * len(L), chunksize=4)):
                n += r in (0, 1); bad += [r] if isinstance(r, str) else []
                if i % 500 == 499: print(i + 1, "of", len(L), f"{time.time() - t0:.0f} s", flush=True)
        else:
            W, N, J, n = o("--watch", ""), o("--count", 400), {}, 0
            while n < N:
                for f in os.listdir(W):
                    b = f"{W}/{f}"
                    if b not in J and os.path.exists(b + "/box.txt") and not os.path.exists(b + "/done"): J[b] = e.submit(one, b, out, f)
                for b in [b for b, j in J.items() if j is not None and j.done()]: r = J[b].result(); J[b] = None; n += r in (0, 1); bad += [r] if isinstance(r, str) else []; open(b + "/done", "w").close()
                time.sleep(.5)
    print(n, "boxes,", sum(os.path.getsize(f"{out}/{f}") for f in os.listdir(out)) / 1e9, "GB,", f"{time.time() - t0:.0f} s;", len(bad), "left out", *bad[:5], sep=" ")
if __name__ == "__main__": main(sys.argv[1:])
