"""zones.py STRIP.xz GAPS.json PLACES.json OUTDIR [NAME ..]: where each place's ground is clear, for the joined use of two nets (docs/fibres.md, the damaged-crop test): slip.py's own rule for trusted ground (a number there, grade 3), asked at the middle of every cell of 8 voxels of the box with its rim of 16 (fresh.py's), packed bits, 1 clear. UM, COLS as in strip.py"""
import json, os, sys, time, numpy as np
from concurrent.futures import ProcessPoolExecutor
a = sys.argv; H = os.path.dirname(os.path.abspath(__file__)); src = open(H + "/slip.py", encoding="utf8").read()
def start():
    global number; sys.path.insert(0, H); import strip; strip.load(a[1], json.load(open(a[2]))["centre_line_z_y_x"]); g = dict(strip=strip, np=np, wrap=strip.wrap, tree=strip.tree, X=strip.X, T=strip.T, th=strip.th, NO=strip.NO, GR=strip.GR); exec(src[src.index("def number(Q)"):src.index("L = (.5, 1")], g); number = g["number"]
def one(p):
    t = time.time(); o = np.array(p["origin"]) - 16; n = (np.array(p["size"]) + 32 + 7) // 8; Q = np.stack(np.meshgrid(*[o[i] + 8 * np.arange(n[i]) + 3.5 for i in range(3)], indexing="ij"), -1).reshape(-1, 3); m = np.zeros(len(Q), bool)
    for s in range(0, len(Q), 60000): f, _, gr = number(Q[s:s + 60000]); m[s:s + 60000] = np.isfinite(f) & (gr == 3)
    np.savez_compressed(f"{a[4]}/{p['name']}.npz", n=n, m=np.packbits(m)); return p["name"], round(m.mean(), 3), round(time.time() - t)
if __name__ == "__main__":
    os.makedirs(a[4], exist_ok=True); P = [p for p in json.load(open(a[3])) if (len(a) < 6 or p["name"] in a[5:]) and not os.path.exists(f"{a[4]}/{p['name']}.npz")]
    with ProcessPoolExecutor(int(os.environ.get("JOBS", 3)), initializer=start) as e:
        for r in e.map(one, P): print(*r, flush=True)
