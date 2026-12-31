"""uwalong.py UW DIR: papyrus the strip did not read takes its winding by its own sheet (uw fill --along). A made spiral, 10 cells a turn; in one sector a gap of 40 cells opens inside of turn 12, and turns 12 to 15 are not read there. A smooth field rises evenly
over gap and sheets and is wrong by up to two turns; the sheets, read at both ends, are not. Read papyrus must stay as it is. And uw walk must see the fault where it is and none where it is not."""
import os, subprocess, sys
import numpy as np, zstandard
U, D = os.path.abspath(sys.argv[1]), sys.argv[2]; os.makedirs(D + "/votes/s0", exist_ok=True); NZ, N, C, S = 64, 480, 240, -1; bad = 0
def uw(*a):
    r = subprocess.run([U, *map(str, a)], capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout[-500:] + r.stderr)
    return r.stdout
z, y, x = np.ogrid[:NZ, :N, :N]; dy, dx = y + .0 - C, x + .0 - C; th = np.arctan2(dy, dx) / (2 * np.pi); r = np.hypot(dy, dx); b = np.clip(1.4 * np.sin(np.pi * np.clip((th + .4) / .5, 0, 1)) ** 2, 0, 1) * (1 + .002 * z)   # the gap, over half a turn
W = np.where(r <= 110, r / 10, np.where(r <= 120 + 40 * b, (r + 440 * b) / (10 + 40 * b), (r - 40 * b) / 10)); W = np.broadcast_to(W, (NZ, N, N)); f = W - S * th; ph = f - np.rint(f); pap = (abs(ph) < .25) & (W > 3) & (W < 19); hid = pap & (W > 11.5) & (W < 15.5) & (np.broadcast_to(b, W.shape) > .1)
A = np.where(pap & ~hid, np.rint(W * 65536), -2 ** 31).astype("<i4"); A.tofile(D + "/a.w.i32"); open(D + "/line.txt", "w").write(f"0 {2 * C + .5} {2 * C + .5}\n2000 {2 * C + .5} {2 * C + .5}\n"); open(D + "/votes/slabs.tsv", "w").write(f"folder\tz\ty\tx\tnz\tny\tnx\ns0\t0\t0\t0\t{2 * NZ + 128}\t{2 * N}\t{2 * N}\n")
q = np.zeros((NZ + 64, N, N), "i2"); v = np.rint(ph * 254).astype("i2"); v[v == 0] = 1; q[:NZ] = np.where(pap, np.clip(v, -127, 127), 0); open(D + "/votes/s0/dphi.zst", "wb").write(zstandard.compress(np.diff(q, axis=2, prepend=0).astype("i1").tobytes())); open(D + "/votes/s0/pap.zst", "wb").write(zstandard.compress(np.packbits(pap, axis=2).tobytes()))
box = ("--org", "0,0,0", "--dim", f"{2 * NZ},{2 * N},{2 * N}"); e = {}
for a in (0, 1):
    o = uw("fill", D + "/a.w.i32", f"{D}/o{a}", *box, "--umb", D + "/line.txt", "--phase", D + "/votes", "--along", a); w = np.fromfile(f"{D}/o{a}.w.i32", "<i4").reshape(W.shape) / 65536; k = np.fromfile(f"{D}/o{a}.k.u8", "u1").reshape(W.shape); d = abs(w - W); e[a] = (d[hid] > .25).mean(); rd = d[pap & ~hid] > .1
    print("along", a, ": not read", int(hid.sum()), "off by over a quarter turn", round(e[a], 4), "; of kind 7", round((k[hid] == 7).mean(), 4), "; read cells moved", round(rd.mean(), 5)); print(*[l for l in o.split("\n") if l.startswith("uw along: of")], sep="\n")
    if a: g = hid & (k == 7); print("kind 7 off:", round((d[g] > .25).mean(), 4)); bad += g.sum() < .8 * hid.sum() or (d[g] > .1).mean() > .01 or (k[pap & ~hid] != 1).mean() > .02
    uw("pack", f"{D}/o{a}", f"{D}/v{a}", *box, "--last", 1); t = uw("walk", f"{D}/v{a}", D + "/line.txt", D + "/votes", "--every", 16); l = [l for l in t.split("\n") if l.startswith("all")][0]; print(l); s = float(l.split("|")[4].split()[0]); print("walk calls wrong", s); bad += abs(s - e[a]) > .02
# uw beyond --core: near the centre line kind 7 is no longer sure, and nothing else changes
uw("beyond", D + "/v1", D + "/line.txt", D + "/votes", "--core", 150); uw("unpack", D + "/v1", D + "/u1", *box); c = np.fromfile(D + "/u1.k.u8", "u1").reshape(W.shape) & 7; o = k & 7; near = np.broadcast_to(r < 150, W.shape) & (o == 7); print("--core 150: cells of kind 7 near the line", int(near.sum())); bad += not near.any() or (c[near] != 4).any() or (c[~near] != o[~near]).any()
bad += e[0] < .2 or e[1] > .02   # (the smooth field must be wrong here, or nothing is tried)
print("BAD" if bad else "good"); sys.exit(int(bad > 0))
