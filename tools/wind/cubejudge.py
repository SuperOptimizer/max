"""cubejudge.py tiles CKPT BOX.u8 NZ NY NX OUT --side S --um UM --at FILE --tile R [--minfg 0 ..]: synth's 9.6 um cube net in the place of `bignet tiles --at` for judge.py (BIGNET="python|THIS"): for every window (its middle in the box's voxels, a line of FILE) one tile of 192 voxels of the scan about the same middle, moved inwards where the box ends, and of its answer the window's own R voxels, in cells of 2.
CUBE: synth's out/cube. BLANK=1: what lies outside the window is blanked, so that the net sees no more than bignet does. CUBE_ARGS: more for cube tiles. GPURUN: a command before cube (the laptop's lock)."""
import os, subprocess, sys, numpy as np
a = sys.argv[2:]; ck, box, n, out = a[0], a[1], [int(v) for v in a[2:5]], a[5]; o = dict(zip(a[6::2], a[7::2])); R = int(o["--tile"]); S = 192; C = np.loadtxt(o["--at"], dtype=int, ndmin=2); V = np.memmap(box, "u1", "r", shape=tuple(n)); W = np.zeros((len(C), S, S, S), "u1"); st = []
assert R <= S, "a window wider than the net's"
for i, c in enumerate(C):
    lo = c - R // 2; s = np.array([min(max((lo[k] - (S - R) // 2), 0), n[k] - S) for k in range(3)]); s += (lo - s) % 2; s = np.where(s + S > n, s - 2, s); assert (s >= 0).all() and (s + S <= n).all() and (lo >= s).all() and (lo + R <= s + S).all(), (c, s)
    w = np.asarray(V[s[0]:s[0] + S, s[1]:s[1] + S, s[2]:s[2] + S]).copy(); st.append((lo - s) // 2)
    if os.environ.get("BLANK"): m = np.zeros((S,) * 3, bool); b = lo - s; m[b[0]:b[0] + R, b[1]:b[1] + R, b[2]:b[2] + R] = True; w[~m] = 0
    W[i] = w
T = out + "/cube"; os.makedirs(T, exist_ok=True); W.tofile(T + "/stack.u8")
q = subprocess.run([*os.environ.get("GPURUN", "").split(), os.environ["CUBE"], "tiles", ck, T + "/stack.u8", str(len(C) * S), str(S), str(S), T, "--side", str(S), "--overlap", "0", "--minfg", "0", *os.environ.get("CUBE_ARGS", "").split()], capture_output=True, text=True, stdin=subprocess.DEVNULL)
if q.returncode: sys.exit(q.stdout[-400:] + q.stderr[-600:])
F = sorted(f for f in os.listdir(T) if f.startswith("t") and f.endswith(".bin")); assert len(F) == len(C), (len(F), len(C)); h = S // 2; r = R // 2
for i, (f, b) in enumerate(zip(F, st)): v = np.fromfile(f"{T}/{f}", "<i2", h ** 3).reshape(h, h, h); v[b[0]:b[0] + r, b[1]:b[1] + r, b[2]:b[2] + r].astype("<i2").tofile(f"{out}/t{i:07d}.bin"); os.remove(f"{T}/{f}")
os.remove(T + "/stack.u8")
