"""units.py [uw]: the joint count of the slabs (tools/bench/p3/units.py) puts a slip right where it lies. Two made-up slabs of 21 flat sheets; in the first one the weak links over a crushed place count a turn too many in one cube of 256 cells, there are none over it in the cube above, and its solve counts wrong with them. The least cut goes through the crushed place. Units of several sheets on each other cannot do that: they cut through ten sound sheets along the face between the cubes (PHerc0358, z 7,168, 2026-12-26).
With max's uw (bin/uw, or the one named) the same twice, its least cuts instead of scipy's, and a made-up graph of units solved both ways to the same least sum.
Wanted: no link along a sheet left unmet. SHEETS=0, the units as they were, must fail it, else the test tests nothing"""
import os, sys, subprocess, tempfile, numpy as np
U = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/bench/p3/units.py"); LK = np.dtype([("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); NZ, NY, NS = 23, 32, 21; n = NZ * NY * NS   # patches of 16 cells, sheets 7 cells apart; the slabs lie 308 cells apart and share 64
z, y, s = (v.ravel() for v in np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NS), indexing="ij")); at = lambda z, y, s: (z * NY + y) * NS + s; bad = (0, 10)   # slab, and the sheet under the crushed place
def links(k, g, dz, dy, ds, w):
    e = np.zeros(g.sum(), LK); e["a"] = at(z, y, s)[g]; e["b"] = at(z + dz, y + dy, s + ds)[g]; e["k"] = ds; e["w"] = w
    if ds and k == bad[0]: c = s[g] == bad[1]; e["k"][c] = 2; e["w"][c] = .2 * w; e = e[~(c & (z[g] >= 16))]
    return e
def unmet(env):
    with tempfile.TemporaryDirectory() as D:
        E = []; open(D + "/slabs.txt", "w").write("0 0 0 1024 0 1024\n1 616 0 1024 0 1024\n")
        for k in (0, 1):
            e = np.concatenate([links(k, z < NZ - 1, 1, 0, 0, 1.), links(k, y < NY - 1, 0, 1, 0, 1.), links(k, s < NS - 1, 0, 0, 1, 1.)]); E.append(e)
            with open(f"{D}/{k}.g", "wb") as f: f.write(b"uwv1 %d %d\n" % (n, len(e)) + np.zeros(n, "i4").tobytes() + e.tobytes())
            np.zeros(n, "i4").tofile(f"{D}/{k}.s"); (s + ((k == bad[0]) & (s > bad[1]))).astype("i4").tofile(f"{D}/{k}.n"); np.savez(f"{D}/{k}.geo.npz", c=np.stack([z * 16 + 8, y * 16 + 8, s * 7 + 3], 1).astype("f4"), v=np.tile(np.float32([0, 0, 1]), (n, 1)), faces=np.ones(n, "i4"))
        o = z >= NZ - 4; np.savez(f"{D}/0.npz", oa=at(z, y, s)[o], ob=at(z - (NZ - 4), y, s)[o], ok=np.zeros(o.sum(), "i4"), oc=np.full(o.sum(), 9.))
        subprocess.run([sys.executable, "-W", "ignore", U, D, D + "/u", "0", "1"], check=True, stdout=subprocess.DEVNULL, cwd=D, env={**os.environ, **env}); c = np.fromfile(D + "/u.n", "i4").reshape(2, n); r = [(e["w"] * (c[k][e["b"]] - c[k][e["a"]] != e["k"]))[e["k"] == 0].sum() / e["w"][e["k"] == 0].sum() for k, e in enumerate(E)]; return float(max(r))
def both(uw):   # 4,000 units about a tree's worth of true offsets, 14,000 bonds, a sixth of them wrong, some units on their own: the least sum by uw and by scipy's cuts, and units that no bond holds left where they were
    os.environ["UW"] = uw; av, sys.argv = sys.argv, ["x"]; sys.path.insert(0, os.path.dirname(U)); cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as D:
        open(D + "/slabs.txt", "w").write("0 0 0 1024 0 1024\n"); os.chdir(D); import units as X; os.chdir(cwd)
    sys.argv = av; r = np.random.default_rng(5); n, e = 4000, 14000; true = r.integers(-3, 4, n); a = r.integers(0, n - 50, e); b = (a + r.integers(1, 60, e)) % (n - 50); m = true[b] - true[a] + np.where(r.random(e) < 1 / 6, r.integers(-3, 4, e), 0); V = X.merge(a.astype("i8"), b.astype("i8"), m.astype("i4"), np.round(r.exponential(300., e)) + 1); o = r.integers(-2, 3, n).astype("i8"); x = X.solve(V, n, o.copy(), True); X.UW = None; y = X.solve(V, n, o.copy(), True); c = [X.cost(v, V) for v in (o, x, y)]
    print(f"a made-up graph: {c[0]:.0f} -> by uw {c[1]:.0f}, by scipy {c[2]:.0f}"); assert abs(c[1] - c[2]) <= 1e-6 * V[3].sum() and (x[n - 50:] == o[n - 50:]).all(); return float(c[1])
def wound():   # links over the cut behind the centre, of scrolls wound either way: the sense read from them, and the same links called "along a sheet"
    av, sys.argv = sys.argv, ["x"]; sys.path.insert(0, os.path.dirname(U)); cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as D: open(D + "/slabs.txt", "w").write("0 0 0 1024 0 1024\n"); os.chdir(D); import joinslabs as J; os.chdir(cwd)
    sys.argv = av; r = np.random.default_rng(3); n, e = 2000, 9000; S = r.integers(0, 4096, n).astype("i4"); E = np.zeros(e, [("a", "i4"), ("b", "i4"), ("k", "i4"), ("w", "f4")]); E["a"], E["b"] = r.integers(0, n, e), r.integers(0, n, e); E["w"] = r.random(e) + 1; d = np.where(r.random(e) < .1, r.integers(-1, 2, e), 0); o = J.over(E, S)
    for s in (-1, 1): E["k"] = d + s * o; assert J.sense(E, S) == s and (J.net(E, S) == d).all()
    print(f"the winding's sense: {np.mean(o != 0):.2f} of the links go over the cut, read rightly for both")
if __name__ == "__main__":
    uw = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "bin/uw"); uw = uw if os.path.exists(uw) else None; os.environ.pop("UW", None)
    for env in [{}] + ([{"UW": uw}] if uw else []): env = {**env, **{k: "1" for k in ("AGREEW", "ALONGW", "SHAREW")}}; a, b = unmet(env), unmet({**env, "SHEETS": "0"}); print(f"{'by uw: ' if 'UW' in env else ''}links along a sheet left unmet: {a:.4f}; with units of several sheets {b:.4f}"); assert a == 0 and b > 0, "the count is mended through sound sheets"
    wound()
    if uw: both(uw)
    print("ok" if uw else "ok (no uw: scipy's cuts alone)")
