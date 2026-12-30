"""onepiece.py LAY.npz O-pieces.npz RANK OUT: one trusted piece out of the laid sheet, for surfmap.py: OUT.lay.npz (its patches alone, turned so that its long side lies). onepiece.py fetch OUT RAWURL DIR L: the raw chunks its surface needs.
onepiece.py ahead K.geo.npz RAWURL DIR L: a slab's chunks before anything is laid, while the next slab is read: all within 16 cells of its patches' middles. On PHerc0332's test bed these are 788, all 763 of the first map among them and 766 of the second's 771; fetch then asks only for what is missing"""
import sys, os, numpy as np
if sys.argv[1] not in ("fetch", "ahead"):
    Z = np.load(sys.argv[1]); P = np.load(sys.argv[2]); r = int(sys.argv[3]); O = sys.argv[4]; k = np.argsort(-P["area"])[r]; m = P["piece"][Z["node"]] == k; U = Z["U"][m].astype("f8"); E = Z["E"][m]; w, n = np.unique(Z["whole"][m], return_counts=True); print(f"piece {r}: {P['area'][k]:.1f} cm2, {m.sum()} patches, parts of the layout {n[:4]}, over {np.ptp(Z['T'][m]):.2f} turns, height {np.ptp(Z['x'][m][:, 0]) * 18.724e-4:.2f} cm")
    np.savez(O + ".lay.npz", node=Z["node"][m], U=U.astype("f4"), E=E, x=Z["x"][m], T=Z["T"][m], slabs=Z["slabs"], at=Z["at"]); print("lies on", np.ptp(U, 0) * 18.724e-4, "cm")
else:
    import urllib.request as R, urllib.error; from concurrent.futures import ThreadPoolExecutor
    O, B, D, L = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]); os.makedirs(D, exist_ok=True); AH = sys.argv[1] == "ahead"; X = np.load(O)["c"].astype("f4") if AH else np.fromfile(O + ".xyz.f4", "f4").reshape(-1, 3); PAD = 16 if AH else 6; X = X[np.isfinite(X[:, 0])] * (2. / (1 << (L - 2))); q = lambda d: np.unique((np.maximum(X + d, 0).astype("i8") >> 7) @ np.array([1 << 20, 1 << 10, 1])); K = np.unique(np.concatenate([q(np.array(d, "f4")) for d in np.array(np.meshgrid(*[(-PAD, PAD)] * 3)).T.reshape(-1, 3)])); K = [(k >> 20, k >> 10 & 1023, k & 1023) for k in K.tolist()]
    def get(k):
        f = f"{D}/{k[0]}_{k[1]}_{k[2]}"
        if os.path.exists(f): return
        for _ in range(8):
            try: b = R.urlopen(f"{B}/{L}/{k[0]}/{k[1]}/{k[2]}", timeout=60).read(); break
            except urllib.error.HTTPError as e:
                if e.code in (403, 404): b = b""; break
            except OSError: pass
        else: raise SystemExit("chunk")
        g = f"{f}.{os.getpid()}.part"; open(g, "wb").write(b); os.replace(g, f)   # two may run side by side
    with ThreadPoolExecutor(32) as e: list(e.map(get, K))
    n = sum(os.path.getsize(f"{D}/{k[0]}_{k[1]}_{k[2]}") > 0 for k in K); print(len(K), "chunks,", n, "with something in them")
    if not AH and 2 * n < len(K): raise SystemExit("the scan's pieces are empty: a wrong address, or rawup.py never ran")   # PHerc0115, 30 December: the second pass was laid without a fibre's direction before anybody saw it
