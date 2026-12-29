"""compact.py pack PREFIX NZ NY NX OUTDIR [CT] | check PREFIX NZ NY NX OUTDIR (unpacked in passing and compared with the files packed: fails if a byte differs) | unpack OUTDIR NAME NZ NY NX PREFIX: a slab kept with `uw vote --keep 1`, packed without loss (docs/wsm.md, "The whole scroll as pieces"): phase i8 (0 where no patch; steps along x), labels, links, slots, tables, and with CT the papyrus (the scan's mean 85 and over on a cell, a bit a cell). zstd; sums.txt: sha256 of each packed file"""
import sys, os, subprocess, hashlib, numpy as np
def run(src, out): subprocess.run(["zstd", "-q", "-f", "-9", "-T16", "-o", out, src] if src else ["zstd", "-q", "-f", "-9", "-T16", "-o", out], check=True)
if sys.argv[1] == "pack":
    P = sys.argv[2]; N = tuple(int(v) // 2 for v in sys.argv[3:6]); O = sys.argv[6]; CT = sys.argv[7] if len(sys.argv) > 7 else None; nm = os.path.basename(P); os.makedirs(O, exist_ok=True); phi = np.memmap(P + ".phi.i8", "i1", "r", shape=N); lab = np.memmap(P + ".lab.u8", "u1", "r", shape=N); pr = subprocess.Popen(["zstd", "-q", "-f", "-9", "-T16", "-o", f"{O}/{nm}.dphi.zst"], stdin=subprocess.PIPE)
    for z in range(N[0]): q = np.where(lab[z] > 0, phi[z], 0).astype("i1"); d = q.copy(); d[:, 1:] = q[:, 1:] - q[:, :-1]; pr.stdin.write(d.tobytes())
    pr.stdin.close(); assert pr.wait() == 0
    for e in ("lab.u8", "g", "s", "labt") + (("tsv",) if os.path.exists(P + ".tsv") else ()): run(f"{P}.{e}", f"{O}/{nm}.{e}.zst")
    if CT:
        c = np.memmap(CT, "u1", "r", shape=tuple(2 * v for v in N)); pr = subprocess.Popen(["zstd", "-q", "-f", "-9", "-T16", "-o", f"{O}/{nm}.pap.zst"], stdin=subprocess.PIPE)
        for z in range(N[0]): pr.stdin.write(np.packbits(c[2 * z:2 * z + 2].reshape(2, N[1], 2, N[2], 2).sum((0, 2, 4), dtype="u2") >= 85 * 8, axis=1).tobytes())
        pr.stdin.close(); assert pr.wait() == 0
    with open(f"{O}/{nm}.sums.txt", "w") as f:
        for e in ("dphi", "lab.u8", "g", "s", "labt") + (("tsv",) if os.path.exists(P + ".tsv") else ()) + (("pap",) if CT else ()): p = f"{O}/{nm}.{e}.zst"; f.write(f"{hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest()}  {os.path.basename(p)}  {os.path.getsize(p)}\n")
    print(open(f"{O}/{nm}.sums.txt").read(), end="")
elif sys.argv[1] == "check":
    P = sys.argv[2]; N = tuple(int(v) // 2 for v in sys.argv[3:6]); O = sys.argv[6]; nm = os.path.basename(P); names = []
    for l in open(f"{O}/{nm}.sums.txt"): h, f, _ = l.split(); names.append(f); assert hashlib.file_digest(open(f"{O}/{f}", "rb"), "sha256").hexdigest() == h, f
    E = ("lab.u8", "g", "s", "labt") + (("tsv",) if os.path.exists(P + ".tsv") else ()); assert all(f"{nm}.{e}.zst" in names for e in E + ("dphi",)), names
    for e in E:
        pr = subprocess.Popen(["zstd", "-q", "-d", "-c", f"{O}/{nm}.{e}.zst"], stdout=subprocess.PIPE)
        with open(f"{P}.{e}", "rb") as f:
            while True:
                a, b = f.read(1 << 24), pr.stdout.read(1 << 24); assert a == b, e
                if not a: break
        assert pr.wait() == 0
    phi, lab = (np.memmap(f"{P}.{e}", t, "r", shape=N) for e, t in (("phi.i8", "i1"), ("lab.u8", "u1"))); pr = subprocess.Popen(["zstd", "-q", "-d", "-c", f"{O}/{nm}.dphi.zst"], stdout=subprocess.PIPE)
    for z in range(N[0]): q = np.cumsum(np.frombuffer(pr.stdout.read(N[1] * N[2]), "i1").reshape(N[1:]), axis=1, dtype="i1"); assert (q == np.where(lab[z] > 0, phi[z], 0)).all(), f"phase, plane {z}"
    assert not pr.stdout.read(1) and pr.wait() == 0; print(nm, "packed files give back every byte")
else:
    O, nm = sys.argv[2:4]; N = tuple(int(v) // 2 for v in sys.argv[4:7]); P = sys.argv[7]
    for l in open(f"{O}/{nm}.sums.txt"): h, f, _ = l.split(); assert hashlib.file_digest(open(f"{O}/{f}", "rb"), "sha256").hexdigest() == h, f
    for e in ("lab.u8", "g", "s", "labt"): subprocess.run(["zstd", "-q", "-f", "-d", "-o", f"{P}.{e}", f"{O}/{nm}.{e}.zst"], check=True)
    pr = subprocess.Popen(["zstd", "-q", "-d", "-c", f"{O}/{nm}.dphi.zst"], stdout=subprocess.PIPE)
    with open(P + ".phi.i8", "wb") as f:
        for z in range(N[0]): f.write(np.cumsum(np.frombuffer(pr.stdout.read(N[1] * N[2]), "i1").reshape(N[1:]), axis=1, dtype="i1").tobytes())
    assert pr.wait() == 0
