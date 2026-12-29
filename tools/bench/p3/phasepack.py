"""phasepack.py pack HOME K NY NX | unpack DIR K NY NX: a packed slab's phase for the way home, without loss: K.dphi.zst (compact.py: steps along x, bytes) less the plane below, byte by byte: K.pphi.zst, a quarter smaller. pack reads its own file back and compares, then writes K.out.txt: what goes home (hash, name, size; K.sums.txt with the phase replaced, the papyrus and the grit). unpack gives K.dphi.zst back (its bytes unpacked are the same; checked by the hash in K.pphi.txt)"""
import sys, os, subprocess, hashlib, numpy as np
H, k = sys.argv[2:4]; pl = int(sys.argv[4]) // 2 * (int(sys.argv[5]) // 2); n = 372; sha = lambda f: hashlib.file_digest(open(f, "rb"), "sha256").hexdigest()
rd = lambda f: subprocess.Popen(["zstd", "-q", "-d", "-c", f], stdout=subprocess.PIPE); wr = lambda f: subprocess.Popen(["zstd", "-q", "-f", "-9", "-T8", "-o", f], stdin=subprocess.PIPE)
def go(src, dst, back):   # -> hash of the steps' bytes
    i, o = rd(src), wr(dst) if dst else None; last = np.zeros(pl, "u1"); h = hashlib.sha256()
    for _ in range(n):
        a = np.frombuffer(i.stdout.read(pl), "u1"); assert len(a) == pl; b = a + last if back else a - last; last = b if back else a; h.update((b if back else a).tobytes()); o and o.stdin.write(b.tobytes())
    assert not i.stdout.read(1) and i.wait() == 0
    if o: o.stdin.close(); assert o.wait() == 0
    return h.hexdigest()
if sys.argv[1] == "pack":
    a = go(f"{H}/{k}.dphi.zst", f"{H}/{k}.pphi.zst", False); assert go(f"{H}/{k}.pphi.zst", None, True) == a; open(f"{H}/{k}.pphi.txt", "w").write(a + "\n"); L = [l.split() for l in open(f"{H}/{k}.sums.txt")]; F = [f for _, f, _ in L if ".dphi." not in f] + [f"{k}.{e}" for e in ("pphi.txt", "pap.zst", "grit.npy", "pphi.zst") if os.path.exists(f"{H}/{k}.{e}")]
    for h, f, _ in L: assert ".dphi." in f or sha(f"{H}/{f}") == h, f
    F.sort(key=lambda f: os.path.getsize(f"{H}/{f}")); open(f"{H}/{k}.out.part", "w").write("".join(f"{sha(f'{H}/{f}')} {f} {os.path.getsize(f'{H}/{f}')}\n" for f in F)); os.replace(f"{H}/{k}.out.part", f"{H}/{k}.out.txt"); print(k, "out", sum(os.path.getsize(f"{H}/{f}") for f in F) / 1e9, "GB, phase", os.path.getsize(f"{H}/{k}.pphi.zst") / os.path.getsize(f"{H}/{k}.dphi.zst"), flush=True)
else: assert go(f"{H}/{k}.pphi.zst", f"{H}/{k}.dphi.zst", True) == open(f"{H}/{k}.pphi.txt").read().strip(); print(k, "phase back")
