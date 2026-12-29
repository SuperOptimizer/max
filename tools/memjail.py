"""memjail.py GB [ROUNDS (1)]: (a rented machine with bad memory, 2026-12-25) fills GB of free memory with patterns, reads them back, and keeps the 4 KB pages that answer wrongly for itself, so that no other program gets them; the rest is given back. Its last line:
"holding N pages"; it stays alive while N > 0. It sees only memory that is free when it runs. tools/memgap.sh runs it while the trainer is down"""
import ctypes, mmap, sys, time
import numpy as np
libc = ctypes.CDLL(None); n = int(float(sys.argv[1]) * 2**30) // 2**21 * 2**21; m = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS); a = np.frombuffer(m, np.uint64); C = 2**21 // 8; bad = {}; t = time.time()
r = np.random.default_rng(1).integers(0, 2**64, C, dtype=np.uint64)
for k, pat in enumerate((r, ~r, r[::-1].copy()) * int(sys.argv[2] if len(sys.argv) > 2 else 1)):
    for i in range(0, len(a), C): a[i:i + C] = pat
    for i in range(0, len(a), C):
        if not np.array_equal(a[i:i + C], pat):
            w = np.flatnonzero(a[i:i + C] != pat); print(f"pattern {k}: {len(w)} words wrong, e.g. {int(a[i + w[0]]):016x} for {int(pat[w[0]]):016x}", flush=True)
            for p in np.unique((i + w) // 512): bad.setdefault(int(p), []).append(k)
    print(f"pattern {k} done, {len(bad)} bad pages, {time.time() - t:.0f} s", flush=True)
base = a.__array_interface__["data"][0]; p = 0
for b in sorted(bad) + [len(a) // 512]:
    if b > p: libc.madvise(ctypes.c_void_p(base + p * 4096), ctypes.c_size_t((b - p) * 4096), 4)
    p = b + 1
for b in bad: libc.mlock(ctypes.c_void_p(base + b * 4096), ctypes.c_size_t(4096))
print("holding", len(bad), "pages", flush=True)
while bad: time.sleep(3600)
