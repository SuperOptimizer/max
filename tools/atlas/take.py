"""take.py URL DIR DONE: on the machine that uploads: fetch the finished pieces that URL/list.txt names (NAME SIZE SHA256, tools/atlas/give.py on the other side), each checked against its hash; a piece whose name stands in DONE is left out. In parts of 8 MB, N (32) at a time: far apart, one connection gives .4 MB/s. One round; run again for more. Prints what came and how fast."""
import hashlib, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
U, D, G = sys.argv[1:4]; os.makedirs(D, exist_ok=True); done = set(open(G).read().split()) if os.path.exists(G) else set(); t0 = time.time(); B = 8 << 20
def part(a):
    n, k, e = a
    for t in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(U + "/" + n, headers={"Range": f"bytes={k}-{e - 1}"}), timeout=60) as r: b = r.read()
            if r.status == 206 and len(b) == e - k:
                f = os.open(f"{D}/{n}.tmp", os.O_WRONLY)
                try: os.pwrite(f, b, k)
                finally: os.close(f)
                return True
        except OSError: pass
        time.sleep(2 * 2 ** t)
    return False
def want(l):
    n, s, h = l.split(); f = D + "/" + n
    return not ("/" in n or n.startswith(".") or n in done or (os.path.exists(f) and os.path.getsize(f) == int(s) and hashlib.file_digest(open(f, "rb"), "sha256").hexdigest() == h))
L = [l for l in urllib.request.urlopen(U + "/list.txt", timeout=60).read().decode().splitlines() if want(l)]; got = 0; bad = 0
with ThreadPoolExecutor(int(os.environ.get("N", "32"))) as e:
    J = []
    for l in L:
        n, s, h = l.split(); s = int(s)
        with open(f"{D}/{n}.tmp", "wb") as o: o.truncate(s)
        J.append((n, s, h, [e.submit(part, (n, k, min(k + B, s))) for k in range(0, s, B)]))
    for n, s, h, q in J:
        f = f"{D}/{n}.tmp"
        if all([x.result() for x in q]) and hashlib.file_digest(open(f, "rb"), "sha256").hexdigest() == h: os.replace(f, D + "/" + n); got += s; print("got", n, s, flush=True)
        else: os.remove(f); bad += 1; print("FAILED", n, flush=True)
print("TAKEN %.0f MB, %.1f MB/s" % (got / 1e6, got / 1e6 / (time.time() - t0))); sys.exit(bad > 0)
