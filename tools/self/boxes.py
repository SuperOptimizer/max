"""boxes.py N OUT [--side 256] [--seed 1] SCROLL/SCAN...: N boxes a scan for the self-taught mode of first24 (--self), drawn by lot among the places data/forbidden.tsv leaves free for `ink`, as small zarrs of their own under OUT (chunks
as stored) with OUT/list.txt (first24's block lines, no labels) and OUT/regions.tsv (what the prize asks for: scroll, scan, voxel size, corners at level 0). SCAN: the 14 digits of a volcomp copy on dl.ash2txt.org. A box is taken if at
least 7 of 8 of its 128^3 chunks hold scan."""
import json, os, random, re, struct, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/.."); import forbid
B = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/"; C = 128; NO = 2 ** 64 - 1
T = [0] * 256
for i in range(256):
    c = i
    for _ in range(8): c = c >> 1 ^ (0x82f63b78 if c & 1 else 0)
    T[i] = c
def crc32c(b):
    c = 0xffffffff
    for x in b: c = T[(c ^ x) & 255] ^ c >> 8
    return c ^ 0xffffffff
def get(u, a=None, n=None):
    h = {"User-Agent": "zarr-fetch"}
    if a is not None: h["Range"] = f"bytes={a}-{a + n - 1}" if a >= 0 else f"bytes={a}"
    for t in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + u, headers=h), timeout=60) as r:
                b = r.read()
                if n is None or len(b) == n: return b
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(min(2 ** t, 20))
    raise SystemExit("gave up on " + u)
def main():
    a = sys.argv[1:]; o = {"--side": 256, "--seed": 1}
    for k in o:
        if k in a: i = a.index(k); o[k] = int(a[i + 1]); del a[i:i + 2]
    N, out, S = int(a[0]), os.path.abspath(a[1]).replace("\\", "/"), o["--side"]; n = S // C; F = forbid.both(); os.makedirs(out, exist_ok=True); tot = 0
    if S % C: raise SystemExit("--side: a multiple of 128")
    L, R = open(out + "/list.txt", "a"), open(out + "/regions.tsv", "a")
    for q in a[2:]:
        s, scan = q.split("/"); rng = random.Random(f"{o['--seed']} {q}")
        v = [x for x in re.findall(r'href="([^"/]+\.zarr)/"', get(f"{s}/volumes/").decode()) if x.startswith(scan)]
        if len(v) != 1: raise SystemExit(f"{q}: {len(v)} volumes of that name")
        U, um = f"{s}/volumes/{v[0]}/0", float(re.search(r"-([\d.]+)um-", v[0])[1]); M = json.loads(get(U + "/zarr.json")); G = M["chunk_grid"]["configuration"]["chunk_shape"][0]; K = G // C; ib = K ** 3 * 16 + 4
        if M["codecs"][0]["configuration"]["chunk_shape"][0] != C: raise SystemExit(q + ": inner chunks are not 128^3")
        sep = M["chunk_key_encoding"]["configuration"].get("separator", "/"); pre = "c" + sep if M["chunk_key_encoding"]["name"] == "default" else ""; idx = {}
        def index(k):
            if k not in idx: b = get(f"{U}/{pre}{sep.join(map(str, k))}", -ib); idx[k] = b and struct.unpack(f"<{K ** 3 * 2}Q", b[:-4])
            return idx[k]
        def at(c): e = index(tuple(x // K for x in c)); i = ((c[0] % K) * K + c[1] % K) * K + c[2] % K; return None if not e or e[2 * i] == NO else (e[2 * i], e[2 * i + 1])
        took, tries, used = 0, 0, set()
        while took < N:
            tries += 1
            if tries > 400 * N: raise SystemExit(f"{q}: only {took} boxes in {tries} draws")
            c0 = tuple(rng.randrange(0, x // C - n + 1) for x in M["shape"]); lo = [x * C for x in c0]; hi = [x + S for x in lo]
            if c0 in used or F.ask("ink", s, scan, lo, hi, 0): continue
            used.add(c0); cs = [(i, j, k) for i in range(n) for j in range(n) for k in range(n)]
            e = [at(tuple(x + y for x, y in zip(c, c0))) for c in cs]
            if sum(x is not None for x in e) * 8 < 7 * len(e): continue
            d = f"{out}/{s}-{scan}-{lo[0]}-{lo[1]}-{lo[2]}.zarr"; os.makedirs(d + "/c/0/0", exist_ok=True); m = dict(M, shape=[S] * 3); json.dump(m, open(d + "/zarr.json", "w"))
            with ThreadPoolExecutor(8) as ex: D = list(ex.map(lambda t: t[1] and get(f"{U}/{pre}{sep.join(str((x + y) // K) for x, y in zip(t[0], c0))}", *t[1]), zip(cs, e)))
            I, p = [NO] * (2 * K ** 3), 0
            for c, b in zip(cs, D):
                if b: i = (c[0] * K + c[1]) * K + c[2]; I[2 * i], I[2 * i + 1] = p, len(b); p += len(b)
            x = struct.pack(f"<{len(I)}Q", *I); f = d + "/" + pre + sep.join("000"); os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "wb").write(b"".join(b for b in D if b) + x + struct.pack("<I", crc32c(x)))
            print(0, 0, 0, S, d, "-", um, "-", file=L, flush=True); print(s, scan, um, *lo, *hi, sep="\t", file=R, flush=True); took += 1; tot += p
        print(f"{q}: {took} boxes, {tries} draws, {tot / 1e6:.0f} MB so far", flush=True)
main()
