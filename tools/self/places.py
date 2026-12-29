"""places.py N OUT [SCROLL..]: N places a scroll with ink and sure blank side by side, as boxes of raw scan (the organisers' bucket) and labels, for first24 score --feat; every box asked of forbid.both()"""
import json, os, re, sys, urllib.request, urllib.error, numpy as np, numcodecs, zlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/.."); import forbid
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"; SET = os.path.expanduser("~/labels/set/")
SC = {"0139": ("PHerc0139", "20250728140407-9.362um-1.2m-113keV-masked"), "0009b": ("PHerc0009B", "20250521125136-8.640um-1.2m-116keV-masked"), "0814": ("PHerc0814", "20250804134230-9.362um-1.2m-113keV-masked"), "0841": ("PHerc0841", "20250821151531-9.366um-1.2m-113keV-masked")}
F = forbid.both(); Z = numcodecs.Zstd(); N, out = int(sys.argv[1]), os.path.abspath(sys.argv[2]).replace("\\", "/"); os.makedirs(out, exist_ok=True); L = open(out + "/list.txt", "w"); R = open(out + "/places.tsv", "w")
def get(u):
    for k in range(6):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "zarr-fetch"}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except Exception: pass
    raise SystemExit("gave up on a chunk")
def put(d, a):
    os.makedirs(d, exist_ok=True); json.dump({"zarr_format": 2, "shape": list(a.shape), "chunks": list(a.shape), "dtype": "|u1", "compressor": None, "fill_value": 0, "order": "C", "filters": None}, open(d + "/.zarray", "w")); a.tofile(d + "/0.0.0")
def box(rd, lo, S):
    o = np.zeros((S,) * 3, np.uint8); ks = [(i, j, k) for i in range(lo[0] // 128, (lo[0] + S - 1) // 128 + 1) for j in range(lo[1] // 128, (lo[1] + S - 1) // 128 + 1) for k in range(lo[2] // 128, (lo[2] + S - 1) // 128 + 1)]
    with ThreadPoolExecutor(8) as ex: D = list(ex.map(rd, ks))
    for k, d in zip(ks, D):
        if d is None: continue
        a = [max(128 * k[i], lo[i]) for i in range(3)]; b = [min(128 * k[i] + 128, lo[i] + S) for i in range(3)]
        o[tuple(slice(a[i] - lo[i], b[i] - lo[i]) for i in range(3))] = d[tuple(slice(a[i] - 128 * k[i], b[i] - 128 * k[i]) for i in range(3))]
    return o
for s in sys.argv[3:] or SC:
    rng = np.random.default_rng(zlib.crc32(s.encode())); sc, v = SC[s]; um = float(re.search(r"-([\d.]+)um", v)[1]); z = f"{SET}all-pherc{s}.zarr"; S = 144 if um > 9 else 160; H = 24; got = []; nb = 0
    lab = lambda k: np.frombuffer(Z.decode(open(f"{z}/{k[0]}.{k[1]}.{k[2]}", "rb").read()), np.uint8).reshape(128, 128, 128) if os.path.exists(f"{z}/{k[0]}.{k[1]}.{k[2]}") else None
    raw = lambda k: (lambda b: None if b is None else np.frombuffer(b, np.uint8).reshape(128, 128, 128))(get(f"{B}{sc}/volumes/{v}.zarr/0/{k[0]}/{k[1]}/{k[2]}"))
    K = [tuple(map(int, k.split("."))) for k in os.listdir(z) if k[0] != "."]; K = [K[i] for i in rng.permutation(len(K))]
    for k in K:
        if len(got) == N: break
        l = lab(k); I = np.argwhere(l > 127)
        if len(I) < 400 or (l == 1).sum() < 400: continue
        best = None
        for p in I[rng.permutation(len(I))[:24]]:
            w = l[tuple(slice(max(x - H, 0), x + H) for x in p)]; q = min((w > 127).sum(), (w == 1).sum())
            if best is None or q > best[0]: best = (q, p)
        if best[0] < 300: continue
        lo = [int(128 * a + b - S // 2) // 2 * 2 for a, b in zip(k, best[1])]
        if min(lo) < 0 or any(max(abs(a - b) for a, b in zip(lo, g)) < 100 for g in got): continue
        if F.ask("ink", sc, v[:14], lo, [x + S for x in lo], 0): nb += 1; continue
        c, l = box(raw, lo, S), box(lab, lo, S)
        if (c > 0).mean() < .5: continue
        d = f"{out}/{s}-{len(got):03d}"; put(d + "-ct.zarr", c), put(d + "-la.zarr", l); got.append(lo)
        print(0, 0, 0, S, d + "-ct.zarr", "-", um, d + "-la.zarr", "1 0 0 0 0 1 0 0 0 0 1 0", file=L, flush=True); print(s, sc, v[:14], um, S, *lo, best[0], sep="\t", file=R, flush=True)
    print(s, len(got), "places;", nb, "refused by the table", flush=True)
