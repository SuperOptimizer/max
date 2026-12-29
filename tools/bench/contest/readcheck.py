"""readcheck.py DIR [--lay /root/S] [--table TABLE.json] [--reserved data/reserved.tsv] [--pics OUT] [--net 0]: a strip's folder (publish.py's) looked through before it goes out. What a program can tell: every file there and whole, no path or name of ours, the figures of the README against the map, the strips and the tables, the gate and the sense of the winding, the border of the reserved third, the impossible ground (geocheck's table: MOST at most), the picture the way round the README says. What it cannot tell it lists under LOOK for the eye: sentences about writing, prizes, firsts; the pictures (--pics: small ones to fetch).
Lines: ok, LOOK, BAD; the last one READY FOR THE EYE or NOT READY. Reads only. Needs numpy, zstandard, PIL"""
import sys, os, re, io, json, glob, hashlib, tarfile, urllib.error, urllib.request, numpy as np, zstandard as zs
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; A = sys.argv; op = lambda k, d=None: A[A.index(k) + 1] if k in A else d; D = A[1].rstrip("/"); MOST = 27.5; bad = []
JUDGES = {"PHerc0306B": "ink", "PHerc0343": "ink", "PHerc1451": "ink"}   # scrolls a net is judged on: no net of that kind learns from them
OURS = re.compile(r"/root/|[A-Za-z]:[\\/]+Users|/home/\w|\bhf_\w{8}|\bvast\b|ssh\d|root@|\ba[0-9a-f]{16}\b|\blay\d\b|X-Amz|PRIVATE|\b\d{1,3}(\.\d{1,3}){3}\b|" + re.escape(os.path.basename(os.path.expanduser("~"))))
FIRST = re.compile(r"first (time|ever|reading|unwrap|whole|scroll)|never before|nobody (has|had|ever)|breakthrough|\bworld", re.I)
WRITE = re.compile(r"\b(greek|letters?|words?|title|author|text reads?|columns? of (writing|text)|inked|legible|readable)\b", re.I)
PRIZE = re.compile(r"grand prize|the prize|contest", re.I)
FINE = ("held back for the Grand Prize", "Whoever enters the Grand Prize may not train", "the prize: not on the surface", "Not a contest scroll: no part of it is reserved")


def say(ok, what): print(("ok   " if ok else "BAD  ") + what, flush=True); ok or bad.append(what); return ok
def look(what): print("LOOK " + what)
def num(s): return float(s.replace(",", ""))
def rd(f): return open(f, encoding="utf-8", errors="replace").read()
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as a:
        while b := a.read(1 << 22): h.update(b)
    return h.hexdigest()


R = rd(D + "/README.txt"); J = json.load(open(D + "/strip.json")); um = J["um"]; name = os.path.basename(D); L = op("--lay")
# files
T = [l.split("\t") for l in rd(D + "/files.tsv").splitlines()[1:]]; here = {os.path.relpath(os.path.join(d, f), D).replace(os.sep, "/") for d, _, l in os.walk(D) for f in l if f[0] != "."} - {"files.tsv"}
listed = {t[0] for t in T}; wrong = [t[0] for t in T if t[0] in here and (os.path.getsize(f"{D}/{t[0]}") != int(t[1]) or sha(f"{D}/{t[0]}") != t[2])]
say(not wrong and listed <= here, f"{len(T)} files as listed, {sum(int(t[1]) for t in T) / 1e9:.2f} GB" + (f"; other bytes: {wrong}" if wrong else "") + (f"; missing: {sorted(listed - here)}" if listed - here else ""))
more = {f for f in here - listed if not f.startswith(("ink/", "flat/"))}; more and look(f"not in files.tsv: {sorted(more)[:8]}")
for f in ("map/unroll.map.00", "map/readmap.py", "overview.png", "overview-small.jpg", "section.jpg", "strips.tsv", "centre-line-z-y-x.txt", "impossible.json", "turn-steps.tsv"): f in here or say(False, f"no {f}")
odd = [f for f in here if f.endswith((".tmp", ".part", ".t", ".npy", ".lock"))]; say(not odd, "no odd files" + (f": {odd[:5]}" if odd else ""))
hit = [(f, m[0]) for f in sorted(here) if f.endswith((".txt", ".json", ".tsv", ".py", ".md", ".html")) for m in [OURS.search(rd(f"{D}/{f}"))] if m]
hit += [(f, k) for f in here if f.endswith((".png", ".jpg")) for k, v in Image.open(f"{D}/{f}").info.items() if isinstance(v, (str, bytes)) and OURS.search(v if isinstance(v, str) else v.decode("latin1"))]; say(not hit, "no path or name of ours" + (f": {hit[:6]}" if hit else ""))
# sentences
for l in R.splitlines():
    s = l
    for f in FINE: s = s.replace(f, "")
    if any(p.search(s) for p in (FIRST, WRITE, PRIZE)): look("sentence: " + l.strip()[:400])
say("Winding Surface Model v3 by ScrollPrize" in R and "not checked by hand" in R, "the net is named; said to be made by a program, not checked by hand"); q = re.search(r"\b(FIBRES|ANGLE|SURE|LENGTH)\b", R); say(not q, "no sentence left to fill in" + (f": {q[0]}" if q else "")); say(not re.search(r"\bnan\b|\bNone\b|\binf\b", R), "no empty figure")
# scroll, border, judges
say(R.startswith(f"{J['scroll']}, ") and f"({name})" in R.splitlines()[0] and os.path.abspath(D).replace(os.sep, "/").endswith(f"{J['scroll']}/{name}"), f"{J['scroll']}/{name}: README, strip.json and folder agree"); v = J["scan"].split("/volumes/")[1]; stamp = v[:14]; lv = int(v.rsplit("/", 1)[1]); mu = float(re.search(r"-([\d.]+)um", v)[1])
say(abs(um / (mu * 2**lv) - 1) < .002 and f"/{J['scroll']}/" in J["scan"], f"{um} um is level {lv} of {v.split('/')[0]}")
rt = op("--reserved"); bars = [l.split("\t") for l in rd(rt).splitlines() if l and l[0] != "#"][1:] if rt else []; mine = [b for b in bars if b[1] == J["scroll"]]; own = [b for b in mine if b[0] == stamp]
if rt:
    if any(b[2].isdigit() for b in mine): say(bool(J["bar"]) and (J["part"] == "reserved") == ("RESERVED" in name), f"a scroll with a reserved third: border {J['bar']}, part {J['part']}"); own and own[0][2].isdigit() and int(own[0][2]) and say(abs(J["bar"] * 2**(lv - int(own[0][4])) - int(own[0][2])) <= 2**lv, f"the border is the table's: {own[0][2]}")
    else: say(not J["bar"] and "RESERVED" not in name, f"no border: {J['scroll']} has none")
    own or look(f"scan {stamp} of {J['scroll']} is not in reserved.tsv")
if J["scroll"] in JUDGES: say(JUDGES[J["scroll"]] in J.get("never_for", []) and "NEVER TRAIN" in R, f"a judge: never for {J.get('never_for')}")
if J["part"] == "reserved": say("RESERVED. This holds ground from the top third" in R, "the sentence for reserved ground")
# the map: a line of json, the positions in blocks of columns, the layers
P = sorted(glob.glob(D + "/map/unroll.map.*")); at = np.concatenate([[0], np.cumsum([os.path.getsize(p) for p in P])])
def cut(a, n):
    r = b""
    for p, o in zip(P, at):
        s = max(a, o) - o; e = min(a + n, o + os.path.getsize(p)) - o
        if e > s:
            with open(p, "rb") as f: f.seek(s); r += f.read(e - s)
    return r
head = cut(0, 1 << 20).split(b"\n", 1)[0]; M = json.loads(head); h, w, B = M["h"], M["w"], M["block"]; bx = [len(head) + 1 + int(s) for s in np.cumsum([0] + M["xyz"])]; e0 = bx[-1]; ml = {}
for e, n in M["maps"].items(): ml[e] = (e0, n); e0 += n
say(e0 == at[-1], f"map {h:,} x {w:,}, whole; layers {' '.join(ml)}"); q = sorted(set(re.findall(r"\blayer \"?(rim|imp|jump|air|held|sure|hold|moved|state)\b", R)) - set(ml)); say(not q, "every layer the README names is in the map" + (f": not {' '.join(q)}" if q else "")); un = lambda a, n: np.frombuffer(zs.ZstdDecompressor().decompress(cut(a, n), max_output_size=1 << 32), "u1"); lay = lambda e: un(*ml[e]).reshape(h, w); Q = float(M["txt"].split()[4]); mm = Q * 2 * um / 1000; cm2 = lambda n: n * mm * mm / 100
def zb(i): q = un(bx[i], M["xyz"][i]).reshape(4, -1).T.copy().view("<i4").reshape(h, -1, 3)[..., 0]; return np.cumsum(np.cumsum(q, 0, dtype="i4"), 1, dtype="i4")
g = lay("g"); area = [cm2(int((g == k).sum())) for k in (3, 2, 1)]; said = [num(re.search(rf"^      {k} +([\d,]+) cm2", R, re.M)[1]) for k in ("trusted", "most likely", "bridged")]
say(max(abs(a - b) for a, b in zip(area, said)) < 1.5, "areas trusted, likely, bridged: " + ", ".join(f"{a:,.0f}" for a in area)); say(f"{h:,} rows" in R and f"{w:,} columns" in R and f"{w * mm / 1000:.2f} m long and {h * mm / 10:.1f} cm high" in R, f"{w * mm / 1000:.2f} m by {h * mm / 10:.1f} cm")
k = g >= 2
for e, t in (("imp", "marked impossible"), ("air", "over air"), ("rim", "at a step of the turn's number")):
    if e in ml: n = cm2(int((k & (lay(e) > 0)).sum())); say(n < .5, f"{n:.1f} cm2 of known ground {t}")
say(("hold" in ml) == ("never-train.tsv" in here), "places kept for tests: " + ("marked" if "hold" in ml else "none")); lo, hi, top, u, c = 1e9, -1e9, -1e9, 0, 0
for i in range(len(M["xyz"])):   # the height of every point drawn, block by block
    q = zb(i); s = (g[:, i * B:i * B + q.shape[1]] > 0) & (q != 0)
    if s.any(): z = np.where(s, q / M["scale"] * 2 - .5, np.nan); lo = min(lo, np.nanmin(z)); hi = max(hi, np.nanmax(z)); e = z[k[:, i * B:i * B + q.shape[1]]]; top = max(top, np.nanmax(e)) if np.isfinite(e).any() else top; z[~k[:, i * B:i * B + q.shape[1]]] = np.nan; d = z[8::8, ::16] - z[:-8:8, ::16][:len(z[8::8])]; d = d[np.isfinite(d)]; u += int((d > 0).sum()); c += len(d)
u /= max(c, 1); way = "rising" if u > .5 else "falling"; say(way == J["z_along_rows"] and max(u, 1 - u) > .9 and ("z of the scan growing " + ("downwards" if u > .5 else "upwards")) in R, f"z {lo:,.0f} to {hi:,.0f}, {way} along the rows on {max(u, 1 - u):.3f} of the steps on known ground, as the README says")
if J["bar"]: say(hi < J["bar"] if J["part"] == "lower" else hi >= J["bar"], f"highest ground {hi:,.0f}, border {J['bar']:,}")
# the picture beside the map: outer end at the left, row 0 on top
I = np.asarray(Image.open(D + "/overview.png").convert("RGB")).astype("i2"); W = I.shape[1] - 20; n, m = h // 4, w // 4; s = lambda a: a[:n * 4:4, :m * 4:4]; K = s(k)[:, ::-1]; ink = (I[..., 0] >= I[..., 2] - 4) & (I.sum(2) > 60); best = {}; r = np.nonzero(s(g > 0).any(1))[0]; K = K[r[0]:r[-1] + 1]; n = len(K); rows = -(-m // W); i = rows // 2
def like(a):
    c = a[:, i * W:(i + 1) * W]; b = [-1.]
    for y in range(max(0, 48 + i * (n + 26) - 60), 48 + i * (n + 26) + 61, 2):
        p = ink[y:y + n, 10:10 + c.shape[1]]; t = c[:len(p)]
        if len(p) > n * .9: b.append(float(np.corrcoef(t[::3, ::3].ravel(), p[::3, ::3].ravel())[0, 1]))
    return max(b)
best = {"as said": like(K), "mirrored": like(K[:, ::-1]), "upside down": like(K[::-1]), "turned round": like(K[::-1, ::-1])}; say(max(best, key=best.get) == "as said" and best["as said"] > .5, f"the picture beside the map, row {i + 1} of {rows}: " + ", ".join(f"{a} {b:.2f}" for a, b in best.items()))
# strips and tables
S = rd(D + "/strips.tsv").splitlines(); ns = len([f for f in here if re.fullmatch(r"strip-\d+\.tar\.zst", f)]); say(len(S) - 1 == ns, f"{ns} strips, {len(S) - 1} in strips.tsv")
with open(D + "/strip-000.tar.zst", "rb") as a, zs.ZstdDecompressor().stream_reader(a) as r, tarfile.open(fileobj=r, mode="r|") as t: z = next(np.asarray(Image.open(io.BytesIO(t.extractfile(m).read()))) for m in t if m.name.endswith("/z.tif"))
q = zb(len(M["xyz"]) - 1)[:, ::-1]; e = min(q.shape[1], z.shape[1])
if len(z) != h: look(f"strip-000 has {len(z)} rows, the map {h}")
else: ok = (z[:, :e] > 0) & (q[:, :e] != 0); d = np.abs((q[:, :e] / M["scale"] * 2 - .5) * 2**lv - z[:, :e])[ok]; say(len(d) > 0 and np.median(d) < 2 * 2**lv, f"strip-000 is the map's outer end: {len(d):,} points, middle difference in z {np.median(d) if len(d) else -1:.2f} voxels")
if (m := re.search(r"along ([\d,]+) lines of 3 mm", R)) and "turn-steps.tsv" in here: c = len(rd(D + "/turn-steps.tsv").splitlines()) - 1; say(0 < int(num(m[1])) <= c, f"steps of the number: {m[1]} lines said, {c:,} in the table")
if J.get("flat_slips"): c = len(rd(D + "/flat-slips.tsv").splitlines()) - 1; say(c == 0 or f"The {c} tiles are in flat-slips.tsv" in R, f"{c} slips along planes")
if op("--net", "1") == "1":
    c = np.loadtxt(D + "/centre-line-z-y-x.txt")
    def ask(f):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(J["scan"] + f, headers={"User-Agent": "check"}), timeout=30))["shape"]
        except urllib.error.HTTPError: return None
    try: q = ask("/.zarray") or ask("/zarr.json"); q and hi >= q[0] and look(f"the strip runs past the end of the scan: known ground to {top:,.0f}, bridges to {hi:,.0f}, of {q[0]:,}"); say(bool(q) and top < q[0] + 32 and c[:, 1].max() < q[1] and c[:, 2].max() < q[2], f"the scan is public, {q}; known ground (up to {top:,.0f}) and centre lie in it" if q else "no scan at the place strip.json names")
    except Exception as x: say(False, f"the scan does not answer: {type(x).__name__}")
# the gate, the sense, the impossible
say(bool(re.search(r"links unmet [\d.]+; at the cubes' faces", R)), "the README gives the gate's figures")
if L:
    G = rd(L + "/lay/gate.txt") if os.path.exists(L + "/lay/gate.txt") else ""; f = [l for l in G.splitlines() if l.startswith("GATE FAILS")]; say("GATE HOLDS" in G or bool(f) and "Single faces where it slips" in R, "the gate " + ("holds" if "GATE HOLDS" in G else f"fails at single faces, named in the README: {f}" if f else "was not found"))
    q = [float(x) for f in ("senseis.txt", "senseall.txt") if os.path.exists(f"{L}/logs/{f}") for x in re.findall(r"by ([\d.]+) errors", rd(f"{L}/logs/{f}"))]; say(max(q) >= 3, f"sense of the winding by {max(q):.1f} errors") if q else look("nothing on the sense of the winding under " + L)
if t := op("--table"): t = json.load(open(t)); a = t["area"]; v = t["kinds"]["ALL"]; x = (v["trusted"] + v["likely"]) / (a["3"] + a["2"]) * 100; say(x <= MOST, f"impossible {x:.1f} % of the known ground before the marks (at most {MOST})")
else: look("no table of geocheck given")
if o := op("--pics"):
    os.makedirs(o, exist_ok=True); open(o + "/README.txt", "w").write(R)
    for a, b in (("overview.png", "overview.jpg"), ("section.jpg", "section.jpg")):
        if a in here: p = Image.open(f"{D}/{a}").convert("RGB"); r = min(1400 / p.width, 1); p.resize((int(p.width * r), int(p.height * r)), Image.LANCZOS).save(f"{o}/{b}", quality=70)
print(f"NOT READY, {len(bad)}: " + "; ".join(bad) if bad else "READY FOR THE EYE")
