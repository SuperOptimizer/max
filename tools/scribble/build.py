"""build.py RAW SITE [ID ..]: the pieces of pieces.py and page.html as the site that serve.py shows (a piece's files first, index.html last, each in one move, so nobody loads half a page): SITE/index.html, SITE/t/ID.webp (the surface) and SITE/t/ID.js (the readers' answers, every second pixel, and the four other depths). ID: only these"""
import base64, io, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
R, S = sys.argv[1:3]; H = os.path.dirname(os.path.abspath(__file__)); L = [p for p in json.load(open(R + "/pieces.json")) if not sys.argv[3:] or p["id"] in sys.argv[3:]]; os.makedirs(S + "/t", exist_ok=True)
TURN = {"PHerc1447"}  # the rows run upside down on our strip
url = lambda b, k: "data:image/%s;base64,%s" % (k, base64.b64encode(b).decode())
def enc(i, k="WEBP", **o): f = io.BytesIO(); i.save(f, k, **o); return f.getvalue()
def put(f, b):
    with open(f + ".new", "wb") as o: o.write(b)
    os.replace(f + ".new", f)
def one(p):
    a, b = f"{R}/{p['id']}", f"{S}/t/{p['id']}"; q = np.asarray(Image.open(a + "/p.png")); g = np.asarray(Image.open(a + "/l2.webp").convert("L")).astype("f4")[..., None]; k = ((q.mean(-1) >= 127) & (q > 0).all(-1))[..., None] * .6
    t = url(enc(Image.fromarray((g * (1 - k) + np.array([255, 75, 51]) * k).astype("u1")).resize((192, 192), 3), quality=60), "webp"); src = max(os.path.getmtime(f"{a}/{f}") for f in os.listdir(a))
    if not os.path.exists(b + ".js") or os.path.getmtime(b + ".js") < src:
        V = [enc(Image.open(f"{a}/l{4 - j}.webp"), quality=72, method=4) for j in range(5)]; put(b + ".webp", V[2]); h = Image.fromarray(np.ascontiguousarray(q[::2, ::2])); put(b + ".js", ("pieceReady(%s)" % ",".join(json.dumps(v) for v in (p["id"], url(enc(h, "PNG", optimize=True), "png"), [url(V[j], "webp") for j in (0, 1, 3, 4)]))).encode())
    return dict(id=p["id"], scroll=p["scroll"], z=p["z"], t=t, **({"q": 1} if p["judge"] else {}), **({"turn": 1} if p["scroll"] in TURN else {}))
with ThreadPoolExecutor(4) as e: P = list(e.map(one, L))
P.sort(key=lambda p: p["scroll"]); t = open(H + "/page.html", encoding="utf-8").read(); assert "/*PIECES*/[]" in t; put(S + "/index.html", t.replace("/*PIECES*/[]", json.dumps(P)).encode())
print(len(P), "pieces,", sum(1 for p in P if p.get("q")), "of them judges,", sum(os.path.getsize(f"{S}/t/{p['id']}{x}") for p in P for x in (".js", ".webp")) // 1000, "kB beside", os.path.getsize(S + "/index.html") // 1000, "kB")
