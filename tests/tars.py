"""tests/tars.py: tools/rent/tars.py against a small server that gives parts of files, stalls, breaks off, and lets links run out"""
import http.server, io, json, os, random, subprocess, sys, tarfile, tempfile, threading, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H + "/../tools/rent"); import tars
T = tempfile.mkdtemp(); r = random.Random(1); O = T + "/lab"; F = {}
for v, n in (("set/a.zarr", 60), ("set/b-c8.zarr", 9), ("big/c.zarr", 40)):
    os.makedirs(f"{O}/{v}"); open(f"{O}/{v}/.zarray", "w").write("{}")
    for _ in range(n): f = f"{v}/{r.randrange(12)}.{r.randrange(12)}.{r.randrange(12)}"; F[f] = r.randbytes(r.choice([0, 13, 512, 5000, 70000])); open(f"{O}/{f}", "wb").write(F[f])
for _ in range(20): f = f"v3.zarr/0/c/{r.randrange(9)}/{r.randrange(9)}/{r.randrange(9)}"; F[f] = r.randbytes(3000); os.makedirs(os.path.dirname(f"{O}/{f}"), exist_ok=True); open(f"{O}/{f}", "wb").write(F[f])
tars.pack(O, T + "/out", "x", "set", "big", "v3.zarr", gb=.0005); N = sorted(os.listdir(T + "/out")); assert len(N) >= 4 and not any(n.endswith(".part") for n in N), N
for n in N:   # an ordinary tar, and its list made anew is the same
    if n.endswith(".tar"): subprocess.run([sys.executable, H + "/../tools/rent/tars.py", "index", "-", T + "/i.gz"], stdin=open(f"{T}/out/{n}", "rb"), check=True, stdout=subprocess.DEVNULL); assert open(T + "/i.gz", "rb").read() == open(f"{T}/out/{n[:-4]}.idx.gz", "rb").read(), n
open(T + "/list", "w").write("\n".join([O + "/" + f for f in sorted(F)[:7]] + ["set/a.zarr/77.7.7"])); tars.pack(O, T + "/part", "y", "@" + T + "/list", "v3.zarr"); assert sorted(tarfile.open(T + "/part/y-00.tar").getnames()) == sorted({*sorted(F)[:7], *(f for f in F if f[:2] == "v3")})
K = ["old"]; hits = [0, 0]
class S(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def do_GET(s):
        f, _, k = s.path.partition("?"); hits[0] += 1; q = r.random()
        if k != K[0]: hits[1] += 1; s.send_response(403); s.send_header("Content-Length", "0"); return s.end_headers()
        if q < .05: s.send_response(503); s.send_header("Content-Length", "0"); return s.end_headers()
        d = open(T + "/out" + f, "rb").read(); a = s.headers.get("Range"); n = len(d)
        if a: x, y = a[6:].split("-"); d = d[int(x):int(y) + 1]
        if .05 < q < .1 and d: d = bytes([d[0] ^ 1]) + d[1:]   # (a spoiled byte)
        s.send_response(206 if a else 200); s.send_header("Content-Length", str(len(d))); s.end_headers()
        if .1 < q < .13: s.wfile.write(d[:len(d) // 2]); s.close_connection = True; return
        s.wfile.write(d)
W = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S); threading.Thread(target=W.serve_forever, daemon=True).start()
def links(k): json.dump({"p/" + n: f"http://127.0.0.1:{W.server_port}/{n}?{k}" for n in N}, open(T + "/l.t", "w")); os.replace(T + "/l.t", T + "/l.json")
slept = []; tars.time = type("t", (), dict(time=time.time, sleep=lambda s: (slept.append(s), time.sleep(.01), K[0] == "new" and links("new"))))
G = T + "/got"; L = sorted(F); A = L[::2]; open(T + "/need", "w").write("\n".join([f"{G}/{f}" for f in A] + ["set/a.zarr/99.99.99", ""])); links("old")
def go(**k): return tars.get(T + "/l.json", T + "/need", G, **k)
assert go(gap=2000) == ["set/a.zarr/99.99.99"]
def same(L): return all(open(f"{G}/{f}", "rb").read() == F[f] for f in L)
assert same(A) and not os.path.exists(f"{G}/{next(f for f in L if f not in A)}")
K[0] = "new"; open(T + "/need", "w").write("\n".join(L)); assert go() == [] and same(L) and hits[1] > 0   # the links had run out: the new ones are taken
n = hits[0]; assert go() == [] and hits[0] - n <= len(N) * 3; print("ok", hits, "requests, run out")
