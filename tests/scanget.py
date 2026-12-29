"""scanget.py: tools/bench/p3/scanget.py against a server on this machine that refuses, cuts and drops a tenth of the answers: the files come out the same as the server's, the rows asked for are readable before a file is whole, an urgent call overtakes one that asked before it, files that do not exist and files without chunks, files dropped under way, never more than N requests at once; with end= no byte of a row above it is asked for. (Linux: os.pwrite)"""
import json, os, random, re, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "bench", "p3")); import scanget
Q, C = 64, 8; M = Q // C; R = np.random.default_rng(3); random.seed(3); F = {}; NOW = [0, 0]; L = threading.Lock(); PACE = [0.]
def file(ks, order=None):   # chunks of 1 to 3,000 bytes, a tenth of them missing, row after row unless order says otherwise
    I = np.full((M ** 3, 2), 2 ** 64 - 1, "<u8"); b = []; o = 0
    for i in order if order is not None else range(M ** 3):
        if i // M ** 2 in ks and R.random() > .1: v = R.integers(0, 256, R.integers(1, 3000), dtype="u1").tobytes(); I[i] = o, len(v); o += len(v); b.append(v)
    return b"".join(b) + I.tobytes() + b"crc!"
for k in np.ndindex(3, 2, 2): F["/s/c/%d/%d/%d" % k] = file(range(M))
F["/s/c/1/0/0"] = file(()); F["/s/c/1/0/1"] = file((2, 5)); F["/s/c/1/1/0"] = file(range(M), R.permutation(M ** 3)); del F["/s/c/2/1/1"]
F["/s/zarr.json"] = json.dumps({"chunk_grid": {"configuration": {"chunk_shape": [Q] * 3}}, "codecs": [{"configuration": {"chunk_shape": [C] * 3, "codecs": [{"name": "bytes"}], "index_codecs": [{"name": "bytes"}, {"name": "crc32c"}], "index_location": "end"}}]}).encode(); ASKED = []
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def do_GET(s):
        with L: NOW[0] += 1; NOW[1] = max(NOW)
        try:
            x = random.random(); b = F.get(s.path); r = re.match(r"bytes=(\d*)-(\d*)$", s.headers.get("Range") or ""); time.sleep(PACE[0])
            if x < .03 or b is None: s.send_response(503 if x < .03 else 404); s.send_header("Content-Length", "0"); s.end_headers(); return
            if x < .06: s.close_connection = True; s.connection.close(); return
            n = len(b); a, e = (0, n) if not r else (max(0, n - int(r[2])), n) if not r[1] else (int(r[1]), min(n, int(r[2]) + 1)); ASKED.append((s.path, a, e)); s.send_response(206 if r else 200); s.send_header("Content-Length", str(e - a)); r and s.send_header("Content-Range", f"bytes {a}-{e - 1}/{n}"); s.end_headers()
            s.wfile.write(b[a:e] if x > .1 else b[a:(a + e) // 2]); s.close_connection |= x <= .1
        except OSError: pass
        finally:
            with L: NOW[0] -= 1
class S(ThreadingHTTPServer): daemon_threads = True; request_queue_size = 64
V = S(("127.0.0.1", 0), H); threading.Thread(target=V.serve_forever, daemon=True).start(); scanget.STEP = 20000; sl = time.sleep
scanget.time = type("T", (), dict(sleep=staticmethod(lambda t: sl(t / 300)), time=staticmethod(lambda: time.monotonic() * 300)))   # (waits after a refusal: 3 s and more)
def fail(m): print("FAILED:", m); os._exit(1)
def scan(d, n=6, end=0, fail=fail): return scanget.Scan(f"http://127.0.0.1:{V.server_port}/s/", d, Q, n, lambda k: GATE.append(k), fail, end)
def rows_right(s, k, rows):   # these rows' chunks, read by the index as a reader does it
    b, g = open(s.now + s.name(k), "rb").read(), F["/s/" + s.name(k)]; I = np.frombuffer(b[-s.ix:-4], "<u8").reshape(M, -1, 2); return len(b) == len(g) and b[-s.ix:] == g[-s.ix:] and all(b[o:o + n] == g[o:o + n] for r in rows for o, n in I[r].tolist() if o != 2 ** 64 - 1)
K = [k for k in np.ndindex(3, 2, 2)]; GATE = []; T = 0
with tempfile.TemporaryDirectory() as t:
    for again in range(6):
        d = f"{t}/{again}/"; os.makedirs(d); s = scan(d); r = [2, 3]; s.need([(k, r) for k in K])
        assert all(rows_right(s, k, r) for k in K if k != (2, 1, 1)); T += sum(not s.whole(k) for k in K)
        s.need([(k, range(M)) for k in K]); assert all(open(d + s.name(k), "rb").read() == F["/s/" + s.name(k)] for k in K if k != (2, 1, 1)) and os.path.exists(d + "c/2/1/1.no") and not s.way
        q = scan(d); n = len(ASKED); q.need([(k, range(M)) for k in K]); assert len(ASKED) == n and q.got == 0 and all(rows_right(q, k, range(M)) for k in K if k != (2, 1, 1))   # a rerun asks for nothing
    assert T > 6 and set(GATE) == set(K); print("the same files, rows before whole files:", T, "of", 6 * len(K), "were not whole yet")
    d = t + "/u/"; os.makedirs(d); s = scan(d, 2); PACE[0] = .02; a = threading.Thread(target=s.need, args=([(k, range(M)) for k in K[:8]], 3)); a.start(); sl(.3); u = len(ASKED); s.need([(K[9], [7])], 0); v = [p for p, *_ in ASKED[u:]]; w = v.index("/s/c/2/0/1"); a.join(); assert w <= 3 and len(ASKED) - u > 20, (w, v[:9]); print("an urgent row overtakes: after", w, "of", len(ASKED) - u, "requests")
    d = t + "/d/"; os.makedirs(d); s = scan(d, 4); go = [True]; a = threading.Thread(target=s.need, args=([(k, range(M)) for k in K], 2, lambda: go[0])); a.start(); sl(.2); go[0] = False; [s.drop(z) for z in range(3)]; a.join(9); assert not a.is_alive() and not s.way; sl(.3); go[0] = True; s.need([(k, range(M)) for k in K]); assert all(open(d + s.name(k), "rb").read() == F["/s/" + s.name(k)] for k in K if k != (2, 1, 1)); print("dropped under way and fetched again")
    for E in (Q + 3 * C, Q + 3 * C + 5, Q, 2 * Q + C):   # the rows that end at or below slice E and no byte of any other
        top = E // C; d = f"{t}/e{E}/"; os.makedirs(d); s = scan(d, 4, E); n = len(ASKED); GATE.clear(); W = [k for k in K if k != (1, 1, 0)]; s.need([(k, range(M)) for k in W]); assert not s.way and all(k[0] * Q < E for k in GATE)
        for k in W:
            a = min(M, max(0, top - k[0] * M)); g = F.get("/s/" + s.name(k)); q = s.now + s.name(k); assert os.path.exists(q) == (k[0] * Q < E and g is not None), k
            if not os.path.exists(q): continue
            b = open(q, "rb").read(); I, J = (np.frombuffer(v[-s.ix:-4], "<u8").reshape(M, -1, 2) for v in (b, g)); assert len(b) == len(g) and (I[:a] == J[:a]).all() and (I[a:] == 2 ** 64 - 1).all() and all(b[o:o + n] == g[o:o + n] for o, n in I[:a].reshape(-1, 2).tolist() if o != 2 ** 64 - 1); assert a == M or b[-4:] == scanget.crc32c(b[-s.ix:-4]).to_bytes(4, "little")
            lim = max([int(o) + int(n) for o, n in J[:a].reshape(-1, 2) if o != 2 ** 64 - 1], default=0); assert all(e <= lim or a0 >= len(g) - s.ix for p, a0, e in ASKED[n:] if p == "/s/" + s.name(k)), (k, E)
    assert scanget.crc32c(b"123456789") == 0xE3069283; no = []
    def stop(m): no.append(m); raise SystemExit
    d = t + "/o/"; os.makedirs(d); s = scan(d, 2, Q + 3 * C, stop); a = threading.Thread(target=s.need, args=([((1, 1, 0), [0])], 0, lambda: not no), daemon=True); a.start(); a.join(20); assert no and "not in order" in no[0]; print("with an end: only the rows below it, asked for and in the index; a file out of order is refused")
assert NOW[1] <= 6; print("at most", NOW[1], "requests at once\nscanget: PASS")
