"""serveink.py: tools/atlas/serve.py and the lists it hands to ink.py, with a small stand-in for ink.py: boxes come in the order of their files; a box taken back before it is begun is not read; what is begun and then taken back is read to its end; after a restart nothing is lost and nothing whole is read twice; and ink.py alone, begun again, reads again what it had taken and not finished.   python tests/serveink.py"""
import hashlib, http.server, json, os, shutil, subprocess, sys, tempfile, threading, time
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = tempfile.mkdtemp(prefix="serveink-"); os.makedirs(D + "/a"); shutil.copy(H + "/tools/atlas/serve.py", D + "/a/serve.py")
open(D + "/a/strip.py", "w").write("""import json, os
def unbox(b, d):
    q = json.loads(b); [open(f"{d}/pieces/{t['row']}.npz", "w").close() for c in q for t in c["t"]]; return q, {}
""")
open(D + "/a/ink.py", "w").write("""import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import serve; D = sys.argv[1]
for L in serve.lists(os.environ["JOBSDIR"]):
    for c in L:
        if os.path.exists(f"{D}/done/{c['name']}.json"): continue
        assert all(os.path.exists(f"{D}/pieces/{t['row']}.npz") for t in c["t"]); print("ct", c["name"], flush=True); time.sleep(.4); open(f"{D}/out/{c['name']}.parquet", "w").close(); open(f"{D}/done/{c['name']}.json", "w").write("{}"); print("DONE", c["name"], flush=True)
""")
open(D + "/run.py", "w").write("""import os, runpy, sys
if os.name == "nt": os.sysconf = lambda n: 1 << 18; os.symlink = lambda a, b: os.makedirs(b); os.killpg = lambda p, s: os.kill(p, s)
runpy.run_path(sys.argv[1], run_name="__main__")
""")
def box(n): return json.dumps([dict(name=f"{n}-{i:02d}", box=n, t=[dict(row=f"{n}{i}", lab=False)]) for i in range(3)]).encode()
B = {n: box(n) for n in "abcdefgh"}; SEEN = []
class S(http.server.BaseHTTPRequestHandler):
    def do_GET(s):   # "h" always breaks off half way, "g" the first time
        k = s.path[1:]; b = B[k]; SEEN.append(k); s.send_response(200); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b if k != "h" and (k != "g" or SEEN.count(k) > 1) else b[:len(b) // 2])
    def log_message(s, *a): pass
W = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S); threading.Thread(target=W.serve_forever, daemon=True).start()
T, O, R = D + "/todo", D + "/outs", D + "/run"; os.makedirs(T); os.makedirs(O); E = {**os.environ, "TODO": T, "OUTS": O, "RUN": R, "W": D, "JOBS": "1", "LIVE": "1", "FETCH_S": ".05"}
def put(n): open(f"{T}/{n}.t", "w").write(json.dumps(dict(arg=dict(url=f"http://127.0.0.1:{W.server_port}/{n}", size=len(B[n]), sha256=hashlib.sha256(B[n]).hexdigest())))); os.replace(f"{T}/{n}.t", f"{T}/{n}.json"); time.sleep(.02)
def start(): return subprocess.Popen([sys.executable, D + "/run.py", D + "/a/serve.py"], env=E)
def log(): return [l.split()[1] for l in open(R + "/ink.log") if l.startswith("ct ")] if os.path.exists(R + "/ink.log") else []
def until(f, s=30):
    t = time.time()
    while not f(): assert time.time() - t < s, (log(), os.listdir(O), os.listdir(R + "/jobs")); time.sleep(.03)
def halt(p):   # as the machine's worker does it: the command and all it began
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else: p.terminate()
    p.wait(); time.sleep(.3)
[put(n) for n in "dbac"]; p = start()
try:
    until(lambda: os.path.exists(O + "/d.begun")); os.remove(T + "/a.json"); os.remove(T + "/d.json"); until(lambda: os.path.exists(O + "/b.ok"))   # a waits, d is begun
    assert os.path.exists(O + "/d.ok"); until(lambda: "c-01" in log()); assert not any(q.startswith("a") for q in log()) and not any(f.startswith("a") for f in os.listdir(R + "/pieces")), log()
    os.remove(T + "/b.json"); put("e"); put("a"); halt(p); n = len(log()); p = start(); until(lambda: all(os.path.exists(f"{O}/{q}.ok") for q in "ace"))
    L = log(); assert [q for i, q in enumerate(L) if q not in L[:i]] == [f"{b}-{i:02d}" for b in "dbcea" for i in range(3)], L; assert len(L) - 15 <= 1 and not [q for q in L if q[0] in "db" and L.count(q) > 1], L   # the chunk in hand is read again, no other
    put("h"); put("g"); os.remove(T + "/c.json"); B["c2"] = box("c2"); put("c2"); until(lambda: os.path.exists(O + "/g.ok") and os.path.exists(O + "/c2.ok") and os.path.exists(O + "/h.bad")); assert "IncompleteRead" in open(O + "/h.bad").read() or "cannot fetch" in open(O + "/h.bad").read(); assert p.poll() is None and not os.path.exists(O + "/h.ok") and SEEN.count("h") == 7   # one box that cannot be fetched ends nothing and holds up nobody
finally: halt(p)
J = D + "/jobs"; os.makedirs(J); os.makedirs(D + "/alone/done"); [os.makedirs(D + "/alone/" + k) for k in ("out", "pieces")]; [open(f"{D}/alone/pieces/f{i}.npz", "w").close() for i in range(3)]; open(J + "/1.json", "wb").write(B["f"]); open(J + "/STOP", "w").close()
def ink(**k): return subprocess.Popen([sys.executable, D + "/a/ink.py", D + "/alone"], env={**os.environ, "JOBSDIR": J}, stdout=subprocess.PIPE, **k)
q = ink(); q.stdout.readline(); q.stdout.readline(); q.kill(); q.wait(); assert os.listdir(J + "/taken") == ["1.json"]; a = ink().communicate()[0].decode().split(); assert a[-1] == "f-02" and "f-00" not in a and sorted(os.listdir(D + "/alone/done")) == [f"f-{i:02d}.json" for i in range(3)], a
print("ok   serve.py and ink.py's lists"); shutil.rmtree(D, True)
