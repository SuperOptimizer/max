"""gam.py: the "serve" program of a gambiarra job (tools/rent/spot.py): a piece {"ct": URL of a scan's 4.8 um level, "r": [[z, y, x], ...]} is a list of regions of 2048^3 (tools/gam/plan.py); its answer the shards and chunks that
src/gam.c writes, below $OUTS/PIECE. While the card reads one piece the next one's scan is fetched. Env: GAM (the program), CKPT, SCRATCH (a folder on a fast disk), N (requests at once), Q, OPT (more options for gam)."""
import json, os, shutil, subprocess, sys, threading, time
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from get import Scan
T, O, X = os.environ["TODO"], os.environ["OUTS"], os.environ.get("SCRATCH", "/root/gamct"); RG = 2048; shutil.rmtree(X, True); os.makedirs(X)
P = subprocess.Popen([os.environ["GAM"], "serve", os.environ["CKPT"], "--q", os.environ.get("Q", "8"), "--threads", os.environ.get("CORES", "8"), *os.environ.get("OPT", "").split()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
say = lambda *a: print(time.strftime("%T", time.gmtime()), *a, flush=True)
class Piece(threading.Thread):
    """a piece's scan, region by region"""
    def __init__(s, n):
        super().__init__(daemon=True); s.n, s.a, s.cv, s.at, s.err, s.b, s.t = n, json.load(open(f"{T}/{n}.json")), threading.Condition(), 0, None, 0, 0; s.a = s.a.get("arg", s.a); s.R = s.a["r"]; s.d = f"{X}/{n}"; s.start()
    def run(s):
        try:
            t = time.time(); S = Scan(s.a["ct"], s.d, int(os.environ.get("N", "48"))); s.S = [min(RG, -(-(m - 0) // 64) * 64) for m in S.shape]; s.shape = S.shape
            for i, r in enumerate(s.R):
                n = S.box([v - 32 for v in r], [RG + 64] * 3)
                with s.cv: s.b += n; s.at = i + 1; s.t = time.time() - t; s.cv.notify_all()
        except Exception as e:
            with s.cv: s.err = f"{type(e).__name__}: {e}"; s.cv.notify_all()
    def region(s, i):
        with s.cv:
            while s.at <= i and not s.err: s.cv.wait(5)
            if s.err: raise OSError(s.err)
def todo(but=()): return next((f[:-5] for f in sorted((f for f in os.listdir(T) if f.endswith(".json")), key=lambda f: (os.path.getmtime(f"{T}/{f}") if os.path.exists(f"{T}/{f}") else 9e9, f)) if f[:-5] not in but and not any(os.path.exists(f"{O}/{f[:-5]}{e}") for e in ("", ".ok", ".bad"))), None)
nxt = None
while True:
    p, nxt = nxt, None
    if p is None:
        n = todo()
        if n is None: time.sleep(1); continue
        p = Piece(n)
    if not os.path.exists(f"{T}/{p.n}.json"): shutil.rmtree(p.d, True); continue   # (taken back)
    open(f"{O}/{p.n}.begun", "w").close(); o = f"{X}/out-{p.n}"; shutil.rmtree(o, True); t0 = time.time(); L = []
    try:
        for i, r in enumerate(p.R):
            p.region(i)
            if p.at == len(p.R) and nxt is None and (n := todo((p.n,))): nxt = Piece(n)
            d = [min(RG, -(-(m - v) // 64) * 64) for m, v in zip(p.shape, r)]; P.stdin.write(" ".join(map(str, [p.d, *r, *d, o])) + "\n"); l = P.stdout.readline()
            if not l.startswith("DONE"): raise SystemExit(f"gam ended: {P.wait()}")
            L.append(l.split(None, 2)[2].strip()); say(p.n, r, L[-1])
        os.makedirs(o, exist_ok=True); json.dump(dict(ct=p.a["ct"], regions=p.R, seconds=round(time.time() - t0, 1), fetched=p.b, fetch_s=round(p.t, 1), log=L), open(o + "/piece.json", "w")); os.rename(o, f"{O}/{p.n}"); open(f"{O}/{p.n}.ok", "w").close()
        say(p.n, "done in %.0f s; %.1f GB fetched in %.0f s" % (time.time() - t0, p.b / 1e9, p.t))
    except OSError as e:
        say(p.n, "failed:", e); shutil.rmtree(o, True); open(f"{O}/{p.n}.bad", "w").write(str(e))
    shutil.rmtree(p.d, True)
