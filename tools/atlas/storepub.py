"""storepub.py TMP [-n 6 | -f 4] < JOB: finished pieces of a rented job (spot.py: NNN-BOX.tar.zst with ink.py's maps BOX-NN.parquet, the label volume BOX.tar, times.json) from the private store straight to their folder on ash2txt, on a machine whose host is verified, several at a time.
JOB on stdin: a line of JSON, {"folder": "SCROLL/representations/predictions/ink/NAME", "links": [{path, sha256, size, url}, ..]} (spot.py links), then the ash2txt login; both stay in memory. "top": BAR or "BAR:END" in it: the volumes are cut in two there first (way/cuttop.py beside this file, 3 mm without labels below BAR): volumes/BOX.tar and volumes/HELDOUT-TOP/HELDOUT-TOP-BOX.tar. "side": ".b": a second run into the same folder at the same time, whose half-sent files have names of their own (NAME.b.part). "held": the volumes were cut on the card already (ink.py's TOP), so volumes/HELDOUT-TOP is made. "only": "maps" or "volumes": only these files go up this time, the others in a run of their own (the volumes are three quarters of the bytes and nobody waits for them). An archive's hash is checked, then its maps go to FOLDER/maps and its volume with a .sha256 to FOLDER/volumes (pub.py's rules: nothing there is written over), and every file is read back over HTTPS and must have the same sha256, also one that was there before.
-n: boxes side by side, each with its own connection. -f: so many boxes are fetched and opened at once, but one connection sends their files, four side by side on it, and one more reads them back: half of a box's time was the way to the server and back, and three quarters of the bytes that are fetched stay here when only the maps go up.
Prints a line of JSON a piece, {"piece", "ok", "bytes", "maps": {file: [pieces, pixels read]}, "volume", "why"}: from these the laptop makes boxes.csv and README.md. Needs pub.py beside it, paramiko, pyarrow, numpy, zstandard (with "top" numcodecs)"""
import concurrent.futures as cf, hashlib, io, json, multiprocessing as mp, os, re, shutil, sys, tarfile, time, urllib.request
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pub
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
class Hashed(io.RawIOBase):
    """a download that is hashed as it is read"""
    def __init__(s, u): s.r, s.h, s.n = urllib.request.urlopen(u, timeout=60), hashlib.sha256(), 0
    def readable(s): return True
    def readinto(s, b): d = s.r.read(len(b)); s.h.update(d); s.n += len(d); b[:len(d)] = d; return len(d)
def fetch(l, d):
    import zstandard
    h = Hashed(l["url"]); b = io.BufferedReader(h, 1 << 22); o = []
    with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(b), mode="r|") as t:
        for m in t:
            n = os.path.basename(m.name)
            if not m.isfile() or not n.endswith((".parquet", ".tar")): continue
            if not NAME.fullmatch(n) or n in o: raise ValueError("a name that does not belong there")
            with open(f"{d}/{n}", "wb") as g: shutil.copyfileobj(t.extractfile(m), g, 1 << 22)
            o.append(n)
    while b.read(1 << 22): pass
    if h.h.hexdigest() != l["sha256"]: raise ValueError("wrong hash")
    return o
def area(f):
    import numpy as np, pyarrow.parquet as pq
    n = s = 0
    for b in pq.ParquetFile(f).iter_batches(16, columns=["mask"]):
        for m in b.column(0): n += 1; s += int((np.frombuffer(m.as_buffer(), "u1") > 0).sum())
    return [n, s]
def ready(a):
    """a box out of the store, opened, cut and measured: (what is known of it, its folder, its files, their areas)"""
    F, l, T, top, only = a; A = {}; L = []; p = os.path.basename(l["path"])[:-8]; d = f"{T}/{p}"; r = dict(piece=p, ok=False, bytes=0, maps={}, volume=None)
    try:
        if not NAME.fullmatch(p): raise ValueError("a name that does not belong there")
        for t in range(3):
            shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
            try: L = fetch(l, d); break
            except (OSError, EOFError) as e:
                if t == 2: raise
                time.sleep(5)
        L = [x for x in L if not only or x.endswith(".parquet") == (only == "maps")]
        for n in [x for x in L if x.endswith(".HELDOUT-TOP.tar")]:   # (cut on the card already: ink.py's TOP)
            o = "HELDOUT-TOP/HELDOUT-TOP-" + n.replace(".HELDOUT-TOP", ""); os.makedirs(f"{d}/HELDOUT-TOP", exist_ok=True); os.replace(f"{d}/{n}", f"{d}/{o}"); L.remove(n); L.append(o); top = 0
        for n in [x for x in L if top and x.endswith(".tar")]:
            import cuttop; r["cut"] = cuttop.cut(top, 3., f"{d}/c", f"{d}/{n}"); os.remove(f"{d}/{n}"); L.remove(n)
            for x, o in ((f"c/{n}", n), (f"c/HELDOUT-TOP/HELDOUT-TOP-{n}", f"HELDOUT-TOP/HELDOUT-TOP-{n}")):
                if os.path.exists(f"{d}/{x}"): os.makedirs(os.path.dirname(f"{d}/{o}"), exist_ok=True); os.replace(f"{d}/{x}", f"{d}/{o}"); L.append(o)
        for n in [x for x in L if x.endswith(".tar")]:
            h = hashlib.sha256()
            with open(f"{d}/{n}", "rb") as g:
                while b := g.read(1 << 22): h.update(b)
            with open(f"{d}/{n}.sha256", "w", newline="\n") as g: g.write(f"{h.hexdigest()}  {os.path.basename(n)}\n")
            L.append(n + ".sha256")
        A = {n: area(f"{d}/{n}") for n in L if n.endswith(".parquet")}
    except (Exception, SystemExit) as e: r["why"] = why(e)
    return r, d, [] if "why" in r else L, A
def why(e): return re.sub(r"https?://\S+", "URL", f"{type(e).__name__}: {e}")[:200]   # (a signed link must not get into a log)
def goal(F, n): return f"{pub.TOP}{F}/{'maps' if n.endswith('.parquet') else 'volumes'}/{n}"
def check(F, d, n, q, r, A):   # q: what pub.put said
    if not pub.same(f"{d}/{n}", goal(F, n)): raise ValueError(f"{n} is not the same read back")
    r["bytes"] += os.path.getsize(f"{d}/{n}") if q != "there" else 0
    if n in A: r["maps"][n] = A[n]
    if n.endswith(".tar"): r["volume"] = r["volume"] or os.path.basename(n).replace("HELDOUT-TOP-", "")
def piece(a):
    r, d, L, A = ready(a)
    try:
        for n in L: check(a[0], d, n, pub.put(f"{d}/{n}", goal(a[0], n), False), r, A)
    except (Exception, SystemExit) as e: r["why"] = why(e)
    r["ok"] = "why" not in r; shutil.rmtree(d, ignore_errors=True); return r
def together(boxes, F):
    """the boxes that ready() gives, sent over one connection, four files at a time, and read back over another; gives each one's line as soon as it is whole"""
    def back(r, d, L, A, S):
        try:
            for n, s in zip(L, S): check(F, d, n, s.result(), r, A)
        except (Exception, SystemExit) as e: r["why"] = why(e); [s.cancel() for s in S]; cf.wait(S)
        r["ok"] = "why" not in r; shutil.rmtree(d, ignore_errors=True); return r
    with cf.ThreadPoolExecutor(4) as send, cf.ThreadPoolExecutor(1) as read:
        W = []
        for r, d, L, A in boxes:
            W.append(read.submit(back, r, d, L, A, [send.submit(pub.put, f"{d}/{n}", goal(F, n), False) for n in L]))
            while W and W[0].done(): yield W.pop(0).result()
        for w in W: yield w.result()
def main():
    T = sys.argv[1]; N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 6; X = int(sys.argv[sys.argv.index("-f") + 1]) if "-f" in sys.argv else 0; J = json.loads(sys.stdin.readline()); login = sys.stdin.read(); F = J["folder"].strip("/"); L = [l for l in J["links"] if l["path"].endswith(".tar.zst")]
    if not pub.OK.fullmatch(F) or ".." in F: raise SystemExit("not a folder of the scheme")
    S = J.get("side", ""); S = S if re.fullmatch(r"(\.[a-z0-9]{1,8})?", S) else sys.exit("not a side"); pub.init(login, S); [pub.mkdirs(f"{pub.TOP}{F}/{d}") for d in ("maps", "volumes", "volumes/HELDOUT-TOP")[:1 if "RESERVED" in F else 3 if J.get("top") or J.get("held") else 2]]; pub.drop(); os.makedirs(T, exist_ok=True); t0 = time.time(); b = bad = 0
    with mp.get_context("fork").Pool(X or N, pub.init, (login, S)) as p:   # (with -f the connection is made after the fork)
        o = p.imap_unordered(ready if X else piece, [(F, l, T, J.get("top") or 0, J.get("only") or "") for l in L])
        for r in together(o, F) if X else o: b += r["bytes"]; bad += not r["ok"]; print(json.dumps(r), flush=True)
    print(f"STOREPUB {len(L) - bad} of {len(L)} pieces, {b / 1e9:.2f} GB up, {bad} faults, {time.time() - t0:.0f} s", flush=True); sys.exit(bad > 0)
if __name__ == "__main__": main()
