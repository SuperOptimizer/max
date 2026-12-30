"""storepub.py TMP [-n 6] < JOB: finished pieces of a rented job (spot.py: NNN-BOX.tar.zst with ink.py's maps BOX-NN.parquet, the label volume BOX.tar, times.json) from the private store straight to their folder on ash2txt, on a machine whose host is verified, several at a time.
JOB on stdin: a line of JSON, {"folder": "SCROLL/representations/predictions/ink/NAME", "links": [{path, sha256, size, url}, ..]} (spot.py links), then the ash2txt login; both stay in memory. "top": BAR or "BAR:END" in it: the volumes are cut in two there first (way/cuttop.py beside this file, 3 mm without labels below BAR): volumes/BOX.tar and volumes/HELDOUT-TOP/HELDOUT-TOP-BOX.tar. "side": ".b": a second run into the same folder at the same time, whose half-sent files have names of their own (NAME.b.part). "held": the volumes were cut on the card already (ink.py's TOP), so volumes/HELDOUT-TOP is made. "only": "maps" or "volumes": only these files go up this time, the others in a run of their own (the volumes are three quarters of the bytes and nobody waits for them). An archive's hash is checked, then its maps go to FOLDER/maps and its volume with a .sha256 to FOLDER/volumes (pub.py's rules: nothing there is written over), and every file is read back over HTTPS and must have the same sha256, also one that was there before.
Prints a line of JSON a piece, {"piece", "ok", "bytes", "maps": {file: [pieces, pixels read]}, "volume", "why"}: from these the laptop makes boxes.csv and README.md. Needs pub.py beside it, paramiko, pyarrow, numpy, zstandard (with "top" numcodecs)"""
import hashlib, io, json, multiprocessing as mp, os, re, shutil, sys, tarfile, time, urllib.request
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
def piece(a):
    F, l, T, top, only = a; p = os.path.basename(l["path"])[:-8]; d = f"{T}/{p}"; r = dict(piece=p, ok=False, bytes=0, maps={}, volume=None)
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
        for n in L:
            o = f"{pub.TOP}{F}/{'maps' if n.endswith('.parquet') else 'volumes'}/{n}"; q = pub.put(f"{d}/{n}", o, False)
            if not pub.same(f"{d}/{n}", o): raise ValueError(f"{n} is not the same read back")
            r["bytes"] += os.path.getsize(f"{d}/{n}") if q != "there" else 0
            if n.endswith(".parquet"): r["maps"][n] = area(f"{d}/{n}")
            if n.endswith(".tar"): r["volume"] = r["volume"] or os.path.basename(n).replace("HELDOUT-TOP-", "")
        r["ok"] = True
    except (Exception, SystemExit) as e: r["why"] = re.sub(r"https?://\S+", "URL", f"{type(e).__name__}: {e}")[:200]   # (a signed link must not get into a log)
    shutil.rmtree(d, ignore_errors=True); return r
def main():
    T = sys.argv[1]; N = int(sys.argv[sys.argv.index("-n") + 1]) if "-n" in sys.argv else 6; J = json.loads(sys.stdin.readline()); login = sys.stdin.read(); F = J["folder"].strip("/"); L = [l for l in J["links"] if l["path"].endswith(".tar.zst")]
    if not pub.OK.fullmatch(F) or ".." in F: raise SystemExit("not a folder of the scheme")
    S = J.get("side", ""); S = S if re.fullmatch(r"(\.[a-z0-9]{1,8})?", S) else sys.exit("not a side"); pub.init(login, S); [pub.mkdirs(f"{pub.TOP}{F}/{d}") for d in ("maps", "volumes", "volumes/HELDOUT-TOP")[:1 if "RESERVED" in F else 3 if J.get("top") or J.get("held") else 2]]; pub.drop(); os.makedirs(T, exist_ok=True); t0 = time.time(); b = bad = 0
    with mp.get_context("fork").Pool(N, pub.init, (login, S)) as p:
        for r in p.imap_unordered(piece, [(F, l, T, J.get("top") or 0, J.get("only") or "") for l in L]): b += r["bytes"]; bad += not r["ok"]; print(json.dumps(r), flush=True)
    print(f"STOREPUB {len(L) - bad} of {len(L)} pieces, {b / 1e9:.2f} GB up, {bad} faults, {time.time() - t0:.0f} s", flush=True); sys.exit(bad > 0)
if __name__ == "__main__": main()
