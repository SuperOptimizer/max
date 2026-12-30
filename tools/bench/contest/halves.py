"""halves.py give|take OUT LIST CARRY: one strip moved by two machines at once (tools/onface.py, docs/fibre.md, 15). Stretches do not read each other, so any machine may compute any of them; one machine puts them into the whole and has the last look.
OUT is onface.py's folder on this machine as its programs name it (out/NAME), LIST the stretches of the second machine ("8-14" or "3,8-14"; "8-99": from 8 on), CARRY a folder: what lies there on the second machine has to come to the first, by whatever way there is (files are whole once their .sum is there; what is still being written ends in .part).
take    on the first machine, begun before onface.py: holds the stretches of LIST (its own number stands in their notes), and lays each into its place as it comes. Stopped, or dead, it holds nothing any more: the programs there then compute those stretches themselves. UNTIL (hh:mm UTC): it lets go of what has not come by then.
give    on the second machine: names all stretches but LIST as done, so that onface.py's helpers (HELP=1) take only those, and packs each as it is ready. They wait for the first machine's OUT/work/grey.json: take puts it into GREY (a folder, as NAME.grey.json), give looks for it in GREY. KIT, HELPERS (4): it begins them itself.
A stretch goes over as its own columns and the 48 on either side that the join reads, bytes of one place apart, zstd: 64 MB for 3,120 x 3,584 nodes. Nothing is rounded."""
import sys, os, io, time, glob, tarfile, hashlib, numpy as np, zstandard as zs
do, O, LIST, C = sys.argv[1:5]; W = O + "/work"; ST = int(os.environ.get("STRETCH", "14336")); RIM = int(os.environ.get("RIM", "3072")); there = os.path.exists
N_ = os.path.basename(O); IN = sys.argv[5] if len(sys.argv) > 5 else next(f for f in (f"in/{N_}/s.txt", f"/root/in/{N_}/s.txt") if there(f)); h, w = (int(v) for v in open(IN).read().split()[:2]); K = list(range(0, w, ST)); K = K[:-1] if len(K) > 1 and w - K[-1] < ST // 4 else K; ends = lambda i: (K[i], K[i + 1] if i + 1 < len(K) else w)
L = sorted({i for p in LIST.split(",") for i in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1) if i < len(K)}); assert L and L[0] > 0, "the first stretch stays on the first machine"
F = (("xyz.f4", "f4", 3), ("g.u8", "u1", 1), ("moved.u8", "u1", 1), ("state.u8", "u1", 1), ("ct.u8", "u1", 1)); note = lambda i, e: f"{W}/k{i:03d}.{e}"
def say(*a): print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)
def part(i):   # where the stretch lies in its folder's files, and which of it goes over
    a, b = ends(i); A = max(a - RIM, 0); n = min(b + RIM, w) - A; return n, max(a - 48, 0) - A, min(b + 48, w) - A
def sha(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()
def pack(i, seen):
    n, p, q = part(i); f = f"{C}/{N_}-k{i:03d}.tar"; c = zs.ZstdCompressor(level=1, threads=8)
    with tarfile.open(f + ".part", "w") as t:
        def put(k, d): m = tarfile.TarInfo(k); m.size = len(d); t.addfile(m, io.BytesIO(d))
        for e, ty, z in F: x = np.ascontiguousarray(np.memmap(f"{W}/k{i:03d}/4.{e}", ty, "r", shape=(h, n, z))[:, p:q]); put(e, c.compress(np.moveaxis(x.view("u1").reshape(h, q - p, -1), 2, 0).tobytes()))
        for k in (f"rays{i:03d}.npz", f"holes{i:03d}.tsv"): put(k, open(f"{W}/{k}", "rb").read())
        for k in sorted(glob.glob(O + "/pictures/*.*")):
            if k not in seen: seen.add(k); put("pictures/" + os.path.basename(k), open(k, "rb").read())
    os.replace(f + ".part", f); open(f + ".sum.part", "w").write(sha(f)); os.replace(f + ".sum.part", f + ".sum"); say("stretch", i, "packed,", os.path.getsize(f) // 10 ** 6, "MB")
def lay(i):
    n, p, q = part(i); f = f"{C}/{N_}-k{i:03d}.tar"; D = f"{W}/k{i:03d}"
    if sha(f) != open(f + ".sum").read().strip(): return False
    os.makedirs(D, exist_ok=True); os.makedirs(O + "/pictures", exist_ok=True)
    with tarfile.open(f) as t:
        N = set(t.getnames()); R = lambda k: t.extractfile(k).read()
        for e, ty, z in F:
            s = np.dtype(ty).itemsize * z; x = np.frombuffer(zs.ZstdDecompressor().decompress(R(e), max_output_size=h * (q - p) * s), "u1").reshape(s, h, q - p); o = np.memmap(f"{D}/4.{e}", ty, "w+", shape=(h, n, z)); o[:] = np.nan if ty == "f4" else 0; o[:, p:q] = np.ascontiguousarray(np.moveaxis(x, 0, 2)).view(ty).reshape(h, q - p, z); o.flush()
        for k in (f"rays{i:03d}.npz", f"holes{i:03d}.tsv"): open(f"{W}/{k}", "wb").write(R(k))
        for k in N:
            if k.startswith("pictures/"): open(O + "/pictures/" + os.path.basename(k), "wb").write(R(k))
    open(note(i, "ready"), "w").close(); [there(note(i, e)) and os.remove(note(i, e)) for e in ("here", "run")]; say("stretch", i, "laid in its place"); return True
GREY = os.environ.get("GREY")
def over(a, b): os.makedirs(os.path.dirname(b), exist_ok=True); d = open(a, "rb").read(); open(b + ".part", "wb").write(d); os.replace(b + ".part", b)
os.makedirs(W, exist_ok=True); os.makedirs(C, exist_ok=True); left = [i for i in L if not there(note(i, "done"))]
if do == "take":
    for i in left: there(note(i, "ready")) or [open(note(i, e), "w").write(str(os.getpid())) for e in ("run", "here")]
    say("holds", left); left = [i for i in left if not there(note(i, "ready"))]; told = not GREY
    while left:
        if not told and there(W + "/grey.json"): over(W + "/grey.json", f"{GREY}/{N_}.grey.json"); told = True; say("the greys are out")
        if os.environ.get("UNTIL") and time.strftime("%H:%M", time.gmtime()) >= os.environ["UNTIL"]: [there(note(i, e)) and os.remove(note(i, e)) for i in left for e in ("here", "run")]; say("lets go of", left); break
        for i in list(left):
            f = f"{C}/{N_}-k{i:03d}.tar"
            if there(f + ".sum") and there(f) and lay(i): left.remove(i)
        time.sleep(2)
elif do == "give":
    [open(note(i, "done"), "w").close() for i in range(len(K)) if i not in L]; seen = set(); say("only", L, "of", len(K)); left = [i for i in L if not there(f"{C}/{N_}-k{i:03d}.tar.sum")]
    if k := os.environ.get("KIT"):   # its helpers, begun as movewatch.py begins them; the strip stands in SKIP there, or the watch takes it for its own
        sys.argv = ["", k]; sys.path.insert(0, k + "/tools/bench/contest"); import movewatch as m; m.ready(N_); G = [m.start(N_, "helper" + str(j or "")) for j in range(int(os.environ.get("HELPERS", "4")))]; say("helpers", *(p.pid for p in G))
    while left:
        if GREY and not there(W + "/grey.json") and there(f"{GREY}/{N_}.grey.json"): over(f"{GREY}/{N_}.grey.json", W + "/grey.json"); say("the greys are in")
        for i in list(left):
            if there(note(i, "ready")): pack(i, seen); left.remove(i)
        time.sleep(2)
say("all through")
