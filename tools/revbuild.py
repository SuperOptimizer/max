"""revbuild.py VERDICTS.tsv OUTDIR [--unsure keep] [--unjudged keep] [--only SET,...] [--check] [--all]: the review's file (set, canvas, verdict, note) to a training list. Every set with a canvas taken out is made
again in OUTDIR (never set/: the released files stay) with the flags of its first build; a set kept whole is used as released; one dropped whole, or a fragment dropped, loses its line. Canvases marked unsure are left out unless
--unsure keep. Canvases without a verdict stay in if others of their set were judged; a set without any verdict is written as a comment (# not judged) unless --unjudged keep. OUTDIR/items-train.tsv and items-val.tsv are the lists
(paths as in data/items-*.tsv: the new sets, named -r, go beside the released ones in the training machine's set/), items-local.tsv both with this machine's paths for dry runs, OUTDIR/report.txt the counts and times.
A set already built in OUTDIR from the same verdicts is not built again; other verdicts want another OUTDIR.
--check: the canvases taken out are built alone, and every voxel that differs from the released set must lie in them. --all builds the sets without a canvas taken out as well: they must come out equal to the released ones."""
import collections, glob, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hlabels, labels3d as L, revrender as r
sys.stdout.reconfigure(encoding="utf8")
FLAGS = {"0139-org9": ["--rim", ".2"], "0358-tschudi": ["--zmax", "9317"], "0846a-prize": ["--rim", ".08"], "0846b-chen": ["--rim", ".08"]}   # beyond the zones, --edge and the canvases always left out
def read(f):
    """{(set, canvas): (verdict, note)}; lines end at a line feed and nowhere else: a note may hold any other sign"""
    V = {}
    for i, l in enumerate(open(f, encoding="utf-8-sig", newline="").read().split("\n")):
        if not i or not l.strip(): continue
        s, c, v, t = (l.rstrip("\r").split("\t") + [""] * 4)[:4]
        if v not in ("keep", "drop", "unsure", ""): raise SystemExit(f"line {i + 1}: verdict {v!r}")
        V[s, c] = (v, t)
    return V
def names(s): return list(json.load(open(f"{r.R}/review/meta/{s}.json", encoding="utf8")))
def items():
    """set key -> (item line's fields, held out)"""
    O = {}
    for f in sorted(glob.glob(r.R + "/data/items-*.tsv")):
        for l in open(f, encoding="utf8").read().splitlines():
            if l and l[0] != "#": t = l.split("\t"); O["0814-studio" if t[0] == "0814-studio-x46527" else t[0].replace("pherc0500p2", "0500p2")] = (t, f.endswith("items-val.tsv"))
    return O
def chunks(p): return {tuple(map(int, os.path.basename(f).split("."))): f for f in glob.glob(p + "/*.*.*")}
def get(D, k): return L.un(open(D[k], "rb").read()) if k in D else np.zeros((128,) * 3, np.uint8)
def tri(v): return np.array([(v > 127).sum(), ((v > 0) & (v < 128) & (v != 2)).sum(), (v == 2).sum()], np.int64)
def compare(old, new, gone):
    """counts of both, of what went and came, and the differing voxels outside the canvases taken out"""
    A, B_, G = chunks(old), chunks(new), chunks(gone) if gone else {}; n = np.zeros((2, 3), np.int64); lost = np.zeros(3, np.int64); came = lost.copy(); stray = 0
    for k in A.keys() | B_.keys():
        a, b = get(A, k), get(B_, k); n[0] += tri(a); n[1] += tri(b); d = a != b
        if d.any(): stray += int((d & (get(G, k) == 0)).sum()); lost += tri(a[d]); came += tri(b[d])
    return n, lost, came, stray
def build(s, out, no, only=None):
    ct, la, zs, _, carry, left = r.S[s]; sh = json.load(open(f"{r.R}/set/{la}.zarr/.zarray"))["shape"]; t = time.time(); key = "\n".join([*sorted(no), "only", *sorted(only or [])]); done = out[:-5] + ".done"; full = out[:-5] + "-uncut.zarr" if s == "0814-studio" else out
    if os.path.exists(done):
        if open(done, encoding="utf8").read() == key: return 0
        raise SystemExit(f"{out} was built from other verdicts: give another OUTDIR")
    Z = [z.replace(r.R + "/", "") for z in zs] if only is None else [d for z in zs for d in ([z] if os.path.exists(z + "/record.json") else hlabels.canvases([z])) if os.path.basename(d) in only]
    c = [sys.executable, "-W", "ignore", "tools/labels3d.py", full, ",".join(map(str, sh)), *Z, *FLAGS.get(s, [])]; no = [*("=" + n for n in no), *left]
    if no and only is None: c += ["--not", ",".join(no)]
    if carry: c += ["--edge", "dl/ct/" + ct]
    with open(out[:-5] + ".log", "w", encoding="utf8") as g:
        subprocess.run(c, cwd=r.R, check=True, stdout=g, stderr=g)
        if full != out: subprocess.run([sys.executable, "lab/cut46527.py", "write", full, out], cwd=r.R, check=True, stdout=g, stderr=g)
    open(done, "w", encoding="utf8", newline="\n").write(key); return time.time() - t
def main():
    a = sys.argv[1:]; opt = {"--unsure": "", "--unjudged": "", "--only": ""}
    for k in opt:
        if k in a: i = a.index(k); opt[k] = a[i + 1]; del a[i:i + 2]
    chk, al = "--check" in a, "--all" in a; f, out = [x for x in a if x[:2] != "--"]; out = os.path.abspath(out).replace("\\", "/")
    if os.path.normcase(out).startswith(os.path.normcase(r.R + "/set")): raise SystemExit("not into set/: the released files stay")
    os.makedirs(out, exist_ok=True); V = read(f); IT = items(); lists = {False: [], True: []}; loc = {}; rep = open(out + "/report.txt", "a", encoding="utf8", newline="\n")
    def say(*x): print(*x, flush=True); print(*x, file=rep, flush=True)
    known = {s: names(s) for s in [*r.S, *r.F] if os.path.exists(f"{r.R}/review/meta/{s}.json")}
    for s, c in V:
        if c not in known.get(s, ()): raise SystemExit(f"no such canvas on the page: {s}/{c}")
    for s, N in known.items():
        if opt["--only"] and s not in opt["--only"].split(","): continue
        q = [V.get((s, n), ("", ""))[0] for n in N]; o = collections.Counter(q); bad = [n for n, v in zip(N, q) if v == "drop" or v == "unsure" and opt["--unsure"] != "keep"]
        if s not in IT: say(s, "has no item line: skipped"); continue
        t, held = list(IT[s][0]), IT[s][1]; line = f"{s}: {len(N)} canvases, keep {o['keep']}, drop {o['drop']}, unsure {o['unsure']}, no verdict {o['']}"
        if not any(q) and opt["--unjudged"] != "keep": lists[held].append("# not judged: " + "\t".join(t)); say(line, "| not judged: a comment in the list"); 
        elif len(bad) == len(N) or bad and s in r.F: say(line, "| out whole: no line"); continue
        if s in r.S and (bad or al):
            la = r.S[s][1]; n = f"{out}/{la}-r.zarr"; old = f"{r.R}/set/{la}.zarr"; sec = build(s, n, bad); line += f" | built in {sec:.0f} s" if sec else " | built before"
            if chk:
                g = f"{out}/{la}-gone.zarr" if bad else None
                if g: build(s, g, [], bad)
                (x, y), lost, came, stray = compare(old, n, g); line += f" | ink, blank, by place: released {x.tolist()}, now {y.tolist()}; changed voxels were {lost.tolist()}, are {came.tolist()}; outside the canvases taken out {stray}"
            t[8] = f"set/{la}-r.zarr,set/{la}-r-c8.zarr"; loc[t[8]] = f"{n},{n[:-5]}-c8.zarr"; t[0] += "-r" if bad else ""; t[7] += f" (review: {len(bad)} canvases taken out)" if bad else ""
        if any(q) or opt["--unjudged"] == "keep": lists[held].append("\t".join(t)); say(line)
        elif al and s in r.S: say(line)
    for h, n in ((False, "train"), (True, "val")): open(f"{out}/items-{n}.tsv", "w", encoding="utf8", newline="\n").write(f"# from {os.path.basename(f)} by tools/revbuild.py" + (", HELD OUT: for --val only" if h else "") + "\n" + "".join(l + "\n" for l in lists[h]))
    with open(out + "/items-local.tsv", "w", encoding="utf8", newline="\n") as g:
        for l in lists[False] + lists[True]:
            if l[0] != "#": t = l.split("\t"); t[1] = f"{r.R}/dl/{t[1]}"; t[4] = t[4] if t[4] == "-" else f"{r.R}/{t[4]}"; t[8] = loc.get(t[8]) or ",".join(f"{r.R}/{p}" for p in t[8].split(",")); g.write("\t".join(t) + "\n")
    for (s, c), (v, t) in V.items():
        if t: say("note:", f"{s}/{c}", v or "no verdict", "|", t)
if __name__ == "__main__": main()
