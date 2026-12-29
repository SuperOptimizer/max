"""quick.py CKPT NNNN MAPS OUT [--views 4] [--cols A:B] [--strips strips.tsv] [--jobs N]     a first look at a whole strip with our own small ink net (docs/flat-ink.md): cut out of the scan, read as one sheet without seams, tables and pictures.
CKPT: the net (.nwc). NNNN: the scroll without PHerc. MAPS: the unwrap's folder of maps on ash2txt, PHercNNNN/representations/predictions/ink/NAME-studio-UNWRAP (only its boxes/*.npz are read, no reader's map). --cols: only so many cm along the strip.
OUT/maps/*.parquet, OUT/pictures, OUT/times.txt. Its maps are its own: never blended with V3, V4 and Studio or with V5, never labels, never in their place.
Half of --jobs each for two cutters that take turns at the boxes, so that one fetches while the other cuts. What was cut lies in OUT/cut until the maps are written, and goes then."""
import glob, os, re, shutil, subprocess, sys, threading, time
H = os.path.dirname(os.path.abspath(__file__)); R = H + "/../.."; NET = "12/18,36,72,108,144,144/1,2,2,3,2,1"
def main():
    a = sys.argv[1:]; opt = {}
    while any(v.startswith("--") for v in a): i = next(i for i, v in enumerate(a) if v.startswith("--")); opt[a[i][2:]] = a[i + 1]; del a[i:i + 2]
    ck, n, maps, out = a; out = os.path.abspath(out); J = int(opt.get("jobs", os.cpu_count() or 8)); os.makedirs(out + "/cut", exist_ok=True); t0 = time.time()
    E = dict(os.environ, BARE="1", NOLEARN="1", PIECE="768", THIN="7", NOWIRE=os.environ.get("NOWIRE", "1"), JOBS=str(max(1, J // 2)), LINES=os.environ.get("LINES", "24"))
    if "cols" in opt: E["COLS"] = opt["cols"]
    os.environ.update(BARE="1", NOLEARN="1", PIECE="768", NOWIRE=E["NOWIRE"]); sys.path.insert(0, H); import cut
    B = sorted(re.findall(rf'href="PHerc{n}-([^"/]+)\.npz"', cut.fetch(f"{cut.A}{maps.rstrip('/')}/boxes/").decode())); mu = threading.Lock(); bad = []; log = open(out + "/cut.log", "a")
    print(f"PHerc{n}: {len(B)} boxes", flush=True)
    def one(k):
        while True:
            with mu:
                if not B or bad: return
                b = B.pop(0)
            q = subprocess.run([sys.executable, "-u", H + "/cut.py", n, maps, out + "/cut", b], env=dict(E, TMPDIR=os.environ.get("TMPDIR", out)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            with mu: log.write(q.stdout); log.flush(); q.returncode and bad.append(b)
    T = [threading.Thread(target=one, args=(k,)) for k in range(2)]; [t.start() for t in T]; [t.join() for t in T]; t1 = time.time()
    if bad: raise SystemExit(f"could not be cut: {bad}; see {out}/cut.log. Run it again: what is there stays")
    L = sorted(f[:-4] for f in glob.glob(out + "/cut/*.idx")); open(out + "/list", "w").write("".join(f"{f} val 1\n" for f in L)); os.makedirs(out + "/raw", exist_ok=True)
    subprocess.run([cut.F2, "read", ck, out + "/list", out + "/raw", "--net", NET, "--logit", "1", "--strip", "8192", "--views", opt.get("views", "4")], check=True); t2 = time.time()
    subprocess.run([sys.executable, "-u", H + "/whole.py", maps, out, out + "/raw", "--net", "ink2d-small-2.8m (a quick look, not in place of V3, V4 and Studio)", *(["--strips", opt["strips"]] if "strips" in opt else [])], check=True, env=dict(os.environ, **({"COLS": opt["cols"]} if "cols" in opt else {}))); t3 = time.time()
    s = open(out + "/cut.log").read(); g = sum(float(v) for v in re.findall(r"scan (\d+) MB in", s)); w = f"cut out of the scan {t1 - t0:.0f} s ({g / 1000:.2f} GB fetched), read {t2 - t1:.0f} s, tables and pictures {t3 - t2:.0f} s, all {t3 - t0:.0f} s"
    open(out + "/times.txt", "w").write(w + "\n"); print(w); shutil.rmtree(out + "/cut"); shutil.rmtree(out + "/raw")
if __name__ == "__main__": main()
