"""serve.py: ink.py as a "serve" command of tools/rent/spot.py (docs/rent.md): boxes of a laid strip as pieces of a job. $TODO/BOX.json comes with {"arg": {"url", "sha256", "size"}}: one file with the box's plan and its part of the strip (tools/atlas/strip.py box). Answers: $OUTS/BOX/ with a parquet a chunk, BOX.tar (label volume, if the plan wants labels) and times.json, then the empty BOX.ok, or BOX.bad with the reason.
Env: RUN (a folder of its own), ink.py's own (INKSDK, NETS, STX, STUDIO_TILE, NWC_*, MAX_BOX, W: the folder with the weights; LABELS=all: a label volume of every box, whatever its plan says). JOBS and LIVE follow the machine if not given (.6 of its processors: with all of them the program that feeds the card is held up as well, 144 s a chunk against 118). Ends with ink.py; begun again it goes on where the files say. A box whose file is taken out of $TODO before ink.py has begun it is forgotten (another machine does it); one that is begun gets $OUTS/BOX.begun. The boxes are read in the order in which their files came"""
import hashlib, http.client, json, os, shutil, signal, subprocess, sys, threading, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); TODO, OUTS, RUN = (os.path.abspath(os.environ.get(k, ".")) for k in ("TODO", "OUTS", "RUN"))
def cores():
    """this machine's share of the host's processors: CORES (spot.py says it), else the cgroup's"""
    if os.environ.get("CORES"): return max(2, round(float(os.environ["CORES"])))
    d = "/sys/fs/cgroup/cpu"
    for f in (d + ".max",), (d + "/cpu.cfs_quota_us", d + "/cpu.cfs_period_us"):
        try: a, b = " ".join(open(q).read() for q in f).split(); return max(2, round(int(a) / int(b))) if int(a) > 0 else os.cpu_count()
        except (OSError, ValueError): pass
    return os.cpu_count()
def memory():
    m = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    try: m = min(m, int(open("/sys/fs/cgroup/memory.max").read()))
    except (OSError, ValueError): pass
    return m / 1e9
def fetch(a, say=None):
    for t in range(7):
        if say is not None: say["tries"] = t
        try:
            with urllib.request.urlopen(urllib.request.Request(a["url"], headers={"User-Agent": "python"}), timeout=60) as r: b = r.read()
            if len(b) == a["size"] and hashlib.sha256(b).hexdigest() == a["sha256"]: return b
        except (OSError, http.client.HTTPException): pass   # (a line that is closed half way raises IncompleteRead, which is no OSError: it once ended the whole program, 29 December 2026)
        time.sleep(float(os.environ.get("FETCH_S", "2")) * 2 ** t)
    raise OSError("cannot fetch the box's file whole")
def get(b, a, F):
    """a box's file on a thread of its own, so that a slow or broken one holds up neither the card nor the boxes that are here: F[b] gets "data" or "why". A daemon: it never keeps the program from ending"""
    q = F[b] = dict(t=time.time())
    def go():
        try: q["data"] = fetch(a, q)
        except Exception as e: q["why"] = f"{type(e).__name__}: {e}"
    threading.Thread(target=go, daemon=True).start()
def lists(J):
    """ink.py's side: the lists NAME.json in J by their names, each moved to J/taken/ before it is begun: what still lies in J nobody has touched. What a run that ended had taken is read again (ink.py passes over chunks that are done). A file STOP ends it"""
    T = J + "/taken"; os.makedirs(T, exist_ok=True); [os.replace(f"{T}/{f}", f"{J}/{f}") for f in os.listdir(T)]
    while True:
        q = sorted(f for f in os.listdir(J) if f[-5:] == ".json")
        if q:
            try: os.replace(f"{J}/{q[0]}", f"{T}/{q[0]}")
            except FileNotFoundError: continue   # (taken back just now)
            with open(f"{T}/{q[0]}") as g: L = json.load(g)
            yield L
        elif os.path.exists(J + "/STOP"): return
        else: time.sleep(1)
def main():
    from strip import unbox
    shutil.rmtree(RUN + "/jobs", True); [os.makedirs(f"{RUN}/{k}", exist_ok=True) for k in ("jobs", "done", "out", "vol", "pieces")]; W = {}; F = {}; job = None; at = 0; n = 0
    if not os.path.exists(RUN + "/w"): os.symlink(os.path.abspath(os.environ["W"]), RUN + "/w")
    # (the lists of a run before are gone: every open box is listed anew, and two copies of one would run side by side)
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))
    def bad(b, why): open(f"{OUTS}/{b}.bad.t", "w").write(why); os.replace(f"{OUTS}/{b}.bad.t", f"{OUTS}/{b}.bad"); W.pop(b, None)
    def came(f):
        try: return os.stat(f"{TODO}/{f}").st_mtime_ns, f
        except OSError: return 0, f
    def rows(w): [os.path.exists(f := f"{RUN}/pieces/{t['row']}.npz") and os.remove(f) for q in w["L"] for t in q["t"]]
    try:
        while True:
            for b, w in list(W.items()):
                if w["on"]: continue
                if not os.path.exists(w["f"]): w["on"] = 1; open(f"{OUTS}/{b}.begun", "w").close()
                elif not os.path.exists(f"{TODO}/{b}.json"):
                    try: os.remove(w["f"])
                    except FileNotFoundError: continue   # (ink.py was quicker: it is done to its end)
                    rows(W.pop(b)); print(time.strftime("%T", time.gmtime()), b, "taken back before it was begun", flush=True)
            [F.pop(b) for b in list(F) if not os.path.exists(f"{TODO}/{b}.json")]   # (taken back while it came)
            for f in sorted((q for q in os.listdir(TODO) if q[-5:] == ".json"), key=came):
                b = f[:-5]
                if b in W or any(os.path.exists(f"{OUTS}/{b}{e}") for e in ("", ".ok", ".bad")): continue
                if b not in F:
                    if sum("data" not in q and "why" not in q for q in F.values()) >= 3: break
                    try: a = json.load(open(f"{TODO}/{f}")); get(b, a.get("arg", a), F)
                    except (OSError, ValueError, AttributeError) as e: bad(b, f"{type(e).__name__}: {e}")
                    continue
                q = F[b]
                if "why" in q: F.pop(b); bad(b, q["why"]); continue
                if "data" not in q:
                    if time.time() - q["t"] < 15 and not q.get("tries"): break   # (the order of the files is kept, but nobody waits for a box that comes slowly or not at all)
                    continue
                try: L, J = unbox(F.pop(b)["data"], RUN); os.environ.get("LABELS") == "all" and not J.get("reserved") and not J.get("nolabels") and [t.update(lab=True) for c in L for t in c["t"]]
                except (OSError, ValueError, KeyError) as e: bad(b, f"{type(e).__name__}: {e}"); continue
                if os.path.exists(RUN + "/strip.json") and json.load(open(RUN + "/strip.json")) != J: bad(b, "a box of another strip"); continue
                json.dump(J, open(RUN + "/strip.json", "w")); J.get("air") and json.dump(J["air"], open(RUN + "/air.json", "w")); W[b] = dict(L=L, t=time.time(), on=0, f=f"{RUN}/jobs/{int(time.time() * 10):012d}-{n:04d}-{b}.json"); n += 1
                with open(f"{RUN}/jobs/{b}.t", "w") as g: json.dump(L, g)
                os.replace(f"{RUN}/jobs/{b}.t", W[b]["f"])
            if W and job is None:
                json.dump([], open(RUN + "/plan.json", "w")); m = memory(); e = {**os.environ, "JOBSDIR": RUN + "/jobs", "JOBS": os.environ.get("JOBS") or str(max(4, round(.6 * cores()))), "LIVE": os.environ.get("LIVE") or ("2" if m < 45 else "3" if m < 75 else "4")}
                at = os.path.getsize(RUN + "/ink.log") if os.path.exists(RUN + "/ink.log") else 0; job = subprocess.Popen([sys.executable, "-W", "ignore", "-u", H + "/ink.py", RUN], env=e, stdout=open(RUN + "/ink.log", "a"), stderr=subprocess.STDOUT, start_new_session=True)
            if job is not None:
                with open(RUN + "/ink.log", errors="replace") as g: g.seek(at); log = g.read()
                for b, w in list(W.items()):
                    c = [q["name"] for q in w["L"]]; box = w["L"][0]["box"]; k = [l for l in log.splitlines() if "FAILED" in l and box in l]
                    if k: bad(b, k[0][:300]); continue
                    if not all(os.path.exists(f"{RUN}/done/{q}.json") for q in c): continue
                    v = f"{RUN}/vol/{box}.tar"; top = v[:-4] + ".HELDOUT-TOP.tar"; lab = any(t["lab"] for q in w["L"] for t in q["t"])
                    if lab and not os.path.exists(v) and f"no labels in {box}" not in log: continue
                    o = f"{RUN}/ready-{b}"; shutil.rmtree(o, True); os.makedirs(o); [os.link(f"{RUN}/out/{e}{q}.parquet", f"{o}/{e}{q}.parquet") for q in c for e in ("", "fine-") if not e or os.path.exists(f"{RUN}/out/{e}{q}.parquet")]; [os.link(q, f"{o}/{os.path.basename(q)}") for q in (v, top) if os.path.exists(q)]
                    json.dump(dict(seconds=time.time() - w["t"], chunks=[{k: x for k, x in json.load(open(f"{RUN}/done/{q}.json")).items()} for q in c]), open(o + "/times.json", "w")); os.rename(o, f"{OUTS}/{b}"); open(f"{OUTS}/{b}.ok", "w").close()
                    rows(w); [os.remove(f) for q in c for e in ("", "fine-") if os.path.exists(f := f"{RUN}/out/{e}{q}.parquet")]; [os.remove(q) for q in (v, top) if os.path.exists(q)]; W.pop(b); print(time.strftime("%T", time.gmtime()), b, "done in %.0f s" % (time.time() - w["t"]), flush=True)
                if job.poll() is not None: sys.exit("ink.py ended with %d: %s" % (job.returncode, log[-600:]))
            time.sleep(1)
    finally:
        if job is not None and job.poll() is None:
            os.killpg(job.pid, signal.SIGTERM)
if __name__ == "__main__": main()
