"""autoup.py: runs day and night. Finished boxes of every strip that may go public leave the private store for ash2txt over a verified rented machine (win/spot/verified.tsv, written by spot.py: label, vast id, address, port, end); when a strip is whole there, boxes.csv and the last README follow.
May go: a strip with strips/ID/AUTO (its job's name in it; lay.sh writes it) and strips/ID/GO, and without strips/ID/HOLD. lay.sh puts GO at once for every strip, contest scroll or not (28 December 2026)"""
import os, sys, time, glob, subprocess, json, shutil
H = os.path.expanduser("~").replace(chr(92), "/"); os.chdir(H + "/inkgen/atlas"); sys.path.insert(0, H + "/max-wt/atlas/tools/atlas/way")
import way
Y = H + "/inkgen/atlas/venv/Scripts/python.exe"; JOBS = H + "/win/spot/jobs/"; READY = {}; SAID = {}
def say(*a): print(time.strftime("%d %H:%M", time.gmtime()), *a, flush=True)
def rd(f): return set(open(f).read().split()) if os.path.exists(f) else set()
def machines():
    try: L = [l.rstrip("\n").split("\t") for l in open(H + "/win/spot/verified.tsv") if l.strip()]
    except OSError: return []
    L = [l for l in L if len(l) > 4 and not any(k in l[0] for k in ("wind24", "dense1", "ink7", "1218", "0211") + (("max-spot-lay",) if os.path.exists(H + "/win/spot/in/no-upload-over-lay") else ())) and float(l[4]) - time.time() > 2700 and os.path.exists(f"{H}/win/spot/known-{l[1]}")]
    return sorted(L, key=lambda l: ("max-spot-lay" not in l[0], -float(l[4])))
def ready(m):
    if time.time() - READY.get(m[1], 0) < 3 * 3600: return True
    r = subprocess.run(["sh", "strips/upbox.sh", m[1], m[2], m[3]], capture_output=True, text=True, timeout=900)
    if "READY" in r.stdout: READY[m[1]] = time.time(); say("machine ready", m[0]); return True
    say("machine not ready", m[0], r.stdout[-200:], r.stderr[-200:]); return False
def last(i):   # every box is there: the table and the README that says so
    J = way.spec(i); D = f"strips/{i}/"; P = json.load(open(D + "pics.json")); B = set().union(*P.values())
    if "ALL READ" not in open(D + "follow.log", encoding="utf8", errors="replace").read(): return   # the follower still puts pictures up
    if not os.path.exists(D + "far.json") and (len(glob.glob(D + "up/live/pictures/*.jpg")) < len(P) or not glob.glob(D + "up/live/overview*.jpg")): return   # (far.json: a rented machine drew and sent them)
    say(subprocess.run([Y, "strips/boxescsv.py", i], capture_output=True, text=True).stdout.strip())
    way.readme(i, J, f"whole. All {len(B)} boxes are read, and everything is here: `maps/`" + ("" if J["R"] or J["nolabels"] else ", `volumes/`") + f", `boxes.csv`, all {len(P)} pictures and the overview")
    for k in ("live", "seg"): shutil.copy(D + k + "/README.md", D + "up/" + k + "/README.md")
    for d, f, g in ((D + "up/live", J["maps"], "README.md,boxes.csv"), (D + "up/seg", J["seg"], "README.md")):
        r = subprocess.run(["sh", "new/up.sh", d, f, "--grow", g], capture_output=True, text=True).stdout.strip().split("\n")[-1]; say(i, r)
        if " 0 faults" not in r: return
    open(D + "ALLUP", "w").write(time.strftime("%d %H:%M UTC\n", time.gmtime())); say("ALL PUBLIC", i)
def one(i):
    D = f"strips/{i}/"
    if os.path.exists(D + "HOLD") or os.path.exists(D + "ALLUP") or not os.path.exists(D + "GO"): return
    j = open(D + "AUTO").read().strip()
    if not os.path.exists(JOBS + j + "/done.tsv"): return
    done = {l.split("\t")[1] for l in open(JOBS + j + "/done.tsv")}; every = {l.split("\t")[0] for l in open(JOBS + j + "/pieces.txt") if l.strip()}; left = done - rd(D + "sent.txt"); whole = every <= done
    if len(left) >= 10 or left and whole:
        M = machines()
        if not M:
            if time.time() - SAID.get(i, 0) > 3600: SAID[i] = time.time(); say("no verified machine for", len(left), "boxes of", i)
            return
        m = M[0]
        if not ready(m): return
        J = way.spec(i); E = dict(os.environ, ALIAS=m[1], N="6"); a = [Y, "-u", "strips/remote.py", i, j, J["maps"], m[2], m[3]]; say(i, len(left), "boxes over", m[0]); t = time.time()
        with open(D + "send.log", "a") as A, open(D + "send2.log", "a") as Z: p = subprocess.Popen(a, stdout=A, stderr=A, env=E); subprocess.run(a, stdout=Z, stderr=Z, env=dict(E, BACK="1", TD="t2")); p.wait()
        k = done & rd(D + "sent.txt"); say(i, len(k), "of", len(every), "boxes public, %.0f min" % ((time.time() - t) / 60)); left = done - k
    if whole and not left: last(i)
while 1:
    for g in sorted(glob.glob("strips/*/AUTO")):
        try: one(g.replace("\\", "/").split("/")[1])
        except Exception as e: say("FAULT", g, type(e).__name__, str(e)[:300])
    if "once" in sys.argv: break
    time.sleep(180)
