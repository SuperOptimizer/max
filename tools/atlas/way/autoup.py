"""autoup.py: runs day and night. Finished boxes of every strip that may go public leave the private store for ash2txt over a verified rented machine (win/spot/verified.tsv, written by spot.py: label, vast id, address, port, end); when a strip is whole there, boxes.csv and the last README follow.
May go: a strip with strips/ID/AUTO (its job's name in it; lay.sh writes it) and strips/ID/GO, and without strips/ID/HOLD. lay.sh puts GO at once for every strip, contest scroll or not (28 December 2026)"""
import os, sys, time, glob, subprocess, json, shutil, threading
H = os.path.expanduser("~").replace(chr(92), "/"); os.chdir(H + "/inkgen/atlas"); sys.path.insert(0, H + "/max-wt/atlas/tools/atlas/way")
import way
Y = H + "/inkgen/atlas/venv/Scripts/python.exe"; JOBS = H + "/win/spot/jobs/"; READY = {}; SAID = {}; BUSY = {}; LOCK = threading.Lock(); PREP = threading.Lock()   # BUSY: strip -> the machine that sends for it now
def say(*a): print(time.strftime("%d %H:%M", time.gmtime()), *a, flush=True)
def rd(f): return set(open(f).read().split()) if os.path.exists(f) else set()
def machines():
    try: L = [l.rstrip("\n").split("\t") for l in open(H + "/win/spot/verified.tsv") if l.strip()]
    except OSError: return []
    L = [l for l in L if len(l) > 4 and not any(k in l[0] for k in ("wind24", "dense1", "ink7", "1218", "0211", "max-spot-lay4-", "max-spot-lay3-") + (("max-spot-lay",) if os.path.exists(H + "/win/spot/in/no-upload-over-lay") else ())) and float(l[4]) - time.time() > 2700 and os.path.exists(f"{H}/win/spot/known-{l[1]}")]
    C = {}
    for f in glob.glob(JOBS + "*/state.json"):   # only the label, what a GB out costs and whether vast lists the machine as verified are read here
        try: C.update({k: (m.get("upc") or 9, m.get("ver")) for k, m in json.load(open(f)).get("m", {}).items()})
        except (OSError, ValueError): pass
    top = max([v[0] for k, v in C.items() if k.startswith("max-spot-lay2-")] or [.0027]); L = [l for l in L if l[0] in C and C[l[0]][1] == "verified" and C[l[0]][0] <= top + 1e-6]   # (30 December 2026: verified, and no machine whose traffic out costs more than lay2's)
    n = list(BUSY.values()); return sorted(L, key=lambda l: ("max-spot-lay" not in l[0], n.count(l[1]), "max-spot-lay5-" not in l[0], -float(l[4])))   # the laying machine that sends for the fewest strips
def ready(m):
    if time.time() - READY.get(m[1], 0) < 3 * 3600: return True
    r = subprocess.run(["sh", "strips/upbox.sh", m[1], m[2], m[3]], capture_output=True, text=True, timeout=900)
    if "READY" in r.stdout: READY[m[1]] = time.time(); say("machine ready", m[0]); return True
    say("machine not ready", m[0], r.stdout[-200:], r.stderr[-200:]); return False
def room(m):   # GB free where the boxes are unpacked; the laying work needs the disk too, so a machine under 40 GB is left alone
    r = subprocess.run(["ssh", "-p", m[3], "-i", H + "/.ssh/id_ed25519", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlias=" + m[1], "-o", f"UserKnownHostsFile={H}/win/spot/known-{m[1]}", "-o", "ConnectTimeout=20", "root@" + m[2], "df -BG --output=avail /root | tail -n 1"], capture_output=True, text=True, timeout=90, stdin=subprocess.DEVNULL).stdout.strip().rstrip("G")
    return int(r) if r.isdigit() else 0
def streams():   # files at a time from one machine, read anew each round from strips/UPLOAD-N: 4 (30 December 2026: at most 4 connections a machine while ash2txt answers slowly); over 6: a second run from the other end of the list
    try: return max(1, min(12, int(open("strips/UPLOAD-N").read())))
    except (OSError, ValueError): return 4
def last(i):   # every box is there: the table and the README that says so
    J = way.spec(i); D = f"strips/{i}/"; P = json.load(open(D + "pics.json")); B = set().union(*P.values())
    if not os.path.exists(D + "far.json") and "ALL READ" not in open(D + "follow.log", encoding="utf8", errors="replace").read(): return   # the follower still puts pictures up
    if not os.path.exists(D + "far.json") and (len(glob.glob(D + "up/live/pictures/*.jpg")) < len(P) or not glob.glob(D + "up/live/overview*.jpg")): return   # (far.json: a rented machine drew and sent them)
    say(subprocess.run([Y, "strips/boxescsv.py", i], capture_output=True, text=True).stdout.strip())
    V = rd(D + "volumes.txt"); later = sum(b + ".tar" not in V for b in B) if not (J["R"] or J["nolabels"]) and not done_v(i) else 0
    if later: way.readme(i, J, f"whole. All {len(B)} boxes are read; `maps/`, `boxes.csv`, all {len(P)} pictures and the overview are here. The label volumes (`volumes/`) follow: {len(B) - later} of {len(B)} boxes so far; `boxes.csv` says which")
    else: way.readme(i, J, f"whole. All {len(B)} boxes are read, and everything is here: `maps/`" + ("" if J["R"] or J["nolabels"] else ", `volumes/`") + f", `boxes.csv`, all {len(P)} pictures and the overview")
    for k in ("live", "seg"): shutil.copy(D + k + "/README.md", D + "up/" + k + "/README.md")
    for d, f, g in ((D + "up/live", J["maps"], "README.md,boxes.csv"), (D + "up/seg", J["seg"], "README.md")):
        r = subprocess.run(["sh", "new/up.sh", d, f, "--grow", g], capture_output=True, text=True).stdout.strip().split("\n")[-1]; say(i, r)
        if " 0 faults" not in r: return
    if later: open(D + "VOLS", "w").write("the label volumes are still to go up\n")
    elif os.path.exists(D + "VOLS"): os.remove(D + "VOLS")
    if not os.path.exists(D + "ALLUP"): open(D + "ALLUP", "w").write(time.strftime("%d %H:%M UTC\n", time.gmtime())); say("ALL PUBLIC", i, "(but for %d label volumes, which follow)" % later if later else "")
    else: say("VOLUMES PUBLIC", i)
def done_v(i):   # every box whose maps are public has had its volume sent, or has none
    D = f"strips/{i}/"; V = rd(D + "volumes.txt"); W = rd(D + "vsent.txt"); return all(p in W or p.split("-", 1)[1] + ".tar" in V for p in rd(D + "sent.txt"))
def volumes(i):   # the label volumes of a strip whose maps went first: three quarters of the bytes, and nobody waits for them (30 December 2026: ash2txt answered slowly, and everything else is to be there by 15:00 UTC). Only while strips/VOLUMES-GO is there and no maps wait
    D = f"strips/{i}/"
    if not done_v(i):
        with LOCK:
            M = [m for m in machines() if m[1] not in BUSY.values()]   # one strip at a time from a machine (at most one or two connections each: a rule for ash2txt, 30 December 2026)
            while M and room(M[0]) < 40: say("under 40 GB free, or no answer:", M.pop(0)[0])
            if M: BUSY[i] = M[0][1]
        if not M: return
        m = M[0]
        with PREP: ok = ready(m)
        if not ok: return
        J = way.spec(i); [os.remove(f) for f in glob.glob(D + "taken-v/*")]; say(i, "label volumes over", m[0])
        with open(D + "send-v.log", "a") as A: subprocess.run([Y, "-u", "strips/remote.py", i, open(D + "AUTO").read().strip(), J["maps"], m[2], m[3]], stdout=A, stderr=A, env=dict(os.environ, ALIAS=m[1], N=str(min(4, streams())), SIDE="v", TD="t3", PART="volumes"))
    if done_v(i):
        if os.path.exists(D + "far.json"): last(i)
        else: os.remove(D + "VOLS"); say("VOLUMES PUBLIC", i, "(README by hand)")
def one(i):
    D = f"strips/{i}/"
    if os.path.exists(D + "HOLD") or os.path.exists(D + "ALLUP") or not os.path.exists(D + "GO"): return
    j = open(D + "AUTO").read().strip()
    if not os.path.exists(JOBS + j + "/done.tsv"): return
    done = {l.split("\t")[1] for l in open(JOBS + j + "/done.tsv")}; every = {l.split("\t")[0] for l in open(JOBS + j + "/pieces.txt") if l.strip()}; left = done - rd(D + "sent.txt"); whole = every <= done
    if len(left) >= 10 or left and whole:
        with LOCK:
            M = [m for m in machines() if m[1] not in BUSY.values() and "max-spot-lay" in m[0]]
            while M and room(M[0]) < 40: say("under 40 GB free, or no answer:", M.pop(0)[0])
            if M: BUSY[i] = M[0][1]
        if not M and BUSY: return   # (they are busy with other strips: in a minute again)
        if not M:
            if time.time() - SAID.get(i, 0) > 3600: SAID[i] = time.time(); say("no verified machine for", len(left), "boxes of", i)
            return
        m = M[0]
        with PREP: ok = ready(m)
        if not ok: return
        J = way.spec(i); E = dict(os.environ, ALIAS=m[1], N=str(n if (n := streams()) <= 6 else n // 2), SIDE="a", PART="maps"); a = [Y, "-u", "strips/remote.py", i, j, J["maps"], m[2], m[3]]; say(i, len(left), "boxes over", m[0]); t = time.time(); [os.remove(f) for f in glob.glob(D + "taken/*")]   # (no run of this strip is alive now: what a dead one had taken is free)
        with open(D + "send.log", "a") as A, open(D + "send2.log", "a") as Z: p = subprocess.Popen(a, stdout=A, stderr=A, env=E); n > 6 and subprocess.run(a, stdout=Z, stderr=Z, env=dict(E, BACK="1", TD="t2", SIDE="b")); p.wait()
        k = done & rd(D + "sent.txt"); say(i, len(k), "of", len(every), "boxes public, %.0f min" % ((time.time() - t) / 60)); left = done - k
    if whole and not left: last(i)
def quiet():   # no strip has finished boxes whose maps wait
    for g in glob.glob("strips/*/AUTO"):
        D = os.path.dirname(g) + "/"; j = open(g).read().strip()
        if os.path.exists(D + "HOLD") or os.path.exists(D + "ALLUP") or not os.path.exists(D + "GO") or not os.path.exists(JOBS + j + "/done.tsv"): continue
        if len({l.split("\t")[1] for l in open(JOBS + j + "/done.tsv")} - rd(D + "sent.txt")) >= 10: return False
    return True
def strip(i):   # strips side by side, each in a thread of its own (30 December 2026: four late ones may end within an hour)
    try: volumes(i) if os.path.exists(f"strips/{i}/VOLS") else one(i)
    except Exception as e: say("FAULT", i, type(e).__name__, str(e)[:300])
    finally: BUSY.pop(i, None)
RUN = {}
while 1:
    for g in sorted(glob.glob("strips/*/AUTO")):
        i = g.replace("\\", "/").split("/")[1]
        if os.path.exists(f"strips/{i}/VOLS") and not (os.path.exists("strips/VOLUMES-GO") and quiet()): continue
        if i in RUN and RUN[i].is_alive() or sum(t.is_alive() for t in RUN.values()) >= 5: continue
        RUN[i] = threading.Thread(target=strip, args=(i,), daemon=True); RUN[i].start(); RUN[i].join(.5)
    if "once" in sys.argv: [t.join() for t in RUN.values()]; break
    time.sleep(60)
