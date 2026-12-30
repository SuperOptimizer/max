"""ready.py SCROLLDIR J LO HI [NJOBS 8]: the first part of lay.sh, slab by slab as the votes come in: digest (needs home/K.here and K + 1's); when all slabs have theirs, the blocks of the reading with the wrong sign are found and turned (blocksigns.py; J/signs.done says so, NOSIGNS=1 leaves it out); then own solve, then the block of three (needs its neighbours' solves); up to NJOBS steps at once while 40 GB of memory are free. Each step runs once; lay.sh over the same J then finds all of it made. Ends when every slab LO .. HI has its block, or when a step fails twice"""
import sys, os, subprocess, time
D, J, LO, HI = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); NJ = int(sys.argv[5]) if len(sys.argv) > 5 else 8; os.chdir(D); os.makedirs(J, exist_ok=True); M = "max/tools/bench/p3"; P = "nice python3 -W ignore"; env = dict({"NPD": "10", **os.environ}, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); ex = os.path.exists; run, bad = {}, {}
here = lambda k: ex(f"home/{k}.here"); say = lambda *a: print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True); free = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) >> 20
cell = max((lambda v: v[3] * v[5] * 93)([int(q) for q in l.split()]) for l in open("slabs.txt") if l.strip() and LO <= int(l.split()[0]) <= HI); NJ = max(1, min(NJ, int((int(open("/proc/meminfo").readline().split()[1]) / 976563 - 20) / (3e-9 * cell))))   # a digest holds about 3 bytes a cell of the slab: ten of PHerc0175A's (10 GB each) filled 125 GB, 2026-12-28
def turn(k):   # a slab voted with the other sense than w/sense (home/K.sense: run.sh with a sense that was only leaned to): its links over the cut are turned, once
    s, w = (open(f).read().strip() if ex(f) else "" for f in (f"home/{k}.sense", "w/sense")); return f" && ([ -e {J}/{k}.turned ] || {{ {P} /root/pkg/flip.py {J} {k} {J}/turn {s} && mv {J}/turn/{k}.g {J}/{k}.g && touch {J}/{k}.turned; }})" if s and w and s != w else ""
def signs():   # all slabs at once: J with its turned blocks put right takes J's place
    l = " ".join(map(str, range(LO, HI + 1))); o = J + ".turn"; return "signs", f"rm -rf {o} {J}.asread; ([ ! -e w/open ] || {P} /root/pkg/openj.py {J} {l}) && NP={NJ} OMP_NUM_THREADS=2 {P} {M}/blocksigns.py find {J} {l} && {P} {M}/blocksigns.py turn {J} {o} {l} && ([ ! -e w/open ] || {P} /root/pkg/openj.py check {o} {l}) && touch {o}/signs.done && for f in {J}/*.turned {J}/*.open; do [ ! -e $f ] || cp $f {o}/; done && mv {J} {J}.asread && mv {o} {J}"
def step(k):   # what slab k can do now: name, command, file that says it is done
    if not all(ex(f"{J}/{k}.{e}") for e in ("geo.npz", "rel.npy", "npz")):
        if here(k) and (k == HI or here(k + 1)) and ex(f"home/{k}.grit.npy"): return f"read {k}", f"([ -e {J}/{k}.geo.npz ] || {P} {M}/sheetgeo.py home {J} {k} 8) && ([ -e {J}/{k}.rel.npy ] || {P} {M}/sheetrelief.py home {J} {k} 12) && ([ -e {J}/{k}.npz ] || bash /root/pkg/memgate.sh 45 {P} {M}/joinslabs.py digest home {J} {k}){turn(k)}"
    elif not (ex(f"{J}/signs.done") or os.environ.get("NOSIGNS")): return signs() if k == LO and all(ex(f"{J}/{n}.npz") and ex(f"{J}/{n}.rel.npy") for n in range(LO, HI + 1)) and not run else None
    elif not ex(f"{J}/{k}.n"): return f"solve {k}", f"nice bin/uwk solve {J}/{k}.g {J}/{k}.part --slot {J}/{k}.s --sect 128,32,8 --all 0 && mv {J}/{k}.part {J}/{k}.n"
    elif not ex(f"{J}/{k}.mid.npz") and all(ex(f"{J}/{n}.n") and ex(f"{J}/{n}.npz") for n in (k - 1, k, k + 1) if LO <= n <= HI): return f"block {k}", f"{P} {M}/rollpieces.py block bin/uwk {J} home {k} {LO} {HI}"
while True:
    for n, (p, t) in list(run.items()):
        if p.poll() is None: continue
        del run[n]; say(n, "done" if p.returncode == 0 else f"FAILED rc {p.returncode}", f"{time.time() - t:.0f} s")
        if p.returncode: bad[n] = bad.get(n, 0) + 1
        if bad.get(n, 0) > 1: raise SystemExit(f"{n} failed twice: logs/ready-{n.replace(' ', '')}.log")
    todo = [s for s in map(step, range(LO, HI + 1)) if s and s[0] not in run]
    for n, c in todo:
        if len(run) >= NJ or free() < 40: break
        run[n] = subprocess.Popen(["bash", "-c", c], stdout=open(f"logs/ready-{n.replace(' ', '')}.log", "a"), stderr=subprocess.STDOUT, env=env), time.time(); say(n, "begins"); time.sleep(3)   # its memory shows a little later
    if not run and all(ex(f"{J}/{k}.mid.npz") for k in range(LO, HI + 1)): say("READY DONE"); break
    time.sleep(3)
