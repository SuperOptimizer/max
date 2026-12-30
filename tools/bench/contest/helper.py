"""helper.py SCROLLDIR J KLO KHI LO HI [NJOBS 8]: a second machine's share of the work between the signs and the laying. The scroll's slabs are LO .. HI; ready.py on the machine that lays works from LO upwards, this one from KHI down to KLO, over a copy of the digests with their signs put right (J/K.g s npz geo.npz rel.npy spc.npy of KLO - 1 .. KHI + 1): each slab's solve, its block of three and its solve with the other sense (as senseall.sh does it). J/K.helped says that K.n, K.mid.npz, K.num.npz and logs/sense-K.txt are there; brought to the first machine, mid.npz last, they are taken by ready.py and senseall.sh as their own. Same programs, same input: the same bytes, whoever makes them"""
import sys, os, subprocess, time
D, J, KLO, KHI, LO, HI = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7]); NJ = int(sys.argv[7]) if len(sys.argv) > 7 else 8; os.chdir(D); os.makedirs("Jm", exist_ok=True); os.makedirs("logs", exist_ok=True); P = "nice python3 -W ignore"; env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONWARNINGS="ignore"); ex = os.path.exists; run, bad = {}, {}
say = lambda *a: print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True); free = lambda: int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) >> 20; near = lambda k: [n for n in (k + 1, k, k - 1) if LO <= n <= HI]
def steps():
    for k in range(KHI, KLO - 1, -1):
        for n in near(k):
            if not ex(f"{J}/{n}.n"): yield f"solve {n}", f"nice bin/uwk solve {J}/{n}.g {J}/{n}.part --slot {J}/{n}.s --sect 128,32,8 --all 0 && mv {J}/{n}.part {J}/{n}.n"
        if not ex(f"{J}/{k}.mid.npz") and all(ex(f"{J}/{n}.n") for n in near(k)): yield f"block {k}", f"{P} max/tools/bench/p3/rollpieces.py block bin/uwk {J} home {k} {LO} {HI}"
        if not ex(f"logs/sense-{k}.txt") and ex(f"{J}/{k}.n"): yield f"sense {k}", f"{P} /root/pkg/flip.py {J} {k} Jm > logs/flipw{k}.txt && nice bin/uwk solve Jm/{k}.g Jm/{k}.n --slot Jm/{k}.s --sect 128,32,8 --all 0 > logs/flip{k}.log && {P} /root/pkg/sense4.py {k} {J} Jm > logs/sense-{k}.part && mv logs/sense-{k}.part logs/sense-{k}.txt; r=$?; rm -f -- Jm/{k}.*; exit $r"
while True:
    for n, (p, t) in list(run.items()):
        if p.poll() is None: continue
        del run[n]; say(n, "done" if p.returncode == 0 else f"FAILED rc {p.returncode}", f"{time.time() - t:.0f} s"); bad[n] = bad.get(n, 0) + (p.returncode != 0)
        if bad[n] > 1: raise SystemExit(f"{n} FAILED twice: logs/help-{n.replace(' ', '')}.log")
    for k in range(KLO, KHI + 1):
        if not ex(f"{J}/{k}.helped") and all(map(ex, (f"{J}/{k}.n", f"{J}/{k}.mid.npz", f"{J}/{k}.num.npz", f"logs/sense-{k}.txt"))): open(f"{J}/{k}.helped", "w").close()
    if not run and all(ex(f"{J}/{k}.helped") for k in range(KLO, KHI + 1)): say("HELPER DONE"); break
    seen = set(run)
    for n, c in list(steps()):
        if n in seen: continue
        if len(run) >= NJ or free() < 40: break
        seen.add(n); run[n] = subprocess.Popen(["bash", "-c", c], stdout=open(f"logs/help-{n.replace(' ', '')}.log", "a"), stderr=subprocess.STDOUT, env=env), time.time(); say(n, "begins"); time.sleep(3)
    time.sleep(3)
