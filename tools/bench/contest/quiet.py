"""quiet.py [MIN]: says which scrolls on this machine have programs running but have written nothing for MIN (20) minutes: no log, no file in their folders. Run on a laying machine by whoever watches it (python3 - 20 < quiet.py), every few minutes. Prints nothing if all is well.
A scroll: a folder of /root with slabs.txt. Its programs: those that work in it or name it. What it writes: its folder, those that begin with its name (0125: 0125-whole-RESERVED too), their logs, votes, geocheck's and the store's folders. One line a scroll: how long quiet, then its busiest programs with the processors each used over 3 s (much: it counts in circles; none: it waits for something that does not come). A scroll stopped by hand and a machine without work are said too"""
import os, sys, time, re
M = float(sys.argv[1]) if len(sys.argv) > 1 else 20; now = time.time(); hz = os.sysconf("SC_CLK_TCK"); up = float(open("/proc/uptime").read().split()[0])
K = [d for d in os.listdir("/root") if os.path.isfile(f"/root/{d}/slabs.txt")]
def programs():
    P = {}
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid(): continue
        try: a = open(f"/proc/{p}/cmdline", "rb").read().decode("utf-8", "replace").split("\0")[:-1]; w = os.readlink(f"/proc/{p}/cwd"); s = open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()
        except OSError: continue
        if not a or "ssh" in a[0]: continue
        t = {w.split("/")[2]} if w.startswith("/root/") else set()   # the folder it works in, and every part of its words' paths
        for v in a[1:]:
            if len(v) < 300: t |= set(v.split("/"))
        P[int(p)] = (a, [k for k in K if k in t], (int(s[11]) + int(s[12])) / hz, up - int(s[19]) / hz, s[0])
    return P
def newest(d, deep):   # a folder with thousands of files: its own time tells of new ones
    try: t = os.stat(d).st_mtime; E = list(os.scandir(d))
    except OSError: return 0
    if len(E) > 3000: return t
    for e in E:
        try: t = max(t, newest(e.path, deep - 1) if deep and e.is_dir(follow_symlinks=False) else e.stat(follow_symlinks=False).st_mtime)
        except OSError: pass
    return t
c = lambda: [int(v) for v in open("/proc/stat").readline().split()[1:9]]; c0 = c(); P = programs(); time.sleep(3); Q = programs(); c1 = c(); d = [b - a for a, b in zip(c0, c1)]
for k in sorted({k for v in Q.values() for k in v[1]}):
    of = lambda n: re.search(rf"(^|[^0-9A-Za-z]){re.escape(k)}($|[^0-9A-Za-z]|v\d)", n)
    F = [f"/root/{n}" for n in os.listdir("/root") if n == k or n.startswith(k + "-") or re.fullmatch(re.escape(k) + r"v\d", n)] + [f"/root/{b}/{n}" for b in ("logs", "geo", "votes", "spot/keep", "in", "pub") if os.path.isdir(f"/root/{b}") for n in os.listdir(f"/root/{b}") if of(n)]
    t = max((newest(f, 2) if os.path.isdir(f) else os.stat(f).st_mtime for f in F if os.path.exists(f)), default=0); q = (now - t) / 60; W = [(v[2] - P[p][2] if p in P else 0, p, v) for p, v in Q.items() if k in v[1]]
    if any(v[4] == "T" for _, _, v in W): print(f"HALTED {k}: stopped by hand (tree.py), to be let go on"); continue
    if q < M or max(v[3] for _, _, v in W) < M * 60: continue
    W.sort(key=lambda w: (-w[0], -w[1])); print(f"QUIET {k}: nothing written for {q:.0f} min; " + "; ".join(f"{p} {' '.join(os.path.basename(x) for x in v[0][:9])[:90]} ({u / 3:.1f} processors, {v[3] / 60:.0f} min)" for u, p, v in W[:2]), flush=True)
if sum(d) and 1 - (d[3] + d[4]) / sum(d) < .05: print(f"IDLE: {100 * (1 - (d[3] + d[4]) / sum(d)):.0f} % of the processors at work")
