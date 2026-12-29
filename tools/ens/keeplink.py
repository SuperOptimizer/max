"""keeplink.py FILE...: (on the rented machine) puts files where tools/rent/spot.py's guest sends them from (/root/spot/keep): a save (.nwc) as a hard link in saves/, all else in logs/ as a copy under a name of its own (big-NN before it), since logs grow on. No key and no token on the machine"""
import os, re, shutil, sys
S, K = "/root/spot/keep/saves", "/root/spot/keep/logs"; [os.makedirs(d, exist_ok=True) for d in (S, K)]; F = [f for f in sys.argv[1:] if os.path.exists(f) and os.path.getsize(f)]; t = next((re.search(r"(big-\d\d|log-\d\d|look-\d\d)", f)[1][-2:] for f in F if re.search(r"(big|log|look)-\d\d", f)), "xx"); n = 0
for f in F:
    b = os.path.basename(f); g = f"{K}/{b}" if re.search(r"\d\d", b) else f"{K}/{t}-{b}"
    if os.path.exists(g): g = f"{K}/{t}-{os.stat(f).st_mtime_ns}-{b}"
    if b.endswith(".nwc"):
        g = f"{S}/{b}"
        if os.path.exists(g) and not os.path.samefile(f, g): g = f"{S}/{b[:-4]}-{os.stat(f).st_mtime_ns // 10**9}.nwc"   # (another run's save of the same name lies there)
        os.path.exists(g) or os.link(f, g)
    else: shutil.copyfile(f, g + ".part"); os.rename(g + ".part", g)
    n += os.path.getsize(g)
print("saved away: %d files, %d MB, laid out for the store" % (len(F), n // 10**6))
