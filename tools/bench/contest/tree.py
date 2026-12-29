"""tree.py kill|stop|cont SCROLL: the processes of a SCROLL (whole3.sh, whole.sh, fromvotes.sh, senseall.sh, ready.py, early2.sh and all they started), found by one reading of /proc"""
import os, sys, signal, subprocess
w, s = sys.argv[1:3]; P = {}
for l in subprocess.run(["ps", "-eo", "pid,ppid,args"], capture_output=True, text=True).stdout.splitlines()[1:]: a = l.split(None, 2); P[int(a[0])] = int(a[1]), a[2] if len(a) > 2 else ""
T = {p for p, (q, a) in P.items() if a.startswith(("bash pkg/whole3.sh " + s + " ", "bash pkg/whole.sh " + s + " ", "bash early2.sh " + s + " ", "python3 pkg/ready.py /root/" + s + "-whole", "python3 pkg/ready.py /root/" + s + " ", "bash pkg/fromvotes.sh " + s + " ", "bash pkg/senseall.sh " + s + " "))}
while True:
    n = {p for p, (q, a) in P.items() if q in T} - T
    if not n: break
    T |= n
for p in sorted(T):
    try: os.kill(p, dict(kill=signal.SIGKILL, stop=signal.SIGSTOP, cont=signal.SIGCONT)[w])
    except ProcessLookupError: pass
print(w, s, len(T), "processes")
