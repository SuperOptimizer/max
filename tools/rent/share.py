#!/usr/bin/env python3
"""share.py GB CMD ..: runs CMD with at most GB of memory for it and all it starts, for machines that several jobs share

Its programs' own memory is added up every half second (what they hold, and what they put into /dev/shm by mapping it; files that the system keeps
in memory only for speed do not count). Over its share, all of CMD is killed and the end is code 137, with a line that says so: the job fails alone,
before the machine has to choose somebody. And if the machine's memory runs out all the same, it is chosen before what runs without a share.
At its end one line: the most it held, its processor seconds and its minutes by the clock. (Nothing of cgroups: rented containers may not make any.)"""
import ctypes, os, resource, signal, subprocess, sys, time

def under(top):   # all programs that come from this one, whoever started them
    of = {}
    for p in os.listdir("/proc"):
        if p.isdigit():
            try: of.setdefault(int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1]), []).append(int(p))
            except (OSError, ValueError, IndexError): pass
    out, new = [], [top]
    while new: new = [c for p in new for c in of.get(p, [])]; out += new
    return out

def held(pids):   # GB
    kb = 0
    for p in pids:
        try: q = dict(l.split(":", 1) for l in open(f"/proc/{p}/status") if l.startswith("Rss")); kb += int(q.get("RssAnon", "0").split()[0]) + int(q.get("RssShmem", "0").split()[0])
        except (OSError, ValueError, IndexError): pass
    return kb * 1024 / 1e9

def main(most, cmd):
    def mark():
        try: open("/proc/self/oom_score_adj", "w").write("500")
        except OSError: pass
    ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)   # what loses its parent below comes to this program, not to init: nothing slips out of the count
    t = time.time(); q = subprocess.Popen(cmd, start_new_session=True, preexec_fn=mark); top = 0; over = False
    stop = lambda *a: os.killpg(q.pid, signal.SIGTERM); signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    while q.poll() is None:
        all_ = under(os.getpid()); g = held(all_); top = max(top, g)
        if g > most and not over: over = True; print(f"share.py: {g:.1f} GB, over its share of {most:g}: killed", file=sys.stderr, flush=True)
        for p in all_ if over else []:
            try: os.kill(p, signal.SIGKILL)
            except OSError: pass
        try: q.wait(.5)
        except subprocess.TimeoutExpired: pass
    for p in under(os.getpid()) if over else []:
        try: os.kill(p, signal.SIGKILL)
        except OSError: pass
    u = resource.getrusage(resource.RUSAGE_CHILDREN); print(f"share.py: at most {top:.1f} GB of {most:g}, {u.ru_utime + u.ru_stime:.0f} processor seconds, {(time.time() - t) / 60:.1f} min", file=sys.stderr, flush=True)
    return 137 if over else q.returncode if q.returncode >= 0 else 128 - q.returncode

if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    sys.exit(main(float(sys.argv[1]), sys.argv[2:]))
