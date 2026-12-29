"""wire.py: the line of the computer at home, shared by all programs here that move much. wire.take(n) waits until n more bytes may come in, wire.take(n, "up") the same for what goes out;
wire.body(b) is b as the data of a PUT, sent a little at a time (give Content-Length with it). The next free moment stands in a file, so the limit holds for all programs together, however many
connections they have. Small things (questions, ssh, links) do not ask, they live from what is left free: one download with 72 connections once left them nothing for 40 minutes, and the rented cards' results lay unseen.
The limits are MB/s below; other ones stand in $SPOT/wire, "down 3.5" and "up 1.2" in a line each, and count from the next piece on. python wire.py: the limits, and what passes in 10 s"""
import io, os, struct, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from rentset import D; MOST = dict(down=3.5, up=1.2); BIT = 1 << 16
def most(way):
    try: return float(dict(l.split()[:2] for l in open(D + "/wire") if len(l.split()) > 1).get(way, MOST[way]))
    except (OSError, ValueError): return MOST[way]
class Locked:   # one program at a time: a byte far behind the number is held, for some microseconds
    def __init__(s, f): s.d = os.open(f, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
    def __enter__(s):
        while True:
            try:
                if os.name == "nt": import msvcrt; os.lseek(s.d, 100, 0); msvcrt.locking(s.d, msvcrt.LK_NBLCK, 1)
                else: import fcntl; fcntl.flock(s.d, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return s.d
            except OSError: time.sleep(.003)
    def __exit__(s, *a):
        if os.name == "nt": import msvcrt; os.lseek(s.d, 100, 0); msvcrt.locking(s.d, msvcrt.LK_UNLCK, 1)
        os.close(s.d)
def take(n, way="down"):
    with Locked(f"{D}/wire-{way}") as d:
        os.lseek(d, 0, 0); b = os.read(d, 8); now = time.time(); t = struct.unpack("d", b)[0] if len(b) == 8 else 0; t = max(now, min(t, now + 60)); os.lseek(d, 0, 0); os.write(d, struct.pack("d", t + n / 1e6 / most(way)))
    time.sleep(max(0, t - now)); return n
class Body(io.BytesIO):
    def read(s, n=-1): b = super().read(BIT if n is None or n < 0 else max(n, BIT)); b and take(len(b), "up"); return b
def body(b): return Body(b)
if __name__ == "__main__":
    def at(): return [struct.unpack("d", (open(f"{D}/wire-{w}", "rb").read(8) + bytes(8))[:8])[0] if os.path.exists(f"{D}/wire-{w}") else 0 for w in MOST]
    a, t = at(), time.time(); time.sleep(10); b = at()
    for w, x, y in zip(MOST, a, b): print(w, "at most", most(w), "MB/s; asked for in 10 s:", round(max(0, y - max(x, t)) * most(w), 1), "MB")
