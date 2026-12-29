"""trymap.py URL OUT STEPS.py: the map page in a browser without a window (Edge), driven by real mouse, wheel and key events over its debugging port. STEPS runs with js(text) -> value, move, down, up, wheel, key, line([x, y, ..] in strip pixels), shot(name), idle(): waits until tiles and lines are settled. Point it at a serve.py of its own ($SCRIB or a copy with lines of its own): never at lines that somebody has drawn."""
import base64, json, os, socket, struct, subprocess, sys, time, urllib.request
E = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
class Page:
    def __init__(s, url, out, size=(1512, 860), dpr=2, port=9377):
        s.out, s.n = out, 0; os.makedirs(out, exist_ok=True); s.p = subprocess.Popen([E, "--headless=new", f"--remote-debugging-port={port}", "--remote-allow-origins=*", f"--user-data-dir={os.path.abspath(out)}/edge", f"--window-size={size[0]},{size[1]}", f"--force-device-scale-factor={dpr}", "--no-first-run", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try: t = [q for q in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")) if q["type"] == "page" and q["url"].startswith("http")]; w = t[0]["webSocketDebuggerUrl"]; break
            except Exception: time.sleep(.5)
        s.s = socket.create_connection(("127.0.0.1", port)); path = w.split(str(port), 1)[1]; s.s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {base64.b64encode(os.urandom(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()); s.f = s.s.makefile("rb"); s.log = []
        while s.f.readline().strip(): pass
        s("Runtime.enable"); s("Log.enable")
    def __call__(s, m, **a):
        s.n += 1; b = json.dumps(dict(id=s.n, method=m, params=a)).encode(); k = os.urandom(4); n = len(b); s.s.sendall(bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else struct.pack(">BH", 0xFE, n) if n < 65536 else struct.pack(">BQ", 0xFF, n)) + k + bytes(c ^ k[i & 3] for i, c in enumerate(b)))
        while True:
            d = b""; fin = 0
            while not fin: h = s.f.read(2); fin = h[0] >> 7; n = h[1] & 127; n = struct.unpack(">H", s.f.read(2))[0] if n == 126 else struct.unpack(">Q", s.f.read(8))[0] if n == 127 else n; d += s.f.read(n)
            r = json.loads(d)
            if r.get("method") in ("Runtime.exceptionThrown", "Log.entryAdded") or r.get("method") == "Runtime.consoleAPICalled": s.log.append(json.dumps(r["params"])[:600])
            if r.get("id") == s.n:
                if "error" in r: raise RuntimeError(r["error"])
                return r["result"]
    def js(s, t):
        r = s("Runtime.evaluate", expression=t, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in r: raise RuntimeError(json.dumps(r["exceptionDetails"])[:800])
        return r["result"].get("value")
    def mouse(s, t, x, y, **a): s("Input.dispatchMouseEvent", type=t, x=x, y=y, **a)
    def key(s, k): [s("Input.dispatchKeyEvent", type=t, key=k, **({"text": k} if t == "keyDown" and len(k) == 1 else {})) for t in ("keyDown", "keyUp")]
    def box(s): return s.js("(()=>{const r=document.getElementById('stage').getBoundingClientRect();return[r.left,r.top,r.width,r.height]})()")
    def line(s, p, step=6):
        """a line through these places of the strip, drawn as a hand does"""
        b = s.box(); q = s.js(f"({json.dumps(p)}).reduce((o,v,i,a)=>i%2?o:[...o,scribbleMap.at(v,a[i+1])],[])"); q = [(x + b[0], y + b[1]) for x, y in q]; s.mouse("mouseMoved", *q[0]); s.mouse("mousePressed", *q[0], button="left", clickCount=1, buttons=1)
        for (x, y), (u, v) in zip(q, q[1:]):
            n = max(1, int(max(abs(u - x), abs(v - y)) / step)); [s.mouse("mouseMoved", x + (u - x) * i / n, y + (v - y) * i / n, button="left", buttons=1) for i in range(1, n + 1)]
        s.mouse("mouseReleased", *q[-1], button="left", clickCount=1)
    def wheel(s, dx, dy, x=None, y=None, ctrl=False): b = s.box(); s.mouse("mouseWheel", b[0] + (b[2] / 2 if x is None else x), b[1] + (b[3] / 2 if y is None else y), deltaX=dx, deltaY=dy, modifiers=2 if ctrl else 0)
    def idle(s, t=40):
        e = time.time() + t; time.sleep(.3)
        while time.time() < e:
            v = s.js("window.scribbleMap?scribbleMap.view():null")
            if v and not v["busy"] and not v["todo"]: return v
            time.sleep(.2)
        raise RuntimeError("never idle: " + str(v))
    def shot(s, n): open(f"{s.out}/{n}.png", "wb").write(base64.b64decode(s("Page.captureScreenshot", format="png")["data"]))
    def close(s):
        try: s("Browser.close")
        except Exception: pass
        s.p.wait(20)
if __name__ == "__main__":
    P = Page(*sys.argv[1:3])
    try: exec(open(sys.argv[3], encoding="utf8").read(), {"P": P, **{k: getattr(P, k) for k in ("js", "mouse", "key", "line", "wheel", "idle", "shot", "box")}, "time": time, "json": json})
    finally: print("\n".join(P.log) or "no complaint of the browser"); P.close()
