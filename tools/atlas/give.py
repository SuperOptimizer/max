"""give.py DIR PORT: DIR/RANDOM/FILE over plain HTTP from this machine's own address only (127.0.0.1: vast's proxy forwards to it), reading only: files by their exact path, whole or a range of bytes (Range: bytes=A-B), RANDOM of 32 characters or more, no listings, nothing outside DIR. For finished pieces that are to be public anyway"""
import os, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
D = os.path.realpath(sys.argv[1])
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(s, *a): pass
    def do_GET(s):
        f = os.path.realpath(D + s.path); q = s.path.split("/")
        if len(q) != 3 or len(q[1]) < 32 or not q[2] or os.path.dirname(os.path.dirname(f)) != D or not os.path.isfile(f): s.send_response(404); s.send_header("Content-Length", "0"); s.end_headers(); return
        n = os.path.getsize(f); g = re.fullmatch(r"bytes=(\d{1,15})-(\d{1,15})", s.headers.get("Range", "")); a, b = (int(g[1]), min(int(g[2]), n - 1)) if g else (0, n - 1)
        if g and a > b: s.send_response(416); s.send_header("Content-Length", "0"); s.end_headers(); return
        s.send_response(206 if g else 200); s.send_header("Content-Length", str(b + 1 - a)); s.end_headers()
        with open(f, "rb") as h:
            h.seek(a); k = b + 1 - a
            while k and (q := h.read(min(k, 1 << 20))): s.wfile.write(q); k -= len(q)
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), H).serve_forever()
