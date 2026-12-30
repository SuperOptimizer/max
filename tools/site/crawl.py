"""crawl.py: what lies in the community folder, read from its listings, into tree.json (used by index.py)"""
import json, re, time, urllib.request, urllib.error, urllib.parse, concurrent.futures as cf, os
B = "https://dl.ash2txt.org/community-uploads/forrest/"; H = os.path.dirname(os.path.abspath(__file__)) + "/"
def get(u, raw=False):
    for t in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(B + urllib.parse.quote(u), headers={"User-Agent": "index"}), timeout=40) as r: d = r.read()
            return d if raw else d.decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except Exception: pass
        time.sleep(2 * 2**t)
    raise SystemExit("not reached: " + u)
ROW = re.compile(r'<td class="link"><a href="([^"?]+)"[^>]*>.*?</td><td class="size">([^<]*)</td><td class="date">([^<]*)</td>')
def ls(u):
    h = get(u)
    return None if h is None else {urllib.parse.unquote(a): (s.strip(), time.strftime("%Y-%m-%d %H:%M", time.strptime(d.strip(), "%Y-%b-%d %H:%M")) if d.strip() not in ("", "-") else "") for a, s, d in ROW.findall(h) if not a.startswith((".", "/"))}
def scroll(s):
    p = f"volcomp/{s}/"; o = {"name": s, "top": ls(p) or {}, "segments": {}, "pred": {}}
    if "volumes/" in o["top"]: o["volumes"] = ls(p + "volumes/") or {}
    if "segments/" in o["top"]:
        for d, (_, t) in (ls(p + "segments/") or {}).items():
            if not d.endswith("/"): continue
            q = {"date": t, "files": ls(p + "segments/" + d) or {}, "ink": {}}
            if "ink/" in q["files"]:
                for i in ls(p + "segments/" + d + "ink/") or {}:
                    if i.endswith("/"): q["ink"][i] = ls(p + "segments/" + d + "ink/" + i) or {}
            r = next((x for x in ("README.txt", "README.md") if x in q["files"]), None)
            if r and d.startswith("max-"): q["readme"] = (get(p + "segments/" + d + r) or "")[:9000]
            o["segments"][d] = q
    if "representations/" in o["top"]:
        for k in ls(p + "representations/predictions/") or {}:
            if k.endswith("/"): o["pred"][k] = ls(p + "representations/predictions/" + k) or {}
    return o
TOPS = ("atlas-30k-ink/", "ink3d/", "models/", "nwc-warm/", "surfcomp/", "tsm/", "ufsm/", "volcomp/")   # the page itself stands in place of the listing of the folder, so its folders are named here
def crawl():
    top = ls("") or {d: ("", "") for d in TOPS if ls(d)}; S = [x[:-1] for x in ls("volcomp/") if x.endswith("/")]
    with cf.ThreadPoolExecutor(6) as ex: R = list(ex.map(scroll, S))
    t = {"time": time.strftime("%Y-%m-%d %H:%M", time.gmtime()), "top": top, "scrolls": R, "atlas": ls("atlas-30k-ink/") or {}}
    json.dump(t, open(H + "tree.json", "w", encoding="utf-8"), indent=0); return t
if __name__ == "__main__":
    t0 = time.time(); t = crawl(); print(len(t["scrolls"]), "scrolls", round(time.time() - t0), "s")
