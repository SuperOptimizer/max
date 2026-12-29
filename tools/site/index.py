"""index.py [--send]: the index page of the community folder, dl.ash2txt.org/community-uploads/forrest/, from what lies there now.
crawl.py reads the listings, thumbs.py makes the previews; --send puts index.html and new previews up (the login comes on stdin and stays in memory). Everything on the page comes from the listings and the READMEs; only NOTE and FOLDERS below are written by hand."""
import html, json, os, re, sys, time, hashlib
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H)
import concurrent.futures as cf
from crawl import crawl
from thumbs import thumb
PRIZE = "0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 1545".split()
FOLDERS = {"volcomp/": "Everything above, scroll by scroll: scans, unwraps, ink maps, winding votes, surfaces", "atlas-30k-ink/": "Ink maps for all 29,359 patches of ATLAS-30K, both sides. <a href=\"atlas-30k-ink/view.html\">See some of them</a>", "surfcomp/": "The challenge's published segment surfaces, compressed", "ink3d/": "Checkpoints of an earlier 3D ink net", "ufsm/": "UFSM checkpoints: windings, recto and verso",
           "tsm/": "TSM checkpoints, teachers and labels", "models/": "Image restoration models", "nwc-warm/": "Compiled kernels for the nwc compiler"}
NOTE = {"PHerc1451": "A test scroll: please don't train on it.", "PHerc0306B": "A test scroll: please don't train on it."}
E = html.escape
def when(d): return time.strftime("%d %b %Y", time.strptime(d[:10], "%Y-%m-%d")).lstrip("0") if d else ""
def name(s): return re.sub(r"^PHerc(?=\d)", "PHerc. ", s).replace("PHercParis", "PHerc. Paris ").replace("PHercMAN", "PHerc. MAN ").replace("cass94snumero", "Cassetto 94 senza numero")
def made(d): m = re.search(r"(\d{4})(\d\d)(\d\d)", d); return ("Cut " if "sheets" in d else "Unwrapped ") + when("-".join(m.groups())) if m else ""
def nets(i): return {"reader-v3-v4-studio": "Reader V3 + V4 + Studio", "reader-v5": "Reader V5"}.get(i.strip("/"), i.strip("/"))
def facts(r):
    o = {}; m = re.search(r"One surface[^\n]{0,24}, ([\d.]+) m long and ([\d.]+) cm high", r)
    if m: o["m"], o["cm"] = float(m[1]), float(m[2])
    for k, w in (("trusted", "t"), ("most likely", "l"), ("bridged", "b")):
        m = re.search(rf"(?m)^\s*{k}\s+([\d,]+) cm2", r)
        if m: o[w] = int(m[1].replace(",", ""))
    return o
def first(L, *n): return next((x for x in n if x in L), None)
def a(u, t, c=""): return f'<a href="{E(u, True)}"{c}>{t}</a>'
def pic(sc, d, q, jobs):
    """(preview job, link) of an unwrap and of its ink"""
    b = f"volcomp/{sc}/segments/{d}"; F = q["files"]; f = first(F, "overview-small.jpg", "overview-ct.jpg", "overview-filled.png"); S = I = None; n = f"{sc}-{d[:-1]}"
    if f: S = (n + "-surface", b + f, F[f][1] + F[f][0], "sheets" if "filled" in f else "surface"); jobs.append(S)
    for i in sorted(q["ink"], key=lambda x: x != "reader-v3-v4-studio/"):
        L = q["ink"][i]; f = first(L, "overview.jpg", "overview-RESERVED.jpg", "overview-ink.jpg", "overview-large-y.jpg", "overview-forward.jpg")
        if f: I = (f"{n}-{i[:-1]}", b + "ink/" + i + f, L[f][1] + L[f][0], "ink" if "unroll" in d else "sheets", i); jobs.append(I[:4]); break
    return S, I
def rows(T):
    out = []; jobs = []
    for s in T["scrolls"]:
        n = s["name"]; seg = {d: q for d, q in s["segments"].items() if d.startswith(("max-unroll", "max-sheets"))}; low = sorted((d for d in seg if "RESERVED" not in d and "damaged" not in d), key=lambda d: (bool(seg[d]["ink"]) if "sheets" in d else True, "vctomo" in d, d)); res = sorted((d for d in seg if "RESERVED" in d), key=lambda d: ("vctomo" in d or "vctomo" not in "".join(seg), d))
        r = {"n": n, "s": s, "main": low[-1] if low else None, "res": res[-1] if res else None}; r["old"] = [d for d in s["segments"] if d not in (r["main"], r["res"])]
        for k in ("main", "res"):
            if r[k]: r[k + "p"] = pic(n, r[k], seg[r[k]], jobs)
        r["kind"] = "prize" if n[5:] in PRIZE else "piece" if r["main"] and "sheets" in r["main"] else "scroll" if r["main"] else "scan"
        out.append(r)
    with cf.ThreadPoolExecutor(3) as ex: th = dict(zip([j[0] for j in jobs], ex.map(lambda j: thumb(*j), jobs)))
    return out, th
def links(sc, d, q, s):
    """the links of one unwrap"""
    b = f"volcomp/{sc}/segments/{d}"; o = [a(b, "Unwrap" if "unroll" in d else "Sheets")]; ink = s["pred"].get("ink/", {})
    for i in sorted(q["ink"], key=lambda x: x != "reader-v3-v4-studio/"): o.append(a(b + "ink/" + i, "Ink pictures" + ("" if i.startswith("reader-v3") else f", {nets(i)}")))
    for m in ink:
        if m in (f"reader-v3-v4-studio-{d}", f"reader-v3-v4-studio-{d}".replace("max-sheets-20261223b", "max-sheets-20261223b")): o.append(a(f"volcomp/{sc}/representations/predictions/ink/{m}", "Ink maps" if q["ink"] else "Ink maps so far"))
    D = [m for m in ink if m.startswith("dense-3d-") and d[:-1] in m]
    if D: o.append(a(f"volcomp/{sc}/representations/predictions/ink/{sorted(D, key=lambda x: (x.endswith('-thin2/'), len(x)))[0 if len(D) == 1 else -2 if len(D) > 2 else 0]}", "3D ink volume"))
    return o
def rest(s, r):
    sc = s["name"]; o = []
    if s.get("volumes"): o.append(a(f"volcomp/{sc}/volumes/", f'{len(s["volumes"])} scan{"s" if len(s["volumes"]) > 1 else ""}'))
    if any(k in s["pred"] for k in ("windings/", "winding/")): o.append(a(f"volcomp/{sc}/representations/predictions/{'windings/' if 'windings/' in s['pred'] else 'winding/'}", "Winding votes"))
    if "ink-3d/" in s["pred"]: o.append(a(f"volcomp/{sc}/representations/predictions/ink-3d/", "Ink from 3D nets"))
    if "surfaces/" in s["pred"]: o.append(a(f"volcomp/{sc}/representations/predictions/surfaces/", "Surface predictions"))
    o.append(a(f"volcomp/{sc}/", "All files")); return o
def bar(f, top):
    if "m" not in f: return ""
    t = f.get("t", 0) + f.get("l", 0) + f.get("b", 0) or 1; w = f["m"] / top * 100
    return f'<div class="bar" title="trusted {f.get("t", 0):,} cm², most likely {f.get("l", 0):,} cm², bridged {f.get("b", 0):,} cm²"><i style="width:{w:.1f}%"><b class="t" style="width:{f.get("t", 0) / t * 100:.1f}%"></b><b class="l" style="width:{f.get("l", 0) / t * 100:.1f}%"></b><b class="b" style="width:{f.get("b", 0) / t * 100:.1f}%"></b></i></div>'
def row(r, th, top):
    s, n = r["s"], r["n"]; m = r["main"] or r["res"]; q = s["segments"][m]; f = facts(q.get("readme", "")); (S, I) = r["mainp"] if r["main"] else r["resp"]; J = I; held = ""
    if not J and r["res"] and r.get("resp") and r["resp"][1]: J = r["resp"][1]; held = " (from the reserved third)"
    size = f'{f["m"]:.2f} m long, {f["cm"]:.1f} cm high' if "m" in f else ""
    if not size and "sheets" in m: k = sum(bool(re.fullmatch(r"s\d+/", x)) for x in q["files"]); size = f"{k} sheets" if k else ""
    fig = lambda p, alt, cap: f'<figure>{a(p[1], f"""<img src="index-files/{th[p[0]]}" alt="{E(alt, True)}" width="720" height="450" loading="lazy">""")}<figcaption>{cap}</figcaption></figure>' if p and th.get(p[0]) else ""
    state = "" if J else ("Ink maps are being made" if any(x.startswith("reader-v3-v4-studio-max-") for x in s["pred"].get("ink/", {})) else "No ink maps yet"); cap = f"Ink, {nets(J[4])}{held}" if J else ""
    o = f'<article id="{E(n)}" data-k="{E((n + " " + name(n)).lower())}"><div class="who"><h3>{E(name(n))}</h3><p>{size}{"<br>" if size else ""}{made(m)}</p>{bar(f, top)}{"<p>" + NOTE[n] + "</p>" if n in NOTE else ""}</div>'
    o += fig(S, f"{name(n)}: part of the unwrapped surface", "Surface") + (fig(J, f"{name(n)}: part of the ink map", cap) if J else f'<div class="none">{state}</div>')
    o += f'<div class="go"><p>{" ".join(links(n, m, q, s))}</p>'
    if r["main"] and r["res"]: o += f'<p><span>With the reserved third</span> {" ".join(links(n, r["res"], s["segments"][r["res"]], s))}</p>'
    o += f'<p>{" ".join(rest(s, r))}</p>'
    if r["old"]: o += f'<details><summary>Other and earlier versions</summary><p>{" ".join(a(f"volcomp/{n}/segments/{d}", E(d.strip("/"))) for d in sorted(r["old"], reverse=True))}</p></details>'
    return o + "</div></article>"
def latest(T):
    L = []
    for s in T["scrolls"]:
        for d, q in s["segments"].items():
            if not d.startswith("max-"): continue
            made = re.search(r"(\d{8})", d)[1]; t = min((v[1] for v in q["files"].values() if v[1] and v[0] != "-"), default=q["date"]); w = "with its reserved third" if "RESERVED" in d else ""
            L.append((t, s["name"], f"{'Unwrapped' if 'unroll' in d else 'Cut into sheets'}{', ' + w if w else ''}", f"volcomp/{s['name']}/segments/{d}"))
            for i, F in q["ink"].items():
                t = [v[1] for x, v in F.items() if x.startswith("overview") and v[1] and "partial" not in x]
                if t: L.append((max(t), s["name"], f"Ink by {nets(i)}{', reserved third' if w else ''}", f"volcomp/{s['name']}/segments/{d}ink/{i}"))
        for v, (_, t) in s.get("volumes", {}).items():
            if "dls" in v: L.append((t, s["name"], "New scan volume from the Diamond Light Source data", f"volcomp/{s['name']}/volumes/{v}"))
    return sorted(L, reverse=True)[:8]
def page(T):
    R, th = rows(T); by = lambda k: [r for r in R if r["kind"] == k]; P = by("prize"); top = max((facts(q.get("readme", "")).get("m", 0) for s in T["scrolls"] for q in s["segments"].values()), default=1)
    have = [r for r in P if r["main"]]; wait = [r for r in P if not r["main"]]; inked = [r for r in have if (r.get("mainp") or (0, 0))[1] or any(q["ink"] for q in r["s"]["segments"].values())]
    m = sum(facts(r["s"]["segments"][r["main"]].get("readme", "")).get("m", 0) for r in R if r["main"]); hero = "index-files/" + next((x for x in os.listdir(H + "out/index-files") if x.startswith("hero-")), "")
    sec = lambda i, t, p, L: f'<section id="{i}"><h2>{t}</h2><p class="lead">{p}</p>{"".join(row(r, th, top) for r in L)}</section>'
    scan = by("scan") + wait
    b = f'''<header><div class="in"><h1>Herculaneum scrolls, unrolled</h1><p>Unwrapped surfaces, ink maps, scans and labels for the carbonised papyri of the Vesuvius Challenge. {len([r for r in R if r["main"] and r["kind"] != "piece"])} scrolls laid flat so far, {m:.0f} m of papyrus. Free to take.</p></div>
<a class="hero" href="volcomp/PHerc0139/segments/max-unroll-20261228-vctomo/"><img src="{hero}" alt="Columns of writing on PHerc. 0139 as an ink map" width="2400" height="640"></a><p class="in cap">PHerc. 0139, about a third of a metre. Dark is where three ink nets say there is ink.</p></header>
<nav><div class="in"><a href="#prize">Prize scrolls</a><a href="#scrolls">Other scrolls</a><a href="#pieces">Loose pieces</a><a href="#scans">Scans</a><a href="#folders">All folders</a><label for="find">Find a scroll</label><input id="find" type="search" placeholder="0125" autocomplete="off"></div></nav>
<main class="in"><section id="new"><h2>Latest</h2><ul class="new">{"".join(f"<li><time>{when(t)}</time>{a(u, f'<strong>{E(name(n))}</strong> {E(w)}')}</li>" for t, n, w, u in latest(T))}</ul></section>
<section id="read"><h2>Before you use any of this</h2><div class="cols"><p><strong>Nothing here was checked by hand.</strong> The surfaces are made by programs and can step onto a neighbouring sheet. The ink maps are the answers of nets: they also mark fibres, cracks and folds, and nobody has read a text here. Each folder's README says how good it is and names the nets and their authors.</p>
<p><strong>Folders named RESERVED hold or include the top third of a prize scroll.</strong> That part is held back for judging. Nobody should train on it, on its pictures or on ink maps made from it.</p>
<p class="key"><strong>Colours of the surfaces.</strong> <i class="t"></i>grey is trusted, <i class="l"></i>tan most likely right, <i class="b"></i>blue bridged without following papyrus, <i class="r"></i>red claimed by two places at once. The bar beside each scroll shows its length to scale.</p></div></section>
{sec("prize", "The 13 prize scrolls", f"{len(have)} are unwrapped and {len(inked)} have ink maps." + (f" Still to come: {', '.join(E(name(r['n'])) for r in wait)}." if wait else ""), have)}
{sec("scrolls", "Other scrolls", "Whole scrolls outside the prize.", by("scroll"))}
{sec("pieces", "Loose pieces", "Fragments and stacks that don't wind round a middle, cut into their single sheets.", by("piece"))}
<section id="scans"><h2>Scans without an unwrap here yet</h2><p class="lead">Compressed copies of the scans, with predictions where we have them.</p><ul class="scan">{"".join(f'<li id="{E(r["n"])}" data-k="{E((r["n"] + " " + name(r["n"])).lower())}"><strong>{E(name(r["n"]))}</strong> {" ".join(rest(r["s"], r))}</li>' for r in sorted(scan, key=lambda r: r["n"]))}</ul></section>
<section id="folders"><h2>All folders</h2><ul class="fold">{"".join(f"<li>{a(d, E(d))}<span>{FOLDERS.get(d, '')}</span></li>" for d in T["top"] if d.endswith("/") and d != "index-files/")}</ul></section></main>
<footer><div class="in"><p>Scans: <a href="https://scrollprize.org/data">Vesuvius Challenge</a>, under its data terms. Ink nets: Reader V3, V4 and V5 by Domenico Russo; Studio by Priyank Aranke, whose maps are CC BY-NC 4.0, as is everything made with them. Windings: Winding Surface Model v3 by ScrollPrize.</p><p>This page is made by a program from what lies in the folders. Last built {time.strftime("%d %b %Y, %H:%M", time.strptime(T["time"], "%Y-%m-%d %H:%M")).lstrip("0")} UTC.</p></div></footer>'''
    return open(H + "head.html", encoding="utf-8").read() + b + open(H + "tail.html", encoding="utf-8").read()
def send(login, H=H):
    sys.path[:0] = [H + "../atlas", H + "lib", os.environ.get("PYLIB", H + "lib")]   # pub.py lies in tools/atlas, paramiko where PYLIB says
    import pub; pub.init(login); known = json.load(open(H + "sent.json")) if os.path.exists(H + "sent.json") else {}; n = 0
    L = ["index-files/" + f for f in sorted(os.listdir(H + "out/index-files"))] + ["index.html"]; h = {f: hashlib.sha256(open(H + "out/" + f, "rb").read()).hexdigest() for f in L}
    if pub.BAD.search(open(H + "out/index.html", "rb").read()): raise SystemExit("the page holds a private path: not sent")
    pub.mkdirs("/index-files")
    for f in L:
        if known.get(f) != h[f]: pub.put(H + "out/" + f, "/" + f, f == "index.html"); known[f] = h[f]; n += 1; json.dump(known, open(H + "sent.json", "w"))
    pub.drop(); return n
def once(login):
    T = crawl(); p = page(T); f = H + "out/index.html"; bare = lambda x: re.sub(r"Last built [^<]*", "", x); old = open(f, encoding="utf-8").read() if os.path.exists(f) else ""
    if bare(old) != bare(p) or not login: open(f, "w", encoding="utf-8", newline="\n").write(p)
    n = send(login) if login else 0; print(time.strftime("%H:%M", time.gmtime()), len(p) // 1024, "KB,", n, "files sent", flush=True)
if __name__ == "__main__": once(sys.stdin.read() if "--send" in sys.argv else "")   # by hand, whenever something new is up: no automatic updates
