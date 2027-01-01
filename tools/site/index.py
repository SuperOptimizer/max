"""index.py [--send]: the index page of the community folder, dl.ash2txt.org/community-uploads/forrest/, from what lies there now.
crawl.py reads the listings, thumbs.py makes the previews; --send puts index.html and new previews up (the login comes on stdin and stays in memory). Everything on the page comes from the listings and the READMEs; only NOTE and FOLDERS below are written by hand."""
import html, json, os, re, shutil, sys, time, hashlib
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H)
import concurrent.futures as cf
from crawl import crawl
from thumbs import thumb
PRIZE = "0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 1545".split()
FOLDERS = {"volcomp/": "Everything above, scroll by scroll: scans, unwraps, ink maps, winding votes, surfaces", "atlas-30k-ink/": "Ink maps for all 29,359 patches of ATLAS-30K, both sides. <a href=\"atlas-30k-ink/view.html\">See some of them</a>", "surfcomp/": "The challenge's published segment surfaces, compressed", "ink3d/": "Checkpoints of an earlier 3D ink net", "ufsm/": "UFSM checkpoints: windings, recto and verso",
           "tsm/": "TSM checkpoints, teachers and labels", "models/": "Models: a small ink net for quick looks, image restoration", "nwc-warm/": "Compiled kernels for the nwc compiler"}
NOTE = {"PHerc1451": "A test scroll: please don't train on it.", "PHerc0306B": "A test scroll: please don't train on it."}
E = html.escape
THREE = "reader-v3-v4-studio/"
MODELS = {"ink2d-small-2.8m": "A small 2D ink net for a quick first look at a strip, not in place of Reader V3, V4 and Studio: it loses fine detail in letters. Read by nwc. CC BY-NC 4.0"}   # models/NAME: what it is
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
HAND = {"PHerc0804": ("PHerc0804-ink-s046", "ink2d-small-2.8m/", "sheet s046"), "PHerc0525": ("PHerc0525-ink-s059", "reader-v5/", "sheet s059"), "PHerc1585p": ("PHerc1585p-ink-sheets", "reader-v5/", "five sheets")}  # its only overview has 103 MB: one sheet, cut by hand, stands for it (NAME.jpg and NAME-s.webp in out/index-files); PHerc0525 (user, 2026-12-31): its plainest sheet instead of the overview of 148
MORE = {"PHerc1585p": ("PHerc1585p-ink-s022", "PHerc. 1585p: sheet 22 read by two nets in two scans", "Ink, sheet 22: Reader V5 at 8.1 µm, the Challenge’s canonical net at 2.4 µm", (("PHerc1585p-ink-sheets-controls", "Five sheets with controls"), ("PHerc1585p-ink-s022-control", "Sheet 22 with its control")))}   # a second ink picture under the first, and links to larger ones (user, 2026-12-31: on the piece's own card, not under Discoveries: no first letters there)
def pic(sc, d, q, jobs):
    """(preview job, link) of an unwrap and of its ink"""
    b = f"volcomp/{sc}/segments/{d}"; F = q["files"]; f = first(F, "overview-small.jpg", "overview-ct.jpg", "overview-filled.png"); S = I = None; n = f"{sc}-{d[:-1]}"
    if f: S = (n + "-surface", b + f, F[f][1] + F[f][0], "sheets" if "filled" in f else "surface"); jobs.append(S)
    lead = "ink2d-small-2.8m/" if sc == "PHercParis3" else "reader-v3-v4-studio/"  # Paris 3: the three nets left 130 boxes unread, the small net read all
    for i in sorted(q["ink"], key=lambda x: x != lead):
        L = q["ink"][i]; f = first(L, "overview.jpg", "overview-RESERVED.jpg", "overview-ink.jpg", "overview-large-y.jpg", "overview-forward.jpg")
        if f: I = (f"{n}-{i[:-1]}", b + "ink/" + i + f, L[f][1] + L[f][0], "ink" if "unroll" in d else "sheets", i); jobs.append(I[:4]); break
    if (not I or sc in ("PHerc0525", "PHerc1585p")) and sc in HAND and HAND[sc][1] in q["ink"]: I = ("hand-" + sc, f"index-files/{HAND[sc][0]}.jpg", "", "sheets", HAND[sc][1])
    return S, I
def rows(T):
    out = []; jobs = []
    for s in T["scrolls"]:
        n = s["name"]; seg = {d: q for d, q in s["segments"].items() if d.startswith(("max-unroll", "max-sheets"))}; low = sorted((d for d in seg if "RESERVED" not in d and "damaged" not in d), key=lambda d: (bool(seg[d]["ink"]) if "sheets" in d else True, "vctomo" in d, d.rstrip("/"))); res = sorted((d for d in seg if "RESERVED" in d), key=lambda d: ("vctomo" in d or "vctomo" not in "".join(seg), d.rstrip("/")))
        r = {"n": n, "s": s, "main": low[-1] if low else None, "res": res[-1] if res else None}; r["old"] = [d for d in s["segments"] if d not in (r["main"], r["res"])]
        r["before"] = next((d for d in reversed(low[:-1]) if THREE in seg[d]["ink"]), None) if low and THREE not in seg[low[-1]]["ink"] and n not in ("PHercParis4", "PHerc0332") else None
        for k in ("main", "res", "before"):
            if r[k]: r[k + "p"] = pic(n, r[k], seg[r[k]], jobs)
        r["kind"] = "prize" if n[5:] in PRIZE else "piece" if r["main"] and "sheets" in r["main"] else "scroll" if r["main"] or r["res"] else "scan"
        out.append(r)
    with cf.ThreadPoolExecutor(3) as ex: th = dict(zip([j[0] for j in jobs], ex.map(lambda j: thumb(*j), jobs)))
    th.update({"hand-" + k: v[0] + "-s.webp" for k, v in HAND.items()}); return out, th
def links(sc, d, q, s):
    """the links of one unwrap"""
    b = f"volcomp/{sc}/segments/{d}"; o = [a(b, "Unwrap" if "unroll" in d else "Sheets")]; ink = s["pred"].get("ink/", {}); F = q["files"]; k = next((f for f in F if f.endswith(".sfc")), "")
    if "wraps/" in F or k and "sheets" in d: o.append(a(b + ("wraps/" if "wraps/" in F else ""), "tifxyz"))   # (user, 2026-12-30: every surface in two forms; sheets are a tifxyz each in the folder itself)
    if k: o.append(a(b + k, "sfc" + (f" ({F[k][0]})" if F[k][0] not in ("", "-") else "")))
    for i in sorted(q["ink"], key=lambda x: x != "reader-v3-v4-studio/"): o.append(a(b + "ink/" + i, "Ink pictures" + ("" if i.startswith("reader-v3") else f", {nets(i)}")))
    if sc == "PHercParis4":  # user, 2026-12-29: the small net alone is its ink map; 15 of 174 boxes of the three nets are not linked
        o += [a(f"volcomp/{sc}/representations/predictions/ink/{m}", "Ink maps") for m in ink if m == f"ink2d-small-2.8m-{d}"]
        ink = {}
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
    if r["before"] and r["beforep"][1]: J = r["beforep"][1]; held = " (on the version before)"
    if not J and r["res"] and r.get("resp") and r["resp"][1]: J = r["resp"][1]; held = " (from the reserved third)"
    if J and J[0].startswith("hand-"): held = f" ({HAND[n][2]})"
    size = f'{f["m"]:.2f} m long, {f["cm"]:.1f} cm high' if "m" in f else ""
    if not size and "sheets" in m: k = sum(bool(re.fullmatch(r"s\d+/", x)) for x in q["files"]); size = f"{k} sheets" if k else ""
    fig = lambda p, alt, cap: f'<figure>{a(p[1], f"""<img src="index-files/{th[p[0]]}" alt="{E(alt, True)}" width="720" height="450" loading="lazy">""")}<figcaption>{cap}</figcaption></figure>' if p and th.get(p[0]) else ""
    X = MORE.get(n); more = lambda x: x if not X else f'<div>{x}<figure style="margin-top:14px"><a href="index-files/{X[0]}.jpg"><img src="index-files/{X[0]}-s.webp" alt="{E(X[1], True)}" width="720" height="450" loading="lazy"></a><figcaption>{X[2]}</figcaption></figure></div>'
    state = "" if J else ("Ink maps are being made" if any(x.startswith("reader-v3-v4-studio-max-") for x in s["pred"].get("ink/", {})) else "No ink maps yet"); cap = f"Ink, {nets(J[4])}{held}" if J else ""
    o = f'<article id="{E(n)}" data-k="{E((n + " " + name(n)).lower())}"><div class="who"><h3>{E(name(n))}</h3><p>{size}{"<br>" if size else ""}{made(m)}</p>{bar(f, top)}{"<p>" + NOTE[n] + "</p>" if n in NOTE else ""}</div>'
    o += fig(S, f"{name(n)}: part of the unwrapped surface", "Surface") + (more(fig(J, f"{name(n)}: part of the ink map", cap)) if J else f'<div class="none">{state}</div>')
    o += f'<div class="go"><p>{" ".join(links(n, m, q, s))}</p>'
    if X: o += f'<p>{" ".join(a(f"index-files/{u}.jpg", t) for u, t in X[3])}</p>'
    if r["before"]: o += f'<p><span>Ink of the three nets, on the version before</span> {" ".join(links(n, r["before"], s["segments"][r["before"]], s))}</p>'
    if not r["main"]: o += "<p><span>The whole scroll in one strip, its reserved top third included.</span></p>"
    if r["main"] and r["res"]: o += f'<p><span>With the reserved third</span> {" ".join(links(n, r["res"], s["segments"][r["res"]], s))}</p>'
    o += f'<p>{" ".join(rest(s, r))}</p>'
    if r["old"]: o += f'<details><summary>Other and earlier versions</summary><p>{" ".join(a(f"volcomp/{n}/segments/{d}", E(d.strip("/"))) for d in sorted(r["old"], reverse=True))}</p></details>'
    return o + "</div></article>" + hand(f"extra-{n}.html").strip()   # a second card under a scroll's own, written by hand (PHerc1447, user, 2026-12-31: the unwrap through Samir's patches, pictures only)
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
    return sorted(L, reverse=True)[:12]
PACKED = (71, 292.6, 6.62)   # scans that both volcomp/ and the Challenge's bucket hold under one name, TB there, TB here, all levels; 30 December 2026, from file listings: a sample of rows there (error about 1 %), nearly all files here; 67 of the 71 lie there uncompressed, 4 in lossless zstd. Not against its own vcd3d copies (77 TB for 70 of them)
UNFIT = ("PHerc0490B", "PHerc0803", "PHerc0804", "PHerc1455", "PHerc1542")   # scrolls, not fragments (data browser), whose turns could not be counted: cut into single sheets like the fragments
def numbers(R):
    """the corpus in numbers, from the READMEs of the newest whole version of each scroll (the RESERVED ones hold the whole height)"""
    q = lambda r, d: r["s"]["segments"][d]; S = [facts(q(r, r["res"] or r["main"]).get("readme", "")) for r in R if r["kind"] in ("prize", "scroll")]; P = []
    for r in R:
        if r["kind"] != "piece": continue
        m = re.search(r"([\d,]+) (?:automatically found|single) papyrus sheets, ([\d,]+) cm2", q(r, r["main"]).get("readme", "")); P.append([int(x.replace(",", "")) for x in m.groups()] + [r["n"]] if m else [0, 0, r["n"]])
    if any("t" not in f or "m" not in f for f in S) or any(not p[0] for p in P): raise SystemExit("a README without its figures: numbers not made")
    G = letters(R); t = sum(f["t"] for f in S); l = sum(f["l"] for f in S); sh = sum(p[1] for p in P); no = [p for p in P if p[2] in UNFIT]; assert len(no) == len(UNFIT); todo = [r["n"] for r in R if not (r["main"] or r["res"])]
    dls = sum(any("dls" in v and "recon" in v for v in r["s"].get("volumes", {})) for r in R); dec = [r["n"] for r in R if any("1.65m-99keV" in v for v in r["s"].get("volumes", {}))]   # the seven of 1 to 5 December 2026; the Challenge's own (1.6m-99keV) are of 22 and 23 December
    big = max(S, key=lambda f: f["m"])
    L = [(f"{len(S)}", "scrolls laid out as one long strip each"), (f"{sum(f['m'] for f in S):.0f} m", f"of strip, end to end, estimated; the longest is {big['m']:.1f} m"), (f"{(t + l + sh) / 1e4:.0f} m²", "of papyrus surface, estimated"), (f"{len(P) - len(no)}", "fragments segmented into single sheets"), (f"{len(no)}", f"scrolls that could not be spiral fitted, with an estimated {sum(p[1] for p in no) / 1e4:.1f} m² of papyrus still pulled from them"), *([(f"{len(todo)}", f"scroll{"s" * (len(todo) > 1)} yet to be attempted: {E(", ".join(name(x) for x in todo))}")] if todo else []),
         (f"{dls}", "scans reconstructed by @MAKER@ from the raw X-ray images of the Diamond Light Source"), (f"{len(dec)}", f"December fragments reconstructed by @MAKER@ before official volumes were supplied, yielding {len([x for x in dec if x in G['ours'] or x[5:] in G['ours']])} possible first letters"),
         (f"{PACKED[1] / PACKED[2]:.0f}×", f"average compression of {PACKED[0]} scans, lossy, against the Challenge's originals: {PACKED[1]:.0f} TB kept in {PACKED[2]:.1f} TB, {PACKED[1] - PACKED[2]:.0f} TB saved, estimated")]
    return "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in L)
def letters(R):
    """the scrolls and pieces listed under possible first letters; written by hand"""
    G = {"ours": "0332 0826 1592p 1756p Paris3 cass94snumero".split()}
    have = {r["n"] for r in R if r["kind"] != "scan"}; bad = [x for x in G["ours"] if x not in have and "PHerc" + x not in have]
    if bad: raise SystemExit(f"letters named on scrolls that are not laid out here: {bad}")
    return G
def firsts(R):
    letters(R); V = "volcomp/"; I = "index-files/found-"; K = "/ink/reader-v3-v4-studio/"
    S94 = V + "cass94snumero/segments/max-sheets-20261223b/"; S3, S8 = V + "PHerc0332/segments/max-unroll-20261229", V + "PHerc0826/segments/max-unroll-20261229-v2-RESERVED"
    OWN = {"1756p": ("1756p-sheet51", "1756p"), "1592p": ("1592p-s020-v5", "1592p"), "cass94": ("cass94-reader-v5", "cass94"), "0332": ("0332-reader-v5", "0332-reader-v5")}  # full picture and preview, where they are not found-N.jpg and found-N-s.webp
    one = lambda n, w, h, alt, text, L: f'<figure data-k="pherc{n} pherc. {n} first letters">{a(I + OWN.get(n, (n, n))[0] + ".jpg", f"""<img src="{I}{OWN.get(n, (n, n))[1]}-s.webp" alt="{E(alt, True)}" width="{w}" height="{h}" loading="lazy">""")}<figcaption><strong>{"Cassetto 94 senza numero" if n == "cass94" else "PHerc. " + n}</strong> {text}<span>{" ".join(a(u, x) for u, x in L)}</span></figcaption></figure>'
    BY = "Picture: Samir Lerognon."
    pic = lambda f, w, h, t, x: f'<figure data-k="pherc1756p pherc. 1756p first letters">{a(f"{I}1756p-{f}.jpg", f"""<img src="{I}1756p-{f}-s.webp" alt="{t} of PHerc. 1756p, ink maps{" by Samir Lerognon" if x else ""}" width="{w}" height="{h}" loading="lazy">""")}<figcaption><strong>{t}</strong> {x}</figcaption></figure>'
    return f'''<h3>Possible first letters</h3><p class="lead">Letter shapes standing in rows, on scrolls and loose pieces from which no letters are known to have been published before. No papyrologist has looked at them yet, so some may turn out not to be writing. Where no author is named, the picture is the mean of Reader V3, V4 and Studio on unwraps by @MAKER@, and each of the three shows the same shapes. PHerc. Paris 3 above belongs here too.</p><div class="firsts">{
        one("1756p", 1200, 640, "Two torn sheets with thick dark Greek capitals in rows, on ink maps", "The two outermost sheets of this loose piece, at its open face. Samir Lerognon (@qual) was the first to find and share ink on it, on a scan reconstructed by @MAKER@. This picture is by @MAKER@ and came later: the mean of three nets, which each show the same shapes. Read backwards as a check, the layers show no letters.", [("#samir1756p", "Samir's first pictures"), ("#closer1756p", "Closer look"), (V + "PHerc1756p/segments/max-sheets-20261223/ink/reader-v3-v4-studio/", "Ink pictures of all sheets"), (V + "PHerc1756p/segments/max-sheets-20261223/", "All its sheets")])}{
        one("cass94", 1200, 640, "Dark rows of joined Greek letter shapes on four sheets, on ink maps by Reader V5", "Rows on four single sheets of this loose piece. Ink net and picture by Domenico Russo (@Klavis), Reader V5, on sheets cut by @MAKER@.", [(I + "cass94-s062.jpg", "Sheet s062, three other nets"), (I + "cass94-long-sheet.jpg", "A long torn sheet"), (I + "cass94-s057-s059.jpg", "Sheets s057 to s059 (the “reverse” panels are mirror images)"), (S94 + "ink/", "All ink pictures"), (S94, "All its sheets")])}{
        one("1592p", 1200, 640, "Three rows of dark joined strokes on a torn sheet, on an ink map by Reader V5", "Rows about 5.5 mm apart on sheet s020 of this loose piece. Ink net: Reader V5 by Domenico Russo (@Klavis), on the Challenge’s 2.4 µm scan; sheets cut and read by @MAKER@. Reader V3, V4, Studio and the Challenge’s canonical net each show the same rows. Read backwards as a check, the layers do not show them. Which way is up is a guess, and no letter has been read yet.", [(I + "1592p-s020-v5.jpg", "Whole sheet with its check"), (I + "1592p-s020-canonical.jpg", "The canonical net"), (I + "1592p-s020-three-nets.jpg", "Reader V3, V4 and Studio, each alone"), (I + "1592p-s048-s054-v5.jpg", "Two more sheets"), (V + "PHerc1592p/segments/max-sheets-20261223/", "All its sheets")])}{
        one("0826", 1200, 640, "Two groups of dark letter shapes in rows, with clear ground between them, on an ink map", "Two columns side by side, 74 to 80 cm from the core. Four more rows stand lower down, 107 to 110 cm from the core. This picture is from the reserved top third: not for training.", [(S8 + K + "ink-RESERVED-008.jpg", "50 cm around it"), (S8 + "/", "Unwrap")])}{
        one("0332", 1200, 627, "Rows of dark Greek letter shapes below the torn upper edge of a scroll, on an ink map by Reader V5", 'Rows at the upper edge, about 7.5 cm wide. Ink and picture by Domenico Russo (@Klavis), Reader V5, which has never learnt from this scroll. The three-net map by @MAKER@ shows the same shapes, blurred, 63 to 67 cm from the core. Another author has had <a href="https://huggingface.co/datasets/zappazappa/PHerc0332-line05-closeup">seven ink maps of a strip of this scroll</a> online since 22 December 2026, without a reading.', [(I + "0332-reader-v5.jpg", "Beside Reader V4 and V3"), (I + "0332.jpg", "Three-net map of the place"), (S3 + K + "ink-003.jpg", "50 cm around it"), (S3 + "/", "Unwrap")])}</div>
<h3 id="samir1756p">PHerc. 1756p: the first ink, by Samir Lerognon</h3><p class="lead">The first ink pictures of this piece, made and shared by Samir Lerognon (@qual), on a scan reconstructed by @MAKER@. Ink is orange. The sheets are mirrored left to right, so the letters look reversed.</p><div class="gal">{
        pic("sheets48-52", 1200, 540, "Sheets 48 to 52", BY)}{pic("sheets38-41", 1200, 540, "Sheets 38 to 41", BY)}{pic("sheets32-34", 1200, 540, "Sheets 32 to 34", BY)}{pic("sheets18-21", 1200, 540, "Sheets 18 to 21", BY)}</div>
<h3 id="closer1756p">PHerc. 1756p: a closer look at three sheets</h3><p class="lead">Pictures by @MAKER@, shared after Samir's, with the same sheet numbers. Each shows six views: the mean of three ink nets, the CT scan, the layers read backwards as a check, then Reader V4, Reader V3 and Studio alone.</p><div class="gal three">{
        pic("sheet51", 840, 640, "Sheet 51", "")}{pic("sheet52", 840, 640, "Sheet 52", "")}{pic("sheet49", 840, 640, "Sheet 49", "")}</div>'''
def hand(n): return open(H + n, encoding="utf-8").read() if os.path.exists(H + n) else ""   # parts written by hand, kept beside this program and not in the repository
def found():
    """the discoveries: found.html, written by hand and kept beside this program, not in the repository; the pictures found-* lie in out/index-files"""
    f = H + "found.html"; return open(f, encoding="utf-8").read() if os.path.exists(f) else ""
def page(T):
    R, th = rows(T); by = lambda k: [r for r in R if r["kind"] == k]; P = by("prize"); top = max((facts(q.get("readme", "")).get("m", 0) for s in T["scrolls"] for q in s["segments"].values()), default=1)
    have = [r for r in P if r["main"] or r["res"]]; wait = [r for r in P if not (r["main"] or r["res"])]; inked = [r for r in have if (r.get("mainp") or (0, 0))[1] or any(q["ink"] for q in r["s"]["segments"].values())]
    m = sum(facts(r["s"]["segments"][r["res"] or r["main"]].get("readme", "")).get("m", 0) for r in R if r["kind"] in ("prize", "scroll")); hero = "index-files/" + next((x for x in os.listdir(H + "out/index-files") if x.startswith("hero-")), "")
    sec = lambda i, t, p, L: f'<section id="{i}"><h2>{t}</h2><p class="lead">{p}</p>{"".join(row(r, th, top) for r in L)}</section>'
    scan = by("scan") + wait
    b = f'''<header><div class="in"><h1>Herculaneum scrolls, unrolled</h1><p>Unwrapped surfaces, ink maps, scans and labels for the carbonised papyri of the Vesuvius Challenge. {len([r for r in R if r["kind"] in ("prize", "scroll")])} scrolls laid flat so far, {m:.0f} m of papyrus. Free to take. Every picture opens in a viewer with contrast, gamma, colours, and the ink laid over the papyrus.</p></div>
<a class="hero" href="volcomp/PHerc0139/segments/max-unroll-20261228-vctomo/"><img src="{hero}" alt="Columns of writing on PHerc. 0139 as an ink map" width="2400" height="640"></a><p class="in cap">PHerc. 0139, about a third of a metre. Dark is where three ink nets say there is ink.</p></header>
<nav><div class="in"><a href="#found">Discoveries</a><a href="#prize">Prize scrolls</a><a href="#scrolls">Other scrolls</a><a href="#pieces">Loose pieces</a><a href="#scans">Scans</a><a href="#models">Models</a><a href="#folders">All folders</a><a href="#thanks">Acknowledgments</a><label for="find">Find a scroll</label><input id="find" type="search" placeholder="0125" autocomplete="off"></div></nav>
<main class="in"><section id="new"><h2>Latest</h2><ul class="new">{"".join(f"<li><time>{when(t)}</time>{a(u, f'<strong>{E(name(n))}</strong> {E(w)}')}</li>" for t, n, w, u in latest(T))}</ul></section>
<section id="found"><h2>Discoveries</h2><p class="lead">Writing that stands out on the ink maps. The readings are possible readings by informed members of the community, not by the Vesuvius Challenge's papyrologists.</p>{found()}{firsts(R)}</section>
<section id="numbers"><h2>The corpus in numbers</h2><dl class="num">{numbers(R)}</dl></section>
<section id="read"><h2>Before you use any of this</h2><div class="cols"><p><strong>The surfaces and ink maps were not checked by hand.</strong> The surfaces are made by programs and can step onto a neighbouring sheet. The ink maps are the answers of nets: they also mark fibres, cracks and folds. The page gives no readings of its own; the possible readings under Discoveries name their authors. Words of several of these scrolls have been published by others: see the <a href="https://scrollprize.org/winners">Vesuvius Challenge's winners page</a>. Each folder's README says how good it is and names the nets and their authors.</p>
<p><strong>Folders named RESERVED hold or include the top third of a prize scroll.</strong> That part is held back for judging. Nobody should train on it, on its pictures or on ink maps made from it.</p>
<p class="key"><strong>Colours of the surfaces.</strong> <i class="t"></i>grey is trusted, <i class="l"></i>tan most likely right, <i class="b"></i>blue bridged without following papyrus, <i class="r"></i>red claimed by two places at once. The bar beside each scroll shows its length to scale.</p></div></section>
{sec("prize", "The 13 prize scrolls", f"{len(have)} are unwrapped and {len(inked)} have ink maps." + (f" Still to come: {', '.join(E(name(r['n'])) for r in wait)}." if wait else ""), have)}
{sec("scrolls", "Other scrolls", "Whole scrolls outside the prize.", by("scroll"))}
{sec("pieces", "Loose pieces", "Fragments and stacks that don't wind round a middle, cut into their single sheets.", by("piece"))}
<section id="scans"><h2>Scans without an unwrap here yet</h2><p class="lead">Compressed copies of the scans, with predictions where there are any.</p><ul class="scan">{"".join(f'<li id="{E(r["n"])}" data-k="{E((r["n"] + " " + name(r["n"])).lower())}"><strong>{E(name(r["n"]))}</strong> {" ".join(rest(r["s"], r))}</li>' for r in sorted(scan, key=lambda r: r["n"]))}</ul></section>
<section id="models"><h2>Models</h2><p class="lead">Weights to run yourself.</p><ul class="scan">{"".join(f'<li data-k="{E((d + " " + t).lower())}"><strong>{a("models/" + d + "/", E(d))}</strong> {E(t)}</li>' for d, t in MODELS.items())}</ul></section>
<section id="folders"><h2>All folders</h2><ul class="fold">{"".join(f"<li>{a(d, E(d))}<span>{FOLDERS.get(d, '')}</span></li>" for d in T["top"] if d.endswith("/") and d != "index-files/")}</ul></section>{hand("thanks.html")}</main>
<footer><div class="in"><p>Scans: <a href="https://scrollprize.org/data">Vesuvius Challenge</a>, under its data terms. Ink nets: Reader V3, V4 and V5 by Domenico Russo; Studio by Priyank Aranke, whose maps are CC BY-NC 4.0, as is everything made with them. Windings: Winding Surface Model v3 by ScrollPrize.</p><p>This page is made by a program from what lies in the folders. Last built {time.strftime("%d %b %Y, %H:%M", time.strptime(T["time"], "%Y-%m-%d %H:%M")).lstrip("0")} UTC.</p></div></footer>'''
    who = open(H + "maker.txt", encoding="utf-8").read().strip() if os.path.exists(H + "maker.txt") else "the owner of this folder"   # kept beside this program, not in the repository
    return (open(H + "head.html", encoding="utf-8").read() + b + open(H + "tail.html", encoding="utf-8").read()).replace("@MAKER@", who)
def send(login, H=H):
    sys.path[:0] = [H + "../atlas", H + "lib", os.environ.get("PYLIB", H + "lib")]   # pub.py lies in tools/atlas, paramiko where PYLIB says
    import pub; pub.init(login); known = json.load(open(H + "sent.json")) if os.path.exists(H + "sent.json") else {}; n = 0
    L = ["index-files/" + f for f in sorted(os.listdir(H + "out/index-files"))] + ["view.html", "index.html"]; shutil.copyfile(H + "view.html", H + "out/view.html"); h = {f: hashlib.sha256(open(H + "out/" + f, "rb").read()).hexdigest() for f in L}
    if pub.BAD.search(open(H + "out/index.html", "rb").read()): raise SystemExit("the page holds a private path: not sent")
    pub.mkdirs("/index-files")
    for f in L:
        if known.get(f) != h[f]: pub.put(H + "out/" + f, "/" + f, f in ("index.html", "view.html")); known[f] = h[f]; n += 1; json.dump(known, open(H + "sent.json", "w"))
    pub.drop(); return n
def once(login):
    T = json.load(open(H + "tree.json", encoding="utf-8")) if "--words" in sys.argv else crawl(); p = page(T)   # --words: only the wording changed, the folders are not read again
    f = H + "out/index.html"; bare = lambda x: re.sub(r"Last built [^<]*", "", x); old = open(f, encoding="utf-8").read() if os.path.exists(f) else ""
    if bare(old) != bare(p) or not login: open(f, "w", encoding="utf-8", newline="\n").write(p)
    n = send(login) if login else 0; print(time.strftime("%H:%M", time.gmtime()), len(p) // 1024, "KB,", n, "files sent", flush=True)
if __name__ == "__main__": once(sys.stdin.read() if "--send" in sys.argv else "")   # by hand, whenever something new is up
