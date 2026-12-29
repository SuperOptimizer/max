"""mapsite.py SITE NAME [RAW/pieces.json] < flatup.py's lines: where one may draw on a strip, for the map page: SITE/map/NAME.json {ground: {K: PNG}, small: {ID: [top, left]} the small pieces cut from this unwrap before}. It grows as the stretches get ready; trust.py's lines give the shade over ground that is not to be trusted; every other line is passed on.
mapsite.py SITE --page STRIPS.json: SITE/map/index.html from map.html; STRIPS: [{id, scroll, unwrap, turn}], only those that have a SITE/map/ID.json"""
import json, os, sys
S, N = sys.argv[1:3]; O = S + "/map"; os.makedirs(O, exist_ok=True); U = "https://dl.ash2txt.org/community-uploads/forrest/volcomp/%s/segments/%s/flat"
def put(f, b):
    with open(f + ".new", "wb") as o: o.write(b)
    os.replace(f + ".new", f)
if N == "--page":
    L = [{**s, "url": U % (s["scroll"], s["unwrap"])} for s in json.load(open(sys.argv[3])) if os.path.exists(f"{O}/{s['id']}.json")]; t = open(os.path.dirname(os.path.abspath(__file__)) + "/map.html", encoding="utf8").read(); assert "/*STRIPS*/[]" in t; put(O + "/index.html", t.replace("/*STRIPS*/[]", json.dumps(L)).encode()); print(len(L), "strips")
else:
    f = f"{O}/{N}.json"; D = json.load(open(f)) if os.path.exists(f) else {"ground": {}, "small": {}}
    if len(sys.argv) > 3: D["small"] = {p["id"]: [p["top"], p["left"]] for p in json.load(open(sys.argv[3])) if p["scroll"] == "PHerc" + N}
    for l in sys.stdin:
        if l.startswith("GROUND "): _, k, b = l.split(); D["ground"][k] = "data:image/png;base64," + b; put(f, json.dumps(D).encode())
        elif l.startswith("TRUST "): _, k, b = l.split(); D.setdefault("trust", {})[k] = "data:image/png;base64," + b
        else: print(l, end="", flush=True)
    if "trust" in D: put(f, json.dumps(D).encode())
