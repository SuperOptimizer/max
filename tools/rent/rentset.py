"""rentset.py: what is yours and not this repository's: $SPOT/settings.json ($SPOT: the folder of the tools' state, ~/win/spot if it is not set). An example:
{"store": "OWNER/NAME", "label": "spot-", "vast_key": "~/.config/vastai/vast_api_key", "store_key": "~/.cache/huggingface/token", "closed": "", "defaults": {"price_max": 2.5}}
store: a private dataset repository on Hugging Face, for packages and results. label: what the names of the tool's machines begin with; do not change it while some run.
vast_key, store_key: the files the keys are read from; no key stands here. closed: a regular expression; jobs that match rent verified machines only. defaults: a job's settings where it does not say otherwise. gate: {GROUP: COMMAND}, what must agree before pieces enter a job of that group (docs/rent.md).
Limits stand beside it: spot.py limit (dollars an hour), spot.py store (GB), wire (MB/s of the line at home), words.tsv (what names.py looks for)."""
import json, os
D = (os.environ.get("SPOT") or os.path.expanduser("~/win/spot")).replace("\\", "/")
class Set(dict):
    def __missing__(s, k): raise SystemExit(f"no {k!r} in {D}/settings.json: see {os.path.abspath(__file__)}, docs/rent.md")
C = Set(label="spot-", vast_key="~/.config/vastai/vast_api_key", store_key="~/.cache/huggingface/token", closed="", defaults={})
try: C.update(json.load(open(D + "/settings.json", encoding="utf8")))
except FileNotFoundError: pass
def key(k): return open(os.path.expanduser(C[k])).read().strip()
