"""costs.py: dollars and pieces of every ink job, from spot.py's books (reads only the sum and the count of each)"""
import json,glob,os
os.chdir(os.path.expanduser("~/win/spot/jobs"))
for f in sorted(glob.glob("*/state.json"),key=os.path.getmtime):
    j=os.path.dirname(f)
    if not any(k in j for k in ("ink","fink","0211","1447","1667","1218","0332","0358")): continue
    n=lambda p: sum(1 for _ in open(p)) if os.path.exists(p) else 0
    try: s=json.load(open(f)); print(j,round(s.get("spent",0),2),n(j+"/done.tsv"),n(j+"/pieces.txt"))
    except Exception as e: print(j,type(e).__name__)
