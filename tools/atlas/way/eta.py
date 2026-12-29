"""eta.py: how far each running ink list is, by pieces; what it will cost against its bound; the hours left at the last 40 minutes' speed"""
import json,os,collections,time,glob,sys
H=os.path.expanduser("~")
for a in sys.argv[1:]:
    i,j=a.split(":"); P=json.load(open(f"new/{i}/d/plan.json")); n=collections.Counter(); c=collections.Counter(); S=H+"/win/spot/jobs/"+j
    if not os.path.exists(S): print(j,"not listed yet"); continue
    for q in P: n[q["box"]]+=len(q["t"]); c[q["box"]]+=1
    D=[l.split("\t") for l in open(S+"/done.tsv")] if os.path.exists(S+"/done.tsv") else []; b=lambda r:r[1].split("-",1)[1]; d=sum(n[b(r)] for r in D); ch=sum(c[b(r)] for r in D); t=sum(n.values()); f=(d*5e-5+ch*1.7e-3)/(t*5e-5+len(P)*1.7e-3); J=json.load(open(S+"/job.json")); Z=json.load(open(S+"/state.json")); s=Z.get("spent"); s=s if isinstance(s,(int,float)) else 0
    w=2400; dl=sum(n[b(r)] for r in D if int(r[0])>time.time()-w); v=dl/w*3600; print(f"{i}: {len(D)} of {len(n)} boxes, {d} of {t} pieces ({f:.0%}); $ in state {s:.2f}, bound {J['dollars']}; {v:.0f} pieces an hour, {(t-d)/max(v,1):.1f} h left; {len(Z.get('m') or [])} machines ever")
