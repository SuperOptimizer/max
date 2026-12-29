"""trial.py: a tenth of every new strip is read first.
trial.py pick ID           which boxes: strips/ID/trial.txt; evenly spread, and every metre along the strip gets its share, for a box cuts many turns and touches about seven metres; trusted ground counts whole, likely ground half; job.py lists these alone
trial.py follow ID STOP RANK   waits until their maps are public, asks writing.py on a verified laying machine: strips/ID/trial.json, trial.jpg, trial-2.jpg (the longest chain of every metre and more). z of 3 and more: there are rows, the rest is listed at once (job.py ID STOP RANK rest go). Else strips/ID/LOOK is written and nothing more is read: somebody looks at trial.jpg. Of 13 strips with writing 5 stand below 3, PHerc1447 at -6, so the number alone stops nothing (docs/ink3d.md)
trial.py more ID STOP RANK [go]   the sheet is doubtful: a second tenth, then both are tested together
trial.py test ID           the test alone, now, on whatever is public
Read whole at once: a strip with the file strips/ID/WHOLE"""
import sys,os,json,re,time,io,tarfile,subprocess; H=os.path.expanduser("~").replace(chr(92),"/"); os.chdir(H+"/inkgen/atlas"); T=H+"/max-wt/atlas/tools/atlas/way/"; sys.path[:0]=["strips",T]
say=lambda *a:print(time.strftime("%d %H:%M",time.gmtime()),*a,flush=True); rd=lambda f:open(f,encoding="utf8").read() if os.path.exists(f) else ""
def pick(i,share=.1,more=False):   # each next box: far from all chosen (a little by its ground), and full of ground from metres that have less than their share; until SHARE of the whole is there and every metre has .7 of its share, at most 1.6 times SHARE
    import numpy as np, writing
    P=json.load(open(f"new/{i}/d/plan.json")); h,w=map(int,rd(f"new/{i}/s.txt").split()[:2]); g=np.memmap(f"new/{i}/s.g.u8","u1","r",shape=(h,w)); M=8*json.load(open(f"new/{i}/d/strip.json"))["um"]*1e-6; T={}; G={}; t=0.
    for c in P:
        for p in c["t"]:
            r,q=map(int,re.search(r"-r(\d+)-c(\d+)",p["id"]).groups()); v=g[r:r+86:4,q:q+86:4]; s=float((v==3).sum()/max((v>1).sum(),1)); m=int((q+43)*M); t+=p["a"]*s
            for D,a in ((T,p["a"]*(.5+.5*s)),(G,p["a"])): D.setdefault(c["box"],{}); D[c["box"]][m]=D[c["box"]].get(m,0)+a
    N=sorted(T); m=1+max(k for d in T.values() for k in d); W=np.array([[T[n].get(k,0) for k in range(m)] for n in N]); X=np.array([writing.corner(n) for n in N]); A=W.sum(1); all_=W.sum(0); L=[N.index(n) for n in rd(f"strips/{i}/trial.txt").split() if n in N] if more else []; n0=len(L); share=share*2 if more else share
    ok=A>.5*np.median(A); d=np.min([np.linalg.norm(X-X[k],axis=1) for k in L],0) if L else np.ones(len(N))*np.linalg.norm(X.max(0)-X.min(0))
    while 1:
        q=W[L].sum(0); low=q<.7*share*all_; s=q.sum()/all_.sum()
        if (s>=.93*share and not low[all_>.02*all_.sum()].any()) or s>=1.6*share or len(L)==len(N): break
        gain=np.minimum(np.maximum(share*all_-q,0),W)[:,low if s>=.93*share else slice(None)].sum(1); w=np.where(ok,d*A**.25*(.05+gain/A.max()),0); w[L]=-1; k=int(w.argmax()); L.append(k); d=np.minimum(d,np.linalg.norm(X-X[k],axis=1))
    B=[N[k] for k in L]; open(f"strips/{i}/trial.txt","w",newline="\n").write("\n".join(B)+"\n"); a=np.array([[G[n].get(k,0) for k in range(m)] for n in N]); f=a[L].sum(0)/np.maximum(a.sum(0),1)
    say(i,len(B),"of",len(N),"boxes"+(f" ({len(B)-n0} new)" if more else " first")+f", {a[L].sum():.0f} of {a.sum():.0f} cm2; trusted: {t/a.sum():.2f} of the strip; read of each metre, %:",*(f"{100*v:.0f}" for v in f)); return B
def test(i):
    import way, far; S=way.spec(i); B=set(rd(f"strips/{i}/trial.txt").split()); N=[n for n in rd(f"strips/{i}/maps.txt").split() if not B or re.sub(r"-\d+\.parquet$","",n) in B]; J=json.load(open(f"new/{i}/d/strip.json")); assert N,"no maps are public"
    m=far.ready(4,12); R=f"/root/a80a/trial-{i}"; b=io.BytesIO()
    with tarfile.open(fileobj=b,mode="w") as t:
        for n,d in (("writing.py",open(T+"writing.py","rb").read()),(i+".names","\n".join(N).encode()),(i+".json",json.dumps({k:J[k] for k in ("h","w","um")}).encode())): q=tarfile.TarInfo(n); q.size=len(d); t.addfile(q,io.BytesIO(d))
    ssh=lambda c,**k:subprocess.run(far.ssh(m)+[c],capture_output=True,**k); r=ssh(f"mkdir -p {R} && cd {R} && tar xf -",input=b.getvalue()); assert r.returncode==0,r.stderr[-300:]
    r=ssh(f"cd {R} && OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 19 /root/a80a/v/bin/python -W ignore writing.py {i} {far.TOP}{S['maps']}/maps out look",stdin=subprocess.DEVNULL); o=r.stdout.decode(errors="replace"); assert "WRITING" in o,f"{m[0]}, ssh ended with {r.returncode}: "+(o+r.stderr.decode(errors="replace"))[-600:]
    q=json.loads(o.split("WRITING ",1)[1].split("\n")[0]); 
    for k in ("","-2","-3"):
        p=ssh(f"cat {R}/out{k}.jpg",stdin=subprocess.DEVNULL).stdout
        if not p and k: os.path.exists(f"strips/{i}/trial{k}.jpg") and os.remove(f"strips/{i}/trial{k}.jpg"); continue   # (a sheet of an earlier test)
        assert p[:2]==b"\xff\xd8" and p[-2:]==b"\xff\xd9","the sheet did not come whole"; open(f"strips/{i}/trial{k}.jpg","wb").write(p)
    ssh(f"rm -r {R}",stdin=subprocess.DEVNULL); json.dump(q,open(f"strips/{i}/trial.json","w")); say(i,q); return q
def follow(i,stop,rank):
    B=set(rd(f"strips/{i}/trial.txt").split()); bad=0
    while not B<={re.sub(r"^\d+-","",n) for n in rd(f"strips/{i}/sent.txt").split()}: time.sleep(60)
    while 1:
        try: q=test(i); break
        except (AssertionError,SystemExit,OSError,subprocess.SubprocessError) as e: bad+=1; say("the test did not run:",type(e).__name__,str(e)[-300:]); assert bad<9; time.sleep(300)
    if not re.search(r"v\d+R?$",i): return say("the tenth: z %.1f, %s; the whole strip is listed whatever it says "%(q["z"],"rows" if q["z"]>=3 else "no clear rows"))
    if q["z"]>=3: say("rows: the rest is listed"); say(subprocess.run([sys.executable,"strips/job.py",i,stop,rank,"rest","go"],capture_output=True,text=True).stdout[-700:]); return
    open(f"strips/{i}/LOOK","w").write(json.dumps(q)); say("LOOK at strips/"+i+"/trial.jpg; nothing more is read until then")
def more(i,stop,rank,*go):
    pick(i,more=True); os.path.exists(f"strips/{i}/LOOK") and os.remove(f"strips/{i}/LOOK"); print(subprocess.run([sys.executable,"strips/job.py",i,stop,rank,"more",*go],capture_output=True,text=True).stdout[-700:])
if __name__=="__main__": {"more":more,"pick":pick,"test":test,"follow":follow}[sys.argv[1]](*sys.argv[2:])
