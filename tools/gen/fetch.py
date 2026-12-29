"""fetch.py PACK OUT [UNIT..]: (on the bench's machine) the scans' chunks that pick.py lists (PACK/UNIT.ct), from the organisers' packed copies (voxel for voxel the raw scan: tools/rawcopy.py), written as volcomp q 1 into OUT/VOLUME.zarr/LEVEL (out/recode). data/reserved.tsv is asked first.
Fragments' scans come from the laptop. Safe to run again"""
import sys,os,json,shutil,time
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+"/.."); import rawcopy as R; from reserved import table
from concurrent.futures import ThreadPoolExecutor
P,O=sys.argv[1:3]; U=json.load(open(P+"/units.json")); T=table(H+"/../../data/reserved.tsv"); t0=time.time()
for n in sys.argv[3:] or U:
    u=U[n]
    if "/" not in u["scan"]: continue
    sc,_,vol,lv=u["scan"].split("/"); sid=vol[:14]; first=T[sid][1]; K=[tuple(map(int,l.split())) for l in open(f"{P}/{n}.ct")]
    if first is not None and (max(k[0] for k in K)+1)*128>first: raise SystemExit(n+": chunks in the barred part")
    base=f"{R.B}{u['scan']}"; pack=base.replace(".zarr/",R.PACK+"/"); dst=f"{O}/{vol}/{lv}"; os.makedirs(dst,exist_ok=True); assert json.loads(R.get(base+"/.zarray"))["shape"]==u["shape"]; meta=None if first is not None else R.get(pack+"/zarr.json").decode(); S={}; W=8 if meta is None else json.loads(meta)["chunk_grid"]["configuration"]["chunk_shape"][0]//128
    for k in K:
        if not os.path.exists(f"{dst}/c/%d/%d/%d"%k): S.setdefault(tuple(c//W for c in k),[]).append(k)
    if first is not None: open(f"{O}/{vol}.fetched","a").writelines("%d/%d/%d\n"%k for q in S.values() for k in q)   # (a scan with a barred part: read raw, chunk by chunk, as tools/rawcopy.py does)
    def shard(s):
        d=f"{O}/tmp-{n}/%d-%d-%d"%s; shutil.rmtree(d,ignore_errors=True); os.makedirs(d)   # (this shard's own scratch)
        ok=R.rawset(d,S[s],base,u["shape"])>=0 if first is not None else R.packset(d,s,S[s],pack,meta)
        m=R.recode(d,"1",dst,S[s]) if ok else "nothing there"; shutil.rmtree(d,ignore_errors=True); return m
    with ThreadPoolExecutor(10) as e: L=list(e.map(shard,sorted(S)))
    print(f"{n}: {len(K)} chunks, {len(S)} shards, {R.GOT[1]/1e9:.1f} GB so far, {time.time()-t0:.0f} s; {L[-1] if L else ''}",flush=True)
print("FETCHDONE")
