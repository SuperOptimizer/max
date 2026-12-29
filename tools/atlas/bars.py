"""bars.py DIR OUT.tsv: ATLAS-30K at b1761069 against data/reserved.tsv: every vertex of the patches on the 13 contest scrolls, by its z (the column z alone, by range requests). DIR: meta.py's, with parts/; what is read of a file is kept in DIR/bars/N.json, so a broken run goes on"""
import sys,os; M=os.path.dirname(os.path.abspath(__file__))+"/../.."; sys.path.insert(0,M+"/tools/atlas"); import meta,rr,numpy as np,pyarrow.parquet as pq; from concurrent.futures import ThreadPoolExecutor
R=[l.rstrip("\n").split("\t") for l in open(M+"/data/reserved.tsv",encoding="utf8") if l[0]!="#"]; h=R[0]; R=[dict(zip(h,r)) for r in R[1:]]; BAR={r["scan"]:int(r["first_barred_z"])*2**int(r["level"]) for r in R if r["first_barred_z"] not in("none","0")}
C=set("PHerc"+s for s in "0125 0191 0211 0257 0268 0358 0800 0813 0826 1203 1218 1447 1545".split())
def one(i):
    t=pq.read_table(f"{sys.argv[1]}/parts/{i}.parquet",columns=["scroll","scan","box_max_xyz","box_min_xyz","id"]).to_pylist()
    if not any(r["scroll"] in C for r in t): return []
    r=meta.Q(meta.B+f"surfaces/train-{i:05d}-of-00059.parquet"); f=pq.ParquetFile(r,pre_buffer=False); row=0; O=[]
    for g in range(f.metadata.num_row_groups):
        k=f.metadata.row_group(g).num_rows
        if any(x["scroll"] in C for x in t[row:row+k]):
            m=f.metadata.row_group(g); c=[m.column(c) for c in range(m.num_columns) if m.column(c).path_in_schema.split(".")[0]=="z"]; a=min(min(x.data_page_offset,x.dictionary_page_offset or 1<<60) for x in c); e=max(min(x.data_page_offset,x.dictionary_page_offset or 1<<60)+x.total_compressed_size for x in c); b=bytearray(e-a); r.p=a; got=0
            while got<e-a: got+=rr.R.readinto(r,memoryview(b)[got:])
            r.c={a:bytes(b)}; r.p=0; Z=f.read_row_group(g,columns=["z"])["z"].combine_chunks()
            for j in range(k):
                x=t[row+j]
                if x["scroll"] not in C: continue
                v=np.asarray(Z[j].values.flatten().to_numpy(zero_copy_only=False),"f8"); v=v[v>=0]; s=x["scan"].split("/volumes/")[1][:14]; O.append((x["scroll"],s,BAR[s],len(v),int((v>=BAR[s]).sum()),v.max(),x["box_max_xyz"][2]))
            r.c.clear()
        row+=k
    return O
import json,time
os.makedirs(sys.argv[1]+"/bars",exist_ok=True)
def again(i):
    o=f"{sys.argv[1]}/bars/{i}.json"
    if os.path.exists(o): return json.load(open(o))
    for k in range(6):
        try: L=one(i); json.dump(L,open(o+".t","w"),default=float); os.replace(o+".t",o); print(i,len(L),flush=True); return L
        except OSError as x: print(i,"again:",str(x)[:80],flush=True); time.sleep(5*(k+1))
    raise SystemExit(f"file {i} not read")
with ThreadPoolExecutor(5) as e: O=[tuple(o) for L in e.map(again,range(59)) for o in L]
T="scroll\tscan\tfirst_barred_z\tpatches\tvertices\tover_bar\thighest_z\n"
for k in sorted({o[:3] for o in O}): q=[o for o in O if o[:3]==k]; T+="\t".join(map(str,(*k,len(q),sum(o[3] for o in q),sum(o[4] for o in q),"%.1f"%max(o[5] for o in q))))+"\n"
open(sys.argv[2],"w",newline="\n").write(T); print(T); print(len(O),"patches",sum(o[3] for o in O),"vertices",sum(o[4] for o in O),"over the bar; got %.0f MB"%(rr.R.got/1e6),"BARSDONE")
