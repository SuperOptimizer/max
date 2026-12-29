"""search1.py ID [JOBS 6]: even rows on the core side of a strip read on that side only, blocks of 7.5 cm (WITNESS1447 10b's measure, unchanged): strips/ID/search-rows.tsv; prints how many blocks count (.05 or less by chance, 3.8 to 7 mm) against chance, and the best places. It is a help for the eye, no proof: on PHerc1447 it did not pass its own rule"""
import sys; sys.path[:0]=["strips"]; from win import *; from concurrent.futures import ProcessPoolExecutor
N=sys.argv[1]; I=json.load(open(f"new/{N}/d/strip.json")); H,W,cm=I["h"],I["w"],8*I["um"]*1e-4; a=(9.362e-4)**2; S=None
def row(c):
    from rows import rows
    global S; S=S or Strip(N); c1=min(c+round(7.5/cm),W); V=S.get(c,c1,60,H-60,"core"); k=np.isfinite(V); r=np.flatnonzero(k.any(1)); q=rows(V[r[0]:r[-1]+1],9.362) if k.sum()*a>=15 else None; return c*cm,c,c1,k.sum()*a,q
exec(open("strips/colsD.py",encoding="utf8").read().split("s=Strip(")[0].split('"""',2)[2])   # shapes(), half()
def five(i):
    global S; S=S or Strip(N); c0,c1=round(i*5/cm),min(round((i+1)*5/cm),W); V=S.get(c0,c1,0,H,"core"); k=np.isfinite(V); q=shapes(*half(V)) if k.any() else (0,0,0); return i*5,c0,c1,k.sum()*a,(V[k]>.5).mean() if k.any() else 0,*q
if __name__=="__main__":
    o=open(f"strips/{N}/search-rows.tsv","w"); print("cm\tc0\tc1\tcore_cm2\tcore_mm\tcore_chance\tcore_strength\tcore_tilt",file=o); R=[]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 6) as e:
        for m,c,c1,g,q in e.map(row,range(0,W-300,round(7.5/cm))):
            print(f"{m:.1f}\t{c}\t{c1}\t{g:.1f}\t"+(f"{q['mm']:.2f}\t{q['chance']:.3f}\t{q['strength']:.3f}\t{q['tilt']}" if q else "\t\t\t"),file=o,flush=True); q and R.append((q["chance"],-q["strength"],m,q["mm"]))
    k=sorted(r for r in R if r[0]<=.05 and 3.8<=r[3]<=7); print(f"even rows: {len(k)} of {len(R)} blocks count, by chance {.05*len(R):.1f}; best:"," ".join(f"{m:.0f}-{m+7.5:.0f} cm ({y:.1f} mm, {c:.3f})" for c,_,m,y in k[:15]))
    o.close(); o=open(f"strips/{N}/search-shapes.tsv","w"); print("cm\tc0\tc1\tcore_cm2\tcore_marked\tcore_shapes\tcore_threes\tcore_fives",file=o); L=[]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv)>2 else 6) as e:
        for v in e.map(five,range(int(np.ceil(W*cm/5)))): print(f"{v[0]}\t{v[1]}\t{v[2]}\t{v[3]:.1f}\t{v[4]:.4f}\t"+"\t".join(map(str,v[5:])),file=o,flush=True); v[3]>=10 and L.append((100*v[6]/v[3],v[0]))
    L.sort(reverse=True); print("shapes in threes per 100 cm2 (PHerc0211: 31 on its columns, 3.9 beside them): median %.1f; best:"%(np.median([x for x,_ in L]) if L else 0)," ".join(f"{m}-{m+5} cm {x:.0f}" for x,m in L[:12]))
