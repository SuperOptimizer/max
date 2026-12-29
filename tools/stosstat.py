"""stosstat.py: stos labels per scroll and class: rows, points, z range, share of points in the reserved highest third."""
import sys,json,urllib.request as u,ssl,numpy as np,pyarrow.parquet as pq,collections
D=sys.argv[1]; man=json.load(open(D+'/stos_manifest.json')); Z={}
for m in man:
    try: Z[m['scroll']]=json.load(u.urlopen(m['volume']+'/0/.zarray',timeout=30))['shape']
    except Exception as e: Z[m['scroll']]=None; print('shape',m['scroll'],e)
f=pq.ParquetFile(D+'/stos_ink_labels.parquet'); S=collections.defaultdict(lambda:[0,0,0,10**9,0])
for b in f.iter_batches(256):
    p=b['points_zyx']; o=p.offsets.to_numpy(); v=p.values.values.to_numpy(zero_copy_only=False).reshape(-1,3); base=p.values.offset if hasattr(p.values,'offset') else 0
    sc=b['scroll'].to_pylist(); la=b['label'].to_pylist(); g=b['grown'].to_pylist()
    pv=[None]*len(sc)
    for i in range(len(sc)):
        z=v[o[i]-o[0]:o[i+1]-o[0],0] if len(v)==o[-1]-o[0] else v[o[i]:o[i+1],0]
        if not len(z): continue
        s=S[sc[i],la[i],'grown' if g[i] else 'seed']; s[0]+=1; s[1]+=len(z); s[3]=min(s[3],z.min()); s[4]=max(s[4],z.max())
        if Z[sc[i]]: s[2]+=int((z>=Z[sc[i]][0]*2/3).sum())
print({k:v for k,v in Z.items()})
for k in sorted(S): r,n,t,a,b=S[k]; print(*k,'rows',r,'points',n,'z',int(a),int(b),'top third %.3f'%(t/n),sep='\t')
